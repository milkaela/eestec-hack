# -*- coding: utf-8 -*-
# stream_fraud_adaptive_precision.py
# deps: pip install -U requests pandas numpy joblib tensorflow scikit-learn certifi sseclient-py

import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import json, time, threading
from collections import defaultdict, deque
import numpy as np, pandas as pd, joblib, requests, certifi
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from urllib3.exceptions import InsecureRequestWarning
from sseclient import SSEClient
from tensorflow import keras

# ============== CONFIG ==============
API_KEY = "eb1728ae1896732398d2765820ec1d354405c3f26094bc000a8850b5d98c852b"
STREAM_URL = "https://95.217.75.14:8443/stream"
FLAG_URL = "https://95.217.75.14:8443/api/flag"

MODEL_BUNDLE = "fraud_detector_bundle.pkl"

REQUESTS_VERIFY_MODE = "auto"  # "auto" | True | False
POST_TIMEOUT = (0.30, 0.65)

# Adaptive threshold
TARGET_PRECISION = float(os.getenv("TARGET_PRECISION", "0.80"))
THRESH_OVERRIDE = os.getenv("THRESH_OVERRIDE")  # ex: "0.45" ca să forțezi manual
THR_MIN, THR_MAX = 0.20, 0.90
ADJ_STEP = 0.05
WINDOW = 200  # câte evenimente etichetate ținem în memorie pentru tuning
PRINT_EVERY = 150
PRINT_FLAGS = True
# ===================================

HEADERS = {"X-API-Key": API_KEY, "Accept": "text/event-stream", "Cache-Control": "no-cache"}


# ---------- HTTP ----------
def build_session(verify):
    s = requests.Session()
    s.headers.update(HEADERS)
    s.verify = verify
    s.mount("https://", HTTPAdapter(max_retries=Retry(
        total=2, backoff_factor=0.2, status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "POST"])
    )))
    return s


def resolve_verify():
    if REQUESTS_VERIFY_MODE is True:  return True
    if REQUESTS_VERIFY_MODE is False: return False
    return certifi.where()


def maybe_disable_warnings(verify):
    if verify is False:
        requests.packages.urllib3.disable_warnings(category=InsecureRequestWarning)


# ---------- time & geo ----------
def parse_ts(ev):
    if ev.get("trans_date") and ev.get("trans_time"):
        try:
            return pd.to_datetime(f"{ev['trans_date']} {ev['trans_time']}", errors="coerce")
        except Exception:
            pass
    ut = ev.get("unix_time")
    if ut is not None:
        ts = pd.to_datetime(ut, unit="s", errors="coerce")
        if pd.isna(ts): ts = pd.to_datetime(ut, unit="ms", errors="coerce")
        return ts
    return pd.NaT


def haversine_distance(lat1, lon1, lat2, lon2):
    try:
        R = 6371.0
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlon = lon2 - lon1;
        dlat = lat2 - lat1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        return float(R * 2 * np.arcsin(np.sqrt(a)))
    except Exception:
        return np.nan


# ---------- velocity/anomaly state ----------
class FeatureState:
    def __init__(self):
        self.lock = threading.Lock()
        self.tq_1h = defaultdict(list)
        self.tq_24h = defaultdict(list)
        self.tq_7d = defaultdict(list)  # (t,amt)
        self.last_t = defaultdict(lambda: 0)
        self.S1H, self.S24H, self.S7D = 3600, 24 * 3600, 7 * 24 * 3600

    @staticmethod
    def ts_to_epoch_s(ts):
        if not isinstance(ts, pd.Timestamp) or pd.isna(ts): return 0
        return int(ts.value // 1_000_000_000)

    def update(self, cc_num, ts, amt):
        if cc_num is None: return 0.0, 0.0, 1e9, np.nan, 0.0
        t = self.ts_to_epoch_s(ts)
        if t == 0:            return 0.0, 0.0, 1e9, np.nan, 0.0
        with self.lock:
            last = self.last_t.get(cc_num, 0)
            dtprev = float(t - last) if last > 0 else 1e9
            self.last_t[cc_num] = t

            q1 = self.tq_1h[cc_num];
            q1[:] = [x for x in q1 if t - x <= self.S1H]
            q24 = self.tq_24h[cc_num];
            q24[:] = [x for x in q24 if t - x <= self.S24H]
            q7 = self.tq_7d[cc_num];
            q7[:] = [x for x in q7 if t - x[0] <= self.S7D]

            tx1h, tx24h = float(len(q1)), float(len(q24))
            q1.append(t);
            q24.append(t)
            avg7 = float(np.mean([x[1] for x in q7])) if q7 else np.nan
            ratio = float((amt / avg7)) if (avg7 and avg7 > 0) else 0.0
            q7.append((t, float(amt)))
        return tx1h, tx24h, dtprev, avg7, ratio


STATE = FeatureState()


# ---------- adaptive threshold ----------
class LiveTuner:
    def __init__(self, thr_init, target_precision=0.8, step=0.05, tmin=0.2, tmax=0.9, window=200):
        self.thr = float(thr_init)
        self.tmin, self.tmax, self.step = tmin, tmax, step
        self.target = target_precision
        self.buf = deque(maxlen=window)  # (pred, label) pentru cazurile cu label
        self.tp = self.fp = self.tn = self.fn = 0

    def update(self, pred, label):
        if label is None: return
        self.buf.append((pred, label))
        if pred == 1 and label == 1:
            self.tp += 1
        elif pred == 1 and label == 0:
            self.fp += 1
        elif pred == 0 and label == 0:
            self.tn += 1
        elif pred == 0 and label == 1:
            self.fn += 1

        # dacă în fereastră nu am TP dar am ≥3 FN, pragul e prea sus -> coboară
        if self.tp == 0 and self.fn >= 3:
            self.thr = max(self.tmin, self.thr - self.step)
            self._reset_counts()

        # dacă avem destule puncte, ajustează după precizie
        if len(self.buf) >= 30:
            tp = sum(1 for p, l in self.buf if p == 1 and l == 1)
            fp = sum(1 for p, l in self.buf if p == 1 and l == 0)
            prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
            if prec is not None:
                if prec < self.target and (tp + fp) >= 5:
                    self.thr = min(self.tmax, self.thr + self.step)  # prea multe FP -> urcă
                    self._reset_window()
                elif tp == 0 and any(l == 1 for _, l in self.buf):
                    self.thr = max(self.tmin, self.thr - self.step)  # vedem fraude dar nu prindem nimic -> coboară
                    self._reset_window()

    def _reset_window(self):
        self.buf.clear()

    def _reset_counts(self):
        self.tp = self.fp = self.tn = self.fn = 0

    def stats(self):
        prec = (self.tp / (self.tp + self.fp)) if (self.tp + self.fp) > 0 else 0.0
        rec = (self.tp / (self.tp + self.fn)) if (self.tp + self.fn) > 0 else 0.0
        return prec, rec


# ---------- main ----------
def main():
    bundle = joblib.load(MODEL_BUNDLE)
    pre = bundle["preprocessor"]
    model = keras.models.load_model(bundle["keras_path"])
    base_thr = float(bundle.get("threshold", 0.5))
    if THRESH_OVERRIDE is not None:
        base_thr = float(THRESH_OVERRIDE)
    tuner = LiveTuner(thr_init=base_thr, target_precision=TARGET_PRECISION,
                      step=ADJ_STEP, tmin=THR_MIN, tmax=THR_MAX, window=WINDOW)

    print(f"[model] loaded. start_threshold={tuner.thr:.3f} target_precision={TARGET_PRECISION}")

    # Warm-up to avoid first-call latency
    try:
        cold = pd.DataFrame([{k: np.nan for k in [
            "amt", "city_pop", "unix_time", "lat", "long", "merch_lat", "merch_long", "distance_km",
            "hour", "day", "month", "dow", "time_since_prev_s",
            "tx_count_1h", "tx_count_24h", "avg_amt_7d", "amt_anomaly_ratio",
            "category", "gender", "job"
        ]}])
        _ = model.predict(pre.transform(cold), verbose=0)
    except Exception:
        pass

    # session
    verify = resolve_verify()
    maybe_disable_warnings(verify is False)
    s = build_session(verify)
    print("[sse] connecting...")
    try:
        r = s.get(STREAM_URL, headers=HEADERS, stream=True, timeout=(8, 20))
    except requests.exceptions.SSLError:
        print("[ssl] verify failed → fallback verify=False (INSECURE).")
        s = build_session(False)
        r = s.get(STREAM_URL, headers=HEADERS, stream=True, timeout=(8, 20))
    client = SSEClient(r)

    total = 0
    for ev in client.events():
        if not ev.data:
            continue
        try:
            tr = json.loads(ev.data)
        except Exception:
            continue

        trans_num = tr.get("trans_num")
        if not trans_num:
            continue
        total += 1

        ts = parse_ts(tr)
        try:
            amt = float(tr.get("amt", 0.0))
        except Exception:
            amt = 0.0

        tx1h, tx24h, dtprev, avg7d, ratio = STATE.update(tr.get("cc_num"), ts, amt)
        dist = haversine_distance(tr.get("lat"), tr.get("long"),
                                  tr.get("merch_lat"), tr.get("merch_long"))
        hour = ts.hour if isinstance(ts, pd.Timestamp) and not pd.isna(ts) else np.nan
        day = ts.day if isinstance(ts, pd.Timestamp) and not pd.isna(ts) else np.nan
        month = ts.month if isinstance(ts, pd.Timestamp) and not pd.isna(ts) else np.nan
        dow = ts.dayofweek if isinstance(ts, pd.Timestamp) and not pd.isna(ts) else np.nan

        row = {
            "amt": amt, "city_pop": tr.get("city_pop"), "unix_time": tr.get("unix_time"),
            "lat": tr.get("lat"), "long": tr.get("long"),
            "merch_lat": tr.get("merch_lat"), "merch_long": tr.get("merch_long"),
            "distance_km": dist, "hour": hour, "day": day, "month": month, "dow": dow,
            "time_since_prev_s": dtprev,
            "tx_count_1h": tx1h, "tx_count_24h": tx24h,
            "avg_amt_7d": avg7d, "amt_anomaly_ratio": ratio,
            "category": tr.get("category"), "gender": tr.get("gender"), "job": tr.get("job"),
        }
        for k in ["city_pop", "unix_time", "lat", "long", "merch_lat", "merch_long"]:
            try:
                row[k] = float(row[k])
            except Exception:
                row[k] = np.nan

        try:
            Xt = pre.transform(pd.DataFrame([row]))
            proba = float(model.predict(Xt, verbose=0).ravel()[0])
        except Exception as e:
            proba = 0.0

        pred = int(proba >= tuner.thr)

        # POST imediat
        try:
            resp = s.post(FLAG_URL, json={"trans_num": trans_num, "flag_value": pred}, timeout=POST_TIMEOUT)
            _ = resp.json()
        except Exception:
            pass

        # live tuning doar dacă există label în stream
        label = None
        if "is_fraud" in tr and tr.get("is_fraud") is not None:
            try:
                label = int(tr["is_fraud"])
            except Exception:
                label = None
        tuner.update(pred, label)

        if PRINT_FLAGS and (pred == 1 or (total % PRINT_EVERY == 0)):
            prec, rec = tuner.stats()
            print(
                f"{trans_num} -> y={pred} p={proba:.3f} thr={tuner.thr:.3f} | live_prec={prec:.3f} live_rec={rec:.3f}")

    # (stream ends)
    prec, rec = tuner.stats()
    print(f"[final] thr={tuner.thr:.3f} | precision={prec:.3f} recall={rec:.3f}")


if __name__ == "__main__":
    main()
