# -*- coding: utf-8 -*-
# deps: pip install -U pandas numpy scikit-learn scikeras tensorflow joblib

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    precision_score, recall_score, f1_score, classification_report,
    confusion_matrix, precision_recall_curve
)

from tensorflow import keras

# ================== CONFIG ==================
CSV_FILE   = "hackathon-labeled-train.csv"
TARGET_COL = "is_fraud"

BUNDLE_PKL = "fraud_detector_bundle.pkl"
KERAS_PATH = "fraud_model.keras"

# Antrenare scurtă, stabilă
EPOCHS      = 6
BATCH_SIZE  = 256
VAL_SPLIT   = 0.08
LR          = 1e-3

# Țintă de PRECIZIE pe validare; dacă nu e atinsă, ia cel mai mare precision posibil.
TARGET_PRECISION = 0.85     # schimbă la ce vrei

# Cât să descurajăm predicțiile pozitive (reduce FP): >1.0 penalizează mai mult clasa 0 (legit)
NEG_WEIGHT = 1.25
POS_WEIGHT = 1.00

TOP_N_JOBS = 100
# ===========================================

def read_csv_safely(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep="|", engine="c", low_memory=False, on_bad_lines="skip")
    except ValueError:
        return pd.read_csv(path, sep="|", engine="python", on_bad_lines="skip")

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2*np.arcsin(np.sqrt(a))
    return R*c

def build_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if {"trans_date", "trans_time"}.issubset(df.columns):
        ts = pd.to_datetime(df["trans_date"].astype(str) + " " + df["trans_time"].astype(str), errors="coerce")
    elif "unix_time" in df.columns:
        ts = pd.to_datetime(df["unix_time"], unit="s", errors="coerce")
        bad = ts.isna()
        if bad.any():
            ts.loc[bad] = pd.to_datetime(df.loc[bad, "unix_time"], unit="ms", errors="coerce")
    else:
        ts = pd.Series(pd.NaT, index=df.index)

    df["trans_dt"] = ts

    # sortare doar dacă avem cc_num (pentru velocity/anomaly)
    if "cc_num" in df.columns:
        df.sort_values(["cc_num", "trans_dt"], inplace=True)
        df["dt_prev"] = df.groupby("cc_num", sort=False)["trans_dt"].shift(1)
        df["time_since_prev_s"] = (df["trans_dt"] - df["dt_prev"]).dt.total_seconds().astype("float32")

        # rolling counts pe 1h și 24h
        for col in ["tx_count_1h", "tx_count_24h", "avg_amt_7d"]:
            df[col] = np.nan

        for _, g in df.groupby("cc_num", sort=False):
            idx = g.index
            g2 = g.set_index("trans_dt")
            c1h  = g2["trans_num"].rolling("1h").count().astype("float32")  - 1.0
            c24h = g2["trans_num"].rolling("24h").count().astype("float32") - 1.0
            df.loc[idx, "tx_count_1h"]  = np.clip(c1h.values,  0.0, None)
            df.loc[idx, "tx_count_24h"] = np.clip(c24h.values, 0.0, None)
            m7d = g2["amt"].rolling("7d").mean().astype("float32")
            df.loc[idx, "avg_amt_7d"] = m7d.values
    else:
        df["time_since_prev_s"] = 0.0
        df["tx_count_1h"] = 0.0
        df["tx_count_24h"] = 0.0
        df["avg_amt_7d"] = np.nan

    # ratio + calendar
    df["amt_anomaly_ratio"] = (df["amt"] / df["avg_amt_7d"]).replace([np.inf, -np.inf], np.nan).astype("float32")
    df["hour"]  = df["trans_dt"].dt.hour.astype("float32")
    df["day"]   = df["trans_dt"].dt.day.astype("float32")
    df["month"] = df["trans_dt"].dt.month.astype("float32")
    df["dow"]   = df["trans_dt"].dt.dayofweek.astype("float32")
    return df

def build_geo_distance(df: pd.DataFrame) -> pd.Series:
    try:
        return haversine_distance(df["lat"], df["long"], df["merch_lat"], df["merch_long"]).astype("float32")
    except Exception:
        return pd.Series(np.nan, index=df.index, dtype="float32")

def build_keras_model(input_dim: int) -> keras.Model:
    m = keras.models.Sequential([
        keras.layers.Input(shape=(input_dim,), dtype="float32"),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.25),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.25),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(
        optimizer=keras.optimizers.Adam(LR),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc"), keras.metrics.BinaryAccuracy(name="acc", threshold=0.5)]
    )
    return m

def choose_threshold_for_precision(y_true, y_prob, target_precision=0.85):
    """Alege pragul care maximizează precizia (sau atinge target-ul), folosind curba PR de pe validare."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    thresholds = np.append(thresholds, 1.0)  # aliniază lungimea

    # întâi: cel mai mic prag care atinge target_precision
    meets = np.where(precisions >= target_precision)[0]
    if len(meets):
        t_idx = meets[0]
        return float(thresholds[t_idx]), float(precisions[t_idx]), float(recalls[t_idx])

    # dacă nu se atinge targetul, ia pragul cu precizie maximă
    t_idx = int(np.argmax(precisions))
    return float(thresholds[t_idx]), float(precisions[t_idx]), float(recalls[t_idx])

def main():
    # 1) Load
    df = read_csv_safely(CSV_FILE)
    df.columns = [c.strip() for c in df.columns]
    if TARGET_COL not in df.columns:
        raise ValueError(f"Label '{TARGET_COL}' lipsește din CSV.")

    # numeric strict
    for c in ["amt", "city_pop", "unix_time", "lat", "long", "merch_lat", "merch_long"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    must = ["trans_num", "amt", "lat", "long", "merch_lat", "merch_long"]
    df = df.dropna(subset=[c for c in must if c in df.columns])

    # 2) FE
    df = build_temporal_features(df)
    df["distance_km"] = build_geo_distance(df)

    if "job" in df.columns:
        top_jobs = df["job"].value_counts().nlargest(TOP_N_JOBS).index
        df["job"] = np.where(df["job"].isin(top_jobs), df["job"], "other")

    NUMERIC = [
        "amt","city_pop","unix_time",
        "lat","long","merch_lat","merch_long",
        "distance_km",
        "hour","day","month","dow",
        "time_since_prev_s",
        "tx_count_1h","tx_count_24h",
        "avg_amt_7d","amt_anomaly_ratio",
    ]
    CATEG = ["category","gender","job"]

    # cast + impute simplu
    for c in NUMERIC:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in ["time_since_prev_s","tx_count_1h","tx_count_24h","amt_anomaly_ratio"]:
        if c in df.columns:
            df[c] = df[c].fillna(0.0)
    if "avg_amt_7d" in df.columns:
        df["avg_amt_7d"] = df["avg_amt_7d"].fillna(df["amt"].median())

    X = df[[c for c in NUMERIC if c in df.columns] + [c for c in CATEG if c in df.columns]].copy()
    y = df[TARGET_COL].astype(int).copy()

    # 3) split train/val/test (val pentru threshold, test pentru raport)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y if y.nunique()==2 else None
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.1765, random_state=42, stratify=y_tmp if y_tmp.nunique()==2 else None
    )
    # (0.85 * 0.1765 ≈ 0.15 → val ~15%, test ~15%)

    # 4) preprocessor fit pe TRAIN
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float32)

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), [c for c in NUMERIC if c in X.columns]),
            ("cat", ohe, [c for c in CATEG if c in X.columns]),
        ],
        remainder="drop"
    )
    pre.fit(X_train)

    Xt_tr = pre.transform(X_train)
    Xt_val = pre.transform(X_val)
    Xt_te  = pre.transform(X_test)

    # 5) class weights – penalizează mai tare FP (greutate pe clasa 0)
    class_weight = {0: float(NEG_WEIGHT), 1: float(POS_WEIGHT)}

    # 6) model
    model = build_keras_model(input_dim=Xt_tr.shape[1])
    early = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=1, restore_best_weights=True)

    model.fit(
        Xt_tr, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(Xt_val, y_val),
        class_weight=class_weight,
        shuffle=True,
        callbacks=[early],
        verbose=1
    )

    # 7) threshold by precision on VAL
    val_proba = model.predict(Xt_val, verbose=0).ravel()
    best_thr, best_prec, best_rec = choose_threshold_for_precision(y_val, val_proba, TARGET_PRECISION)

    print(f"\n[threshold] ales pe VALIDARE: thr={best_thr:.3f}  precision={best_prec:.3f}  recall={best_rec:.3f}")

    # 8) eval pe TEST cu pragul ales
    test_proba = model.predict(Xt_te, verbose=0).ravel()
    y_hat = (test_proba >= best_thr).astype(int)

    print("\n=== RAPORT CLASIFICARE (TEST) ===")
    print(classification_report(y_test, y_hat, target_names=["legitim (0)","frauda (1)"], digits=4))
    tn, fp, fn, tp = confusion_matrix(y_test, y_hat).ravel()
    prec = precision_score(y_test, y_hat, zero_division=0)
    rec  = recall_score(y_test, y_hat, zero_division=0)
    f1   = f1_score(y_test, y_hat, zero_division=0)
    print(f"TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    print(f"Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}")

    # 9) save
    model.save(KERAS_PATH)
    bundle = {
        "numeric": [c for c in NUMERIC if c in X.columns],
        "categorical": [c for c in CATEG if c in X.columns],
        "preprocessor": pre,
        "threshold": float(best_thr),
        "keras_path": KERAS_PATH
    }
    joblib.dump(bundle, BUNDLE_PKL, compress=3)
    print(f"\n✅ Salvat: {BUNDLE_PKL}  |  ✅ Model: {KERAS_PATH}")

if __name__ == "__main__":
    main()
