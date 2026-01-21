import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os

CSV_PATH = "data/CICIOT2023_PARENT.csv"

SCALER_PATH = "data/artifacts/scaler.pkl"
ENCODER_PATH = "data/label_encoder.pkl"
FEATURE_MASK_PATH = "data/artifacts/feature_mask.npy"


# FIT SCALER ON TRAINING POOL ONLY (RUN ONCE)
def fit_scaler_on_training_data(train_indices, chunksize=50_000):
    """
    Fit StandardScaler ONLY on FL training pool.
    This must be run once before any client/server loading.
    """
    print("[INFO] Fitting scaler on training pool only...")

    encoder = joblib.load(ENCODER_PATH)

    feature_mask = None
    if os.path.exists(FEATURE_MASK_PATH):
        feature_mask = np.load(FEATURE_MASK_PATH).astype(bool)


    scaler = StandardScaler()
    current_row = 0
    train_set = set(train_indices)

    for chunk in pd.read_csv(CSV_PATH, chunksize=chunksize):
        chunk_size = len(chunk)
        mask = [
            i in train_set
            for i in range(current_row, current_row + chunk_size)
        ]

        if not any(mask):
            current_row += chunk_size
            continue

        rows = [i for i, m in enumerate(mask) if m]
        chunk = chunk.iloc[rows]

        X = chunk.drop(columns=["Label"]).values.astype(np.float32)

        #NaN / Inf handling (same as everywhere)
        X[np.isinf(X)] = np.nan
        col_median = np.nanmedian(X, axis=0)
        col_median[np.isnan(col_median)] = 0
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_median, inds[1])

        if feature_mask is not None:
            X = X[:, feature_mask]

        scaler.partial_fit(X)
        current_row += chunk_size

    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)

    print("[INFO] Scaler fitted and saved.")



# LOAD DATA FOR CLIENTS / TEST (NO FITTING HERE)
def sample_client_data(
    client_indices,
    num_samples=50_000,
    float_type=np.float32,
    use_mask=True,
    chunksize=50_000,
):
    """
    Load and preprocess client or test data.
    Uses:
      - pre-fitted scaler (TRAIN ONLY)
      - fixed feature mask
      - no leakage
    """
    if not os.path.exists(SCALER_PATH):
        raise RuntimeError("Scaler not found. Run fit_scaler_on_training_data() first.")

    encoder = joblib.load(ENCODER_PATH)
    scaler = joblib.load(SCALER_PATH)

    feature_mask = None
    if use_mask and os.path.exists(FEATURE_MASK_PATH):
        feature_mask = np.load(FEATURE_MASK_PATH).astype(bool)

    indices_set = set(client_indices)
    current_row = 0
    X_list, y_list = [], []

    for chunk in pd.read_csv(CSV_PATH, chunksize=chunksize):
        chunk_size = len(chunk)
        mask = [
            i in indices_set
            for i in range(current_row, current_row + chunk_size)
        ]

        if not any(mask):
            current_row += chunk_size
            continue

        rows = [i for i, m in enumerate(mask) if m]
        chunk = chunk.iloc[rows]

        X = chunk.drop(columns=["Label"]).values.astype(float_type)
        y = encoder.transform(chunk["Label"].values)

        #NaN / Inf handling
        X[np.isinf(X)] = np.nan
        col_median = np.nanmedian(X, axis=0)
        col_median[np.isnan(col_median)] = 0
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_median, inds[1])

        if feature_mask is not None:
            X = X[:, feature_mask]

        X = scaler.transform(X)

        X_list.append(X)
        y_list.append(y)
        current_row += chunk_size

    if not X_list:
        raise RuntimeError("No samples loaded for given indices.")

    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)

    #Shuffle
    perm = np.random.permutation(len(X_all))
    X_all = X_all[perm]
    y_all = y_all[perm]

    #Subsample
    if len(X_all) > num_samples:
        X_all = X_all[:num_samples]
        y_all = y_all[:num_samples]

    return X_all.astype(float_type), y_all.astype(np.int64)

