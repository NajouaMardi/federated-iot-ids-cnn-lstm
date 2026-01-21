import numpy as np
import pandas as pd
import joblib
import torch
import os

CSV_PATH = "data/CICIOT2023_PARENT.csv"
TEST_IDX_PATH = "data/global_test_idx.npy"

SCALER_PATH = "data/artifacts/scaler.pkl"
ENCODER_PATH = "data/label_encoder.pkl"
FEATURE_MASK_PATH = "data/artifacts/feature_mask.npy"

encoder = joblib.load(ENCODER_PATH)
scaler = joblib.load(SCALER_PATH)
test_idx = set(np.load(TEST_IDX_PATH))


feature_mask = None
if os.path.exists(FEATURE_MASK_PATH):
    feature_mask = np.load(FEATURE_MASK_PATH).astype(bool)

scaler = joblib.load(SCALER_PATH)

chunk_size = 50_000
X_list, y_list = [], []
current_row = 0

for chunk in pd.read_csv(CSV_PATH, chunksize=chunk_size):
    X_chunk = chunk.drop(columns=["Label"]).values.astype(np.float32)
    y_chunk = encoder.transform(chunk["Label"].values)

    #Handle NaN / Inf
    X_chunk[np.isinf(X_chunk)] = np.nan
    col_median = np.nanmedian(X_chunk, axis=0)
    col_median[np.isnan(col_median)] = 0
    inds = np.where(np.isnan(X_chunk))
    X_chunk[inds] = np.take(col_median, inds[1])

    #Apply feature mask BEFORE scaling
    if feature_mask is not None:
        X_chunk = X_chunk[:, feature_mask]

    X_chunk = scaler.transform(X_chunk)

    X_list.append(X_chunk)
    y_list.append(y_chunk)


    current_row += len(chunk)

X_global = np.vstack(X_list)
y_global = np.concatenate(y_list)

X_global_tensor = torch.tensor(X_global)
y_global_tensor = torch.tensor(y_global)

print(f"[INFO] Unseen global test set: {len(y_global)} samples")

