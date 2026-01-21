import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from data.non_iid import non_iid_split
from utils.dataset_utils import save_splits

CSV_PATH = "data/CICIOT2023_PARENT.csv"
TEST_RATIO = 0.2
NUM_CLIENTS = 5
ALPHA = 0.5

print("[INFO] Loading labels...")
y = pd.read_csv(CSV_PATH, usecols=["Label"])["Label"].values
idx = np.arange(len(y))

#Global unseen test split
sss = StratifiedShuffleSplit(
    n_splits=1, test_size=TEST_RATIO, random_state=42
)

train_idx, test_idx = next(sss.split(idx, y))

np.save("data/global_test_idx.npy", test_idx)
np.save("data/fl_train_idx.npy", train_idx)

print(f"[INFO] Global test size: {len(test_idx)}")
print(f"[INFO] FL pool size: {len(train_idx)}")


#Non-IID split ONLY on FL pool
splits = non_iid_split(
    y[train_idx],
    num_clients=NUM_CLIENTS,
    alpha=ALPHA
)

#Map back to original indices
client_splits = [train_idx[s] for s in splits]

save_splits(client_splits)
print("[INFO] Client splits saved")
