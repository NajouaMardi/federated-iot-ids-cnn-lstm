import numpy as np

def save_splits(splits, path="splits.npy"):
    np.save(path, np.array(splits, dtype=object), allow_pickle=True)

def load_splits(path="splits.npy"):
    return np.load(path, allow_pickle=True)
