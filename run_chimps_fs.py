import numpy as np
from data.ciciot_loader import sample_client_data
from data.feature_selection.chimp_fs import chimp_feature_selection
import os


sample_size = 50_000

train_indices = np.load("data/fl_train_idx.npy")
indices = np.random.choice(train_indices, sample_size, replace=False)

#Load sample WITHOUT applying feature mask (because we are generating it)
X, y = sample_client_data(client_indices=indices, use_mask=False)

#run Chimps FS
mask = chimp_feature_selection(X, y, n_chimps=10, n_iter=10)

#save the mask
os.makedirs("data/artifacts", exist_ok=True)
np.save("data/artifacts/feature_mask.npy", mask)

print(f"Selected {mask.sum()} / {len(mask)} features")
