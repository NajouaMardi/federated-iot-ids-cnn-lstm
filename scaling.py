from data.ciciot_loader import fit_scaler_on_training_data
import numpy as np
train_indices = np.load("data/fl_train_idx.npy")
fit_scaler_on_training_data(train_indices)
