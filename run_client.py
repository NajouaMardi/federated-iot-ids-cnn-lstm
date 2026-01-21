import sys
import numpy as np
import flwr as fl
from data.ciciot_loader import sample_client_data
from client.flower_client import IoTClient
from utils.dataset_utils import load_splits
import config

#Get client ID from cmd
client_id = int(sys.argv[1])
malicious = False  #set True to simulate a malicious client

#Load precomputed non-IID splits for each client
client_splits = load_splits("splits.npy")
client_indices = np.array(client_splits[client_id])
print(f"[INFO] Client {client_id} loaded {len(client_indices)} total indices")

#Create evaluation set (10k samples for consistent metrics)
X_test, y_test = sample_client_data(client_indices, num_samples=10_000, use_mask=True)
print(f"[INFO] Client {client_id} evaluation set: {X_test.shape[0]} samples, {X_test.shape[1]} features")

#Define generator function: returns 50k new samples per round for each client to train on
def get_round_batch():
    X, y = sample_client_data(client_indices, num_samples=50_000, use_mask=True)
    print(f"[INFO] Client {client_id} batch for round: {X.shape[0]} samples, {X.shape[1]} features")
    return X, y



#initialize client
client = IoTClient(batch_generator_fn=get_round_batch,
                   n_samples=50_000,
                   X_test=X_test,
                   y_test=y_test,
                   malicious=malicious)

#Start Flower client
print(f"[INFO] Client {client_id} connecting to server...")
fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)
