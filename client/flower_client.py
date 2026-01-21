import flwr as fl
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from model.cnn_lstm import CNNLSTM
from client.poisoning import label_flipping, scale_weights
from model.focal_loss import FocalLoss
import time
import config
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

class IoTClient(fl.client.NumPyClient):
    def __init__(self, batch_generator_fn, n_samples, X_test, y_test, malicious=False):
        """
        Federated client using CNN-LSTM with memory-efficient per-round batches.

        Args:
            batch_generator_fn: function returning a new batch (X_batch, y_batch) per round
            n_samples: number of samples per round (for logging)
            X_test, y_test: evaluation data for F1 scoring
            malicious: whether client applies poisoning
        """
        self.batch_generator_fn = batch_generator_fn
        self.n_samples = n_samples
        self.X_test = torch.tensor(X_test, dtype=torch.float32)
        self.y_test = torch.tensor(y_test, dtype=torch.long)
        self.malicious = malicious

        #Temporary batch to infer input dimension for CNN-LSTM
        temp_batch, _ = batch_generator_fn()
        input_dim = temp_batch.shape[1]

        #Initialize CNN-LSTM model
        self.model = CNNLSTM(input_dim=input_dim, num_classes=config.NUM_CLASSES)

        print(f"[DEBUG] Client initialized. Total samples per round: {n_samples}, "
              f"Features: {input_dim}, Malicious: {malicious}")

    def get_parameters(self, config=None):
        return [v.detach().cpu().numpy() for v in self.model.state_dict().values()]

    def set_parameters(self, params):
        state = dict(zip(self.model.state_dict().keys(), [torch.tensor(p) for p in params]))
        self.model.load_state_dict(state)

    def fit(self, parameters, config_dict):
        self.set_parameters(parameters)  #Load global weights
        self.model.train()  #set model to training mode

        #Fetch batch for this round
        X_batch, y_batch = self.batch_generator_fn()
        X_batch = torch.tensor(X_batch, dtype=torch.float32)
        y_batch = torch.tensor(y_batch, dtype=torch.long)

        #Apply malicious label flipping if needed
        if self.malicious:
            y_batch = label_flipping(y_batch, ratio=config.MALICIOUS_RATIO, num_classes=config.NUM_CLASSES)

        opt = torch.optim.Adam(self.model.parameters(), lr=config.LR)
        loss_fn = nn.CrossEntropyLoss()


        #Split batch into mini-batches for memory efficiency
        batch_size = config.BATCH_SIZE
        n_batches = (len(X_batch) + batch_size - 1) // batch_size  #ceiling division
        start_epoch = time.time()

        for i in range(0, len(X_batch), batch_size):
            bx = X_batch[i:i+batch_size]
            by = y_batch[i:i+batch_size]

            opt.zero_grad()
            loss = loss_fn(self.model(bx), by)
            loss.backward()
            opt.step()

        end_epoch = time.time()
        print(f"[DEBUG] Training round complete. Samples: {len(y_batch)}, "
                      f"Mini-batches: {n_batches}, Time: {end_epoch - start_epoch:.2f}s")


        #Get updated parameters
        params = self.get_parameters()

        #Scale malicious updates if applicable
        if self.malicious:
            params = scale_weights(params, factor=config.POISON_SCALE)

        return params, len(y_batch), {"loss": float(loss.item()), "samples": len(y_batch)}

    def evaluate(self, parameters, config_dict):
        self.set_parameters(parameters)
        self.model.eval()

        with torch.no_grad():
            preds = torch.argmax(self.model(self.X_test), dim=1)

        f1 = f1_score(self.y_test, preds, average="weighted")
        acc = accuracy_score(self.y_test, preds)
        prec = precision_score(self.y_test, preds, average="weighted", zero_division=0)
        rec = recall_score(self.y_test, preds, average="weighted", zero_division=0)

        print(f"[DEBUG] Evaluation done. Samples: {len(self.y_test)}, "
              f"F1={f1:.4f}, Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}")

        return float(f1), len(self.y_test), {
            "f1": float(f1),
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec)
        }

