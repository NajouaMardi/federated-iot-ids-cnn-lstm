import flwr as fl
import time
import csv
import torch
from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)

from model.cnn_lstm import CNNLSTM
import config
from .server_global_test_set import X_global_tensor, y_global_tensor


class FedAvgStrategy(fl.server.strategy.FedAvg):
    """
    FedAvg strategy with SERVER-SIDE global unseen test set evaluation.
    Best-model tracking + per-class F1 logging.
    """

    def __init__(self, log_path="metrics_global_final.csv", **kwargs):
        super().__init__(**kwargs)
        self.log_path = log_path

        #best model tracking
        self.best_f1 = 0.0
        self.best_round = -1

        with open(self.log_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "round",
                "accuracy",
                "f1_weighted",
                "precision_weighted",
                "recall_weighted",
                "round_time_s",
            ])

    #FIT PHASE
    def aggregate_fit(self, rnd, results, failures):
        if not results:
            return None, {}

        start_time = time.time()

        #FedAvg aggregation
        total_samples = sum(fit_res.num_examples for _, fit_res in results)
        aggregated_weights = None

        for _, fit_res in results:
            weight = fit_res.num_examples / total_samples
            client_weights = parameters_to_ndarrays(fit_res.parameters)

            if aggregated_weights is None:
                aggregated_weights = [weight * w for w in client_weights]
            else:
                aggregated_weights = [
                    agg + weight * w
                    for agg, w in zip(aggregated_weights, client_weights)
                ]

        aggregated_parameters = ndarrays_to_parameters(aggregated_weights)
        round_time = time.time() - start_time

        #GLOBAL TEST SET EVALUATION
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = CNNLSTM(
            input_dim=X_global_tensor.shape[1],
            num_classes=config.NUM_CLASSES,
        ).to(device)

        params = parameters_to_ndarrays(aggregated_parameters)
        state_dict = {
            k: torch.tensor(v, device=device)
            for k, v in zip(model.state_dict().keys(), params)
        }
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        batch_size = 512
        y_true, y_pred = [], []

        with torch.no_grad():
            for i in range(0, X_global_tensor.shape[0], batch_size):
                X_batch = X_global_tensor[i:i + batch_size].to(device)
                y_batch = y_global_tensor[i:i + batch_size]

                preds = torch.argmax(model(X_batch), dim=1)
                y_true.append(y_batch.cpu())
                y_pred.append(preds.cpu())

        y_true = torch.cat(y_true).numpy()
        y_pred = torch.cat(y_pred).numpy()


        #METRICS
        acc = accuracy_score(y_true, y_pred)
        f1_weighted = f1_score(y_true, y_pred, average="weighted")
        prec_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        rec_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)

        print(
            f"[Round {rnd}] GLOBAL TEST | "
            f"Acc={acc:.4f} | "
            f"F1_w={f1_weighted:.4f} | "
            f"Prec_w={prec_weighted:.4f} | "
            f"Rec_w={rec_weighted:.4f}"
        )

        with open(self.log_path, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([rnd, acc, f1_weighted, prec_weighted, rec_weighted, round_time])


        #BEST MODEL → PER-CLASS F1
        if f1_weighted > self.best_f1:
            self.best_f1 = f1_weighted
            self.best_round = rnd

            report = classification_report(
                y_true,
                y_pred,
                output_dict=True,
                zero_division=0
            )

            with open("per_class_f1_best.csv", mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["class", "precision", "recall", "f1", "support"])

                for label, metrics in report.items():
                    if label.isdigit():
                        writer.writerow([
                            label,
                            metrics["precision"],
                            metrics["recall"],
                            metrics["f1-score"],
                            metrics["support"],
                        ])

            print(
                f"[INFO] New BEST model at round {rnd} "
                f"(F1_weighted={f1_weighted:.4f})"
            )

        return aggregated_parameters, {"round_time_s": round_time}

    def aggregate_evaluate(self, rnd, results, failures):
        return None, {}

    # EVALUATE PHASE: aggregate metrics using mean (pessimistic)
    """def aggregate_evaluate(self, rnd, results, failures):
        if not results:
            return None, {}

        start_time = time.time()

        f1s, accs, precisions, recalls = [], [], [], []

        for _, eval_res in results:
            metrics = eval_res.metrics
            f1s.append(metrics.get("f1", np.nan))
            accs.append(metrics.get("accuracy", np.nan))
            precisions.append(metrics.get("precision", np.nan))
            recalls.append(metrics.get("recall", np.nan))

        mean_f1 = np.nanmean(f1s)
        mean_acc = np.nanmean(accs)
        mean_prec = np.nanmean(precisions)
        mean_rec = np.nanmean(recalls)

        round_time = time.time() - start_time

        #Console log
        print(
            f"[Round {rnd}] "
            f"F1={mean_f1:.4f} | Acc={mean_acc:.4f} | "
            f"Prec={mean_prec:.4f} | Rec={mean_rec:.4f} | "
            f"Eval time={round_time:.2f}s"
        )

        #CSV log
        with open(self.log_path, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [rnd, mean_f1, mean_acc, mean_prec, mean_rec, round_time]
            )

        return mean_f1, {
            "f1": mean_f1,
            "accuracy": mean_acc,
            "precision": mean_prec,
            "recall": mean_rec,
            "round_time_s": round_time,
        }"""
