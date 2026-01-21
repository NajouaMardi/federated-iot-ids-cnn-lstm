import flwr as fl
from server.strategy import FedAvgStrategy

def start_server():
    fl.server.start_server(
        server_address="127.0.0.1:8080",
        strategy=FedAvgStrategy(),
        config=fl.server.ServerConfig(num_rounds=20)
    )
