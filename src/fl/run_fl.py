# src/fl/run_fl.py — FINAL WORKING VERSION
import yaml
from pathlib import Path
import flwr as fl
import torch
from src.models.client import FLClient
from src.server.strategy import MultimodalFedAvg
from src.models.multimodal import MultimodalFLModel
from src.models.local_heads import create_head
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

def load_config():
    path = Path(__file__).parents[2] / "configs/default.yaml"
    with open(path) as f:
        return yaml.safe_load(f"{f.read()}")

def main():
    config = load_config()
    log.info("Starting Multimodal FL Simulation")
    log.info(f"  Clients: {config['fl']['num_clients']} | Rounds: {config['fl']['rounds']}")

    # Initialize model to get initial parameters
    # This ensures both MRI and CT global models start from the same (or valid) state
    model = MultimodalFLModel(config)
    
    # Attach head to include its parameters in the global model
    head_name = config["client"].get("local_classifier", "torch_mlp")
    # We need to handle the device for initialization
    device = torch.device("cpu") 
    head = create_head(
        name=head_name, 
        in_features=model.feature_dim, 
        cfg=config.get("client", {}),
        device=device
    )
    model.set_local_head(head)
    
    initial_parameters = fl.common.ndarrays_to_parameters(
        [val.cpu().numpy() for val in model.state_dict().values()]
    )

    strategy = MultimodalFedAvg(
        num_clients=config["fl"]["num_clients"],
        initial_parameters=initial_parameters,
        config=config,
        fraction_fit=config["fl"].get("fraction_fit", 0.25),
        fraction_evaluate=config["fl"].get("fraction_evaluate", 0.2),
        min_fit_clients=2,
        min_available_clients=config["fl"]["num_clients"],
    )

    # CORRECT CLIENT MAPPING
    def client_fn(cid: str):
        client_id = int(cid)
        # First half = CT, second half = MRI
        total = config["fl"]["num_clients"]
        if client_id < total // 2:
            modality = "ct"
            local_client_id = client_id
        else:
            modality = "mri"
            local_client_id = client_id - total // 2
        return FLClient(local_client_id, modality, config).to_client()

    hist = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=config["fl"]["num_clients"],
        client_resources={"num_cpus": 2, "num_gpus": 0.0},
        config=fl.server.ServerConfig(num_rounds=config["fl"]["rounds"]),
        strategy=strategy,
    )

    log.info("Simulation finished!")

    if "val_accuracy" in hist.metrics_centralized and hist.metrics_centralized["val_accuracy"]:
        final_val_acc = hist.metrics_centralized["val_accuracy"][-1][1]
        log.info(f"FINAL VALIDATION ACCURACY: {final_val_acc:.4f}")
    else:
        log.warning("No validation accuracy recorded!")
        final_val_acc = 0.0

    log.info("Run 'python main.py eval' to get FINAL TEST accuracy on held-out test set")

if __name__ == "__main__":
    main()