# src/server/strategy.py
import flwr as fl
from flwr.common import (
    Parameters,
    Scalar,
    FitRes,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from typing import List, Tuple, Union, Dict, Optional
import numpy as np
import json
import time
from pathlib import Path
import matplotlib.pyplot as plt

class MultimodalFedAvg(fl.server.strategy.FedAvg):
    def __init__(
        self,
        num_clients: int,
        initial_parameters: Parameters,
        config: dict,
        *args, 
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.num_clients = num_clients
        self.config = config
        
        # Initialize two separate global models
        # We start them both with the same initial weights (ImageNet)
        # But they will diverge.
        self.global_mri_weights = parameters_to_ndarrays(initial_parameters)
        self.global_ct_weights = parameters_to_ndarrays(initial_parameters)
        
        # Metrics history
        self.history = []
        self.out_dir = Path(config["fl"]["learning_curve_dir"])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        
        head_name = config.get("client", {}).get("local_classifier", "unknown")
        timestamp = int(time.time())
        self.json_path = self.out_dir / f"metrics_{head_name}_{timestamp}.json"
        self.png_path  = self.out_dir / f"learning_curve_{head_name}_{timestamp}.png"

    def _is_ct_client(self, cid: str) -> bool:
        # Same logic as run_fl.py: First half is CT
        return int(cid) < (self.num_clients // 2)

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager
    ):
        """
        Send MRI weights to MRI clients, CT weights to CT clients.
        """
        # Sample clients
        config = {}
        if self.on_fit_config_fn is not None:
            config = self.on_fit_config_fn(server_round)
            
        sample_size = int(self.num_clients * self.fraction_fit)
        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=self.min_fit_clients
        )

        # Prepare instructions
        fit_ins_list = []
        for client in clients:
            if self._is_ct_client(client.cid):
                # Send CT weights
                params = ndarrays_to_parameters(self.global_ct_weights)
            else:
                # Send MRI weights
                params = ndarrays_to_parameters(self.global_mri_weights)
                
            fit_ins = fl.common.FitIns(parameters=params, config=config)
            fit_ins_list.append((client, fit_ins))
            
        return fit_ins_list

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        
        if not results:
            return None, {}

        # Split results by modality
        mri_results = []
        ct_results = []
        
        for client, fit_res in results:
            if self._is_ct_client(client.cid):
                ct_results.append((parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples))
            else:
                mri_results.append((parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples))

        # Aggregate CT
        if ct_results:
            self.global_ct_weights = self._aggregate(ct_results)
            
        # Aggregate MRI
        if mri_results:
            self.global_mri_weights = self._aggregate(mri_results)
            
        # Return something to satisfy the API (we return MRI weights arbitrarily, 
        # but next round configure_fit will ignore this and use stored weights)
        return ndarrays_to_parameters(self.global_mri_weights), {}

    def configure_evaluate(
        self, server_round: int, parameters: Parameters, client_manager
    ):
        """
        Send correct weights for evaluation.
        """
        if self.fraction_evaluate == 0.0:
            return []

        sample_size = int(self.num_clients * self.fraction_evaluate)
        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=self.min_available_clients
        )

        eval_ins_list = []
        for client in clients:
            if self._is_ct_client(client.cid):
                params = ndarrays_to_parameters(self.global_ct_weights)
            else:
                params = ndarrays_to_parameters(self.global_mri_weights)
                
            eval_ins = fl.common.EvaluateIns(parameters=params, config={})
            eval_ins_list.append((client, eval_ins))
            
        return eval_ins_list

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, fl.common.EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, fl.common.EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        
        if not results:
            return None, {}

        # Aggregate metrics
        # We can track MRI acc and CT acc separately if we want
        mri_accs = []
        ct_accs = []
        
        for client, eval_res in results:
            acc = eval_res.metrics.get("val_accuracy", 0.0)
            if self._is_ct_client(client.cid):
                ct_accs.append(acc)
            else:
                mri_accs.append(acc)
                
        avg_mri = sum(mri_accs)/len(mri_accs) if mri_accs else 0.0
        avg_ct = sum(ct_accs)/len(ct_accs) if ct_accs else 0.0
        avg_total = (sum(mri_accs) + sum(ct_accs)) / len(results)
        
        print(f"Round {server_round} | MRI Acc: {avg_mri:.4f} | CT Acc: {avg_ct:.4f} | Avg: {avg_total:.4f}")
        
        self._save_metrics(server_round, avg_total, avg_mri, avg_ct)
        
        return avg_total, {"val_accuracy": avg_total}

    def _aggregate(self, results):
        # Standard FedAvg aggregation
        # results: List[(weights, num_examples)]
        total_examples = sum([n for _, n in results])
        
        # Initialize with zeros
        weighted_weights = [np.zeros_like(w) for w in results[0][0]]
        
        for weights, num_examples in results:
            for i, layer in enumerate(weights):
                weighted_weights[i] += layer * num_examples
                
        return [w / total_examples for w in weighted_weights]

    def _save_metrics(self, round_num, avg, mri, ct):
        entry = {
            "round": round_num,
            "accuracy": round(avg, 4),
            "mri_accuracy": round(mri, 4),
            "ct_accuracy": round(ct, 4)
        }
        self.history.append(entry)
        
        with open(self.json_path, "w") as f:
            json.dump(self.history, f, indent=2)
            
        # Plot
        rounds = [h["round"] for h in self.history]
        accs = [h["accuracy"] for h in self.history]
        mri_accs = [h["mri_accuracy"] for h in self.history]
        ct_accs = [h["ct_accuracy"] for h in self.history]
        
        plt.figure(figsize=(8, 5))
        plt.plot(rounds, accs, "k--", label="Average", alpha=0.5)
        plt.plot(rounds, mri_accs, "o-", label="MRI Global Model", color="tab:blue")
        plt.plot(rounds, ct_accs, "s-", label="CT Global Model", color="tab:orange")
        plt.xlabel("Round")
        plt.ylabel("Accuracy")
        plt.title("Federated Multimodal Learning (Separate Streams)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(self.png_path)
        plt.close()