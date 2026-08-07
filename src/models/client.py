# src/models/client.py — FINAL FIXED VERSION
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
import flwr as fl
from pathlib import Path

from src.models.multimodal import MultimodalFLModel
from src.models.local_heads import create_head
from src.data.preprocess import create_dataloaders


class FLClient(fl.client.NumPyClient):
    def __init__(self, client_id: int, modality: str, config):
        self.client_id = client_id
        self.modality = modality.lower()
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load data
        self.train_loader, self.val_loader, self.test_loader = create_dataloaders(client_id, self.modality)

        # Shared backbone (and potentially head)
        self.model = MultimodalFLModel(config).to(self.device)
        
        # Local head
        head_name = config["client"].get("local_classifier", "torch_mlp")
        self.local_head = create_head(
            name=head_name,
            in_features=self.model.feature_dim,
            cfg=config.get("client", {}),
            device=self.device
        )
        self.model.set_local_head(self.local_head)

        # Feature cache (only used for non-differentiable heads)
        self.features_cache_dir = Path("outputs/features_cache")
        self.features_cache_dir.mkdir(parents=True, exist_ok=True)

    def get_parameters(self, config):
        return [val.cpu().numpy() for val in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        if not parameters:
            return
        state_dict = self.model.state_dict()
        new_state_dict = {}
        for (name, _), ndarray in zip(state_dict.items(), parameters):
            new_state_dict[name] = torch.tensor(ndarray, device=self.device)
        self.model.load_state_dict(new_state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        
        # Check if we can train end-to-end (Backbone + Head)
        if isinstance(self.local_head, nn.Module):
            self._train_end_to_end()
        else:
            self._train_local_head_only()

        num_examples = len(self.train_loader.dataset)
        return self.get_parameters({}), num_examples, {}

    def _train_end_to_end(self):
        """Train the entire model (Backbone + Head) using SGD/Adam"""
        epochs = self.config["fl"].get("local_epochs", 1)
        lr = self.config["client"].get("mlp_learning_rate", 0.001)
        
        # Optimizer for all parameters that require grad
        params = self.model.get_gradient_params()
        if not params:
            return # Nothing to train
            
        optimizer = torch.optim.Adam(params, lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        self.model.train()
        for epoch in range(epochs):
            for images, labels in self.train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                
                outputs = self.model(images) # Forward pass through backbone + head
                loss = criterion(outputs, labels)
                
                loss.backward()
                optimizer.step()
                
        print(f"Client {self.client_id} ({self.modality}) trained {epochs} epochs.")

    def _train_local_head_only(self):
        """Old logic: Extract features, train sklearn head"""
        # Train local head only once if not fitted
        if not self.local_head.is_fitted:
            print(f"Client {self.client_id} ({self.modality}) → Training local head (first round)")
            train_feats, train_labels = self._extract_features(self.train_loader)
            self.local_head.fit(train_feats, train_labels)

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)

        self.model.eval()
        correct = 0
        total = 0
        loss_sum = 0.0
        criterion = nn.CrossEntropyLoss()

        # If head is torch, we can evaluate directly
        if isinstance(self.local_head, nn.Module):
            with torch.no_grad():
                for images, labels in self.val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    loss_sum += loss.item() * len(labels)
                    
                    preds = torch.argmax(outputs, dim=1)
                    correct += (preds == labels).sum().item()
                    total += len(labels)
        else:
            # Sklearn evaluation
            train_feats, train_labels = self._extract_features(self.train_loader)
            val_feats,   val_labels   = self._extract_features(self.val_loader)
            
            # Ensure fitted
            if not self.local_head.is_fitted:
                self.local_head.fit(train_feats, train_labels)
                
            with torch.no_grad():
                val_preds = self.local_head.predict_class(val_feats)
                correct = (val_preds == val_labels).sum().item()
                total = len(val_labels)
                # Cannot easily compute CE loss for RF/DT
                loss_sum = 0.0

        accuracy = correct / total if total > 0 else 0.0
        loss = loss_sum / total if total > 0 else 0.0
        
        print(f"Client {self.client_id:2d} ({self.modality.upper():3s}) | Val Acc: {accuracy:.4f}")

        return loss, total, {
            "val_accuracy": float(accuracy),
        }

    def _extract_features(self, loader):
        features_list = []
        labels_list = []
        self.model.eval()
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self.device)
                feats = self.model.get_features(images)
                features_list.append(feats.cpu())
                labels_list.append(labels)
        return torch.cat(features_list), torch.cat(labels_list)