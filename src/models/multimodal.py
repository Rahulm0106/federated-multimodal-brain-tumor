# src/models/multimodal.py
import torch
import torch.nn as nn
from typing import Optional
from .backbone import MobileNetV3Backbone


class MultimodalFLModel(nn.Module):
    """
    Global shared model.
    If head is a torch.nn.Module, it is part of the global model (aggregated).
    If head is sklearn, it is local only.
    """
    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        model_cfg = config["model"]

        self.body = MobileNetV3Backbone(
            pretrained=model_cfg.get("pretrained", True),
            freeze=model_cfg.get("freeze_body", False)
        )

        self.feature_dim = self.body.feature_dim
        self.local_head = None

    def forward(self, x):
        features = self.body(x)
        if self.local_head is not None and isinstance(self.local_head, nn.Module):
            return self.local_head(features)
        return features

    def get_features(self, x):
        return self.body(x)

    def set_local_head(self, head):
        self.local_head = head
        # If it's a torch module, register it so it's included in state_dict/parameters
        if isinstance(head, nn.Module):
            self.add_module("head", head)

    def get_gradient_params(self):
        """
        Returns parameters that require gradients.
        """
        return [p for p in self.parameters() if p.requires_grad]