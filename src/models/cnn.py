import torch.nn as nn

from .base import CNNBackbone, Forecaster


class CNN(Forecaster):
    def __init__(self, n_features, L, H, channels=64, dropout=0.1):
        super().__init__()
        self.backbone = CNNBackbone(n_features, channels, dropout=dropout)
        self.head = nn.Linear(L * channels, H)

    def predict(self, x):
        return self.head(self.backbone(x).flatten(1))
