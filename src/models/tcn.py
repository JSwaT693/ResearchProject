import torch.nn as nn

from layers import TCNBlock, tcn_receptive_field

from .base import Forecaster


class TCN(Forecaster):
    def __init__(self, n_features, L, H, channels=64, k=3, dropout=0.1):
        super().__init__()
        self.dilations = [1]
        while tcn_receptive_field(k, self.dilations) < L:
            self.dilations.append(2 * self.dilations[-1])
        self.receptive_field = tcn_receptive_field(k, self.dilations)
        self.blocks = nn.Sequential(*[
            TCNBlock(n_features if i == 0 else channels, channels, k, d, dropout)
            for i, d in enumerate(self.dilations)])
        self.head = nn.Linear(channels, H)

    def predict(self, x):
        z = self.blocks(x.transpose(1, 2))       # (B, 64, L)
        return self.head(z[:, :, -1])            # ostatni krok widzi całe okno
