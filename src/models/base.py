import torch
import torch.nn as nn

from layers import MyConv1d


class Forecaster(nn.Module):

    def predict(self, x):                        # (B, L, 7) -> (B, H), x już po odjęciu ostatniej godziny
        raise NotImplementedError

    def forward(self, x):                        # x: (B, L, 7), OT to ostatnia kolumna
        last = x[:, -1:, :]                      # ostatnia godzina okna, (B, 1, 7)
        return self.predict(x - last) + last[:, 0, -1:]


class CNNBackbone(nn.Module):
    def __init__(self, n_features, channels=64, k=3, dropout=0.1):
        super().__init__()
        self.conv1 = MyConv1d(n_features, channels, k)
        self.conv2 = MyConv1d(channels, channels, k)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x.transpose(1, 2)                    # (B, 7, L): splot idzie po ostatniej osi (czasie)
        x = self.drop(torch.relu(self.conv1(x)))
        x = self.drop(torch.relu(self.conv2(x)))
        return x.transpose(1, 2)                 # (B, L, 64)
