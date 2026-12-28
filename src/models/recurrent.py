import torch.nn as nn

from layers import MyGRU, MyLSTM

from .base import CNNBackbone, Forecaster


class CNN_RNN(Forecaster):
    """Trzon CNN -> LSTM albo GRU -> ostatni stan h -> Linear -> H wartości.

    CNN-LSTM i CNN-GRU to ta sama klasa, różni się tylko warstwa rekurencyjna (parametr rnn).
    """

    def __init__(self, n_features, L, H, rnn="LSTM", channels=64, hidden=64, dropout=0.1):
        super().__init__()
        self.backbone = CNNBackbone(n_features, channels, dropout=dropout)
        self.rnn = MyLSTM(channels, hidden) if rnn == "LSTM" else MyGRU(channels, hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, H)

    def predict(self, x):
        _, h = self.rnn(self.backbone(x))        # h = stan po przeczytaniu całego okna
        return self.head(self.drop(h))
