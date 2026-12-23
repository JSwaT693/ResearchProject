from functools import partial

from .base import CNNBackbone, Forecaster
from .cnn import CNN
from .recurrent import CNN_RNN
from .tcn import TCN

MODELS = {
    "CNN": CNN,
    "CNN-LSTM": partial(CNN_RNN, rnn="LSTM"),
    "CNN-GRU": partial(CNN_RNN, rnn="GRU"),
    "TCN": TCN,
}


def build_model(name, n_features, L, H, **kw):
    return MODELS[name](n_features, L, H, **kw)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


__all__ = ["Forecaster", "CNNBackbone", "CNN", "CNN_RNN", "TCN", "MODELS", "build_model", "count_params"]
