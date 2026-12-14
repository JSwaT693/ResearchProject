from .base import CNNBackbone, Forecaster
from .cnn import CNN
from .tcn import TCN

MODELS = {
    "CNN": CNN,
    "TCN": TCN,
}


def build_model(name, n_features, L, H, **kw):
    return MODELS[name](n_features, L, H, **kw)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


__all__ = ["Forecaster", "CNNBackbone", "CNN", "TCN", "MODELS", "build_model", "count_params"]
