import torch

from models import MODELS, build_model, count_params

x = torch.randn(2, 96, 7)
for name in MODELS:
    m = build_model(name, 7, 96, 24)
    print(f"{name:9s} wyjście={tuple(m(x).shape)}  parametry={count_params(m):,}")
