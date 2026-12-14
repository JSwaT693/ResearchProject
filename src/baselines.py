import torch
import torch.nn as nn

SEASON = 24   # ETTh1 ma pomiary co godzinę, więc sezon dobowy to 24 kroki


def naive(x, H):
    return x[:, -1, -1:].expand(-1, H).clone()


def seasonal_naive(x, H, season=SEASON):
    L = x.shape[1]
    if L < season:
        raise ValueError(f"seasonal naive potrzebuje L >= {season}, a L = {L}")
    idx = L - season + torch.arange(H, device=x.device) % season
    return x[:, idx, -1]


class Naive(nn.Module):
    def __init__(self, n_features, L, H):
        super().__init__()
        self.H = H

    def forward(self, x):
        return naive(x, self.H)


class SeasonalNaive(nn.Module):
    def __init__(self, n_features, L, H, season=SEASON):
        super().__init__()
        self.H, self.season = H, season

    def forward(self, x):
        return seasonal_naive(x, self.H, self.season)


BASELINES = {"naive": Naive, "seasonal naive": SeasonalNaive}


def build_baseline(name, n_features, L, H, **kw):
    return BASELINES[name](n_features, L, H, **kw)


def errors(pred, y):
    return float(((pred - y) ** 2).mean()), float((pred - y).abs().mean())


if __name__ == "__main__":
    from data import load_dataset

    L, H = 96, 24
    d = load_dataset(L, H)
    print(f"L={L}, H={H}   (MSE i MAE po z-score; MAE °C = MAE · {d.target_std:.2f})")
    for name in BASELINES:
        m = build_baseline(name, d.n_features, L, H)
        for split, X, Y in (("walidacja", d.X_val, d.Y_val), ("test", d.X_test, d.Y_test)):
            mse, mae = errors(m(X), Y)
            print(f"{name:15s} {split:9s}  MSE={mse:.4f}  MAE={mae:.4f}  MAE={mae * d.target_std:.2f} °C")
