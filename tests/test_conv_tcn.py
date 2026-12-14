import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baselines import BASELINES, build_baseline, naive, seasonal_naive  # noqa: E402
from layers import MyConv1d, TCNBlock, my_conv1d, tcn_receptive_field  # noqa: E402
from models import CNN, TCN, build_model, count_params  # noqa: E402

torch.manual_seed(0)
TOL = 1e-5   # dopuszczalna różnica (błędy zaokrągleń)


def same(a, b):
    return torch.allclose(a, b, atol=TOL)


# splot (vs PyTorch)
def test_conv1d():
    x, w, b = torch.randn(2, 8, 50), torch.randn(16, 8, 3), torch.randn(16)
    for d in (1, 2, 4):
        assert same(my_conv1d(x, w, b, d), F.conv1d(x, w, b, dilation=d))


def test_conv_layer_same_padding():
    my, ref = MyConv1d(7, 16, 3), nn.Conv1d(7, 16, 3, padding=1)
    with torch.no_grad():
        ref.weight.copy_(my.weight); ref.bias.copy_(my.bias)
    x = torch.randn(4, 7, 96)
    assert same(my(x), ref(x))


def test_conv_layer_same_padding_dilated():
    for d in (2, 4):
        my, ref = MyConv1d(7, 16, 3, dilation=d), nn.Conv1d(7, 16, 3, padding=d, dilation=d)
        with torch.no_grad():
            ref.weight.copy_(my.weight); ref.bias.copy_(my.bias)
        x = torch.randn(4, 7, 96)
        assert my(x).shape == (4, 16, 96)
        assert same(my(x), ref(x))


def test_causal_conv_matches_left_padded_conv():
    for d in (1, 2, 4, 8):
        my = MyConv1d(7, 16, 3, dilation=d, causal=True)
        x = torch.randn(4, 7, 96)
        ref = F.conv1d(F.pad(x, (2 * d, 0)), my.weight, my.bias, dilation=d)
        assert my(x).shape == (4, 16, 96)
        assert same(my(x), ref)


# TCN
def test_causal_conv_does_not_see_future():
    for layer in (MyConv1d(8, 16, 3, dilation=4, causal=True), TCNBlock(8, 16, 3, 2).eval()):
        xa = torch.randn(1, 8, 50)
        xb = xa.clone()
        xb[:, :, 30:] += 1.0
        ya, yb = layer(xa), layer(xb)
        assert torch.equal(ya[:, :, :30], yb[:, :, :30])        # przeszłość bez zmian
        assert not torch.allclose(ya[:, :, 30:], yb[:, :, 30:])  # przyszłość się zmienia


def test_tcn_block_matches_pytorch():
    my = TCNBlock(7, 16, 3, dilation=2).eval()
    c1, c2, skip = nn.Conv1d(7, 16, 3, dilation=2), nn.Conv1d(16, 16, 3, dilation=2), nn.Conv1d(7, 16, 1)
    with torch.no_grad():
        c1.weight.copy_(my.conv1.weight); c1.bias.copy_(my.conv1.bias)
        c2.weight.copy_(my.conv2.weight); c2.bias.copy_(my.conv2.bias)
        skip.weight.copy_(my.skip.weight[:, :, None]); skip.bias.copy_(my.skip.bias)
    x = torch.randn(4, 7, 60)
    y = F.relu(c2(F.pad(F.relu(c1(F.pad(x, (4, 0)))), (4, 0))))
    assert same(my(x), F.relu(y + skip(x)))
    assert TCNBlock(16, 16, 3, 1).skip is None   # bez zmiany liczby kanałów skrót to samo x


def test_tcn_receptive_field():
    dil = [1, 2, 4]
    net = nn.Sequential(*[TCNBlock(4, 4, 3, d, dropout=0.0) for d in dil]).double()
    with torch.no_grad():    # same dodatnie wagi, żeby ReLU niczego nie wyzerowało
        for p in net.parameters():
            p.abs_().add_(0.01)
    x = torch.rand(1, 4, 64, dtype=torch.double, requires_grad=True)
    net(x)[0, :, -1].sum().backward()
    seen = int((x.grad.abs().sum(1)[0] > 0).sum())
    assert seen == tcn_receptive_field(3, dil) == 29


def test_tcn_covers_whole_window_with_fewest_blocks():
    """TCN dokłada bloki, aż zasięg obejmie okno L, i ani jednego więcej."""
    for L in (24, 48, 96, 168, 336, 720):
        m = TCN(7, L, 24)
        assert m.dilations == [2 ** i for i in range(len(m.dilations))]
        assert m.receptive_field == tcn_receptive_field(3, m.dilations) >= L
        assert tcn_receptive_field(3, m.dilations[:-1]) < L
    m = TCN(7, 96, 24)
    assert (len(m.blocks), m.receptive_field) == (5, 125)   # dla L=96: 5 bloków, zasięg 125 h


# modele
def test_cnn_and_tcn_shapes():
    for L, H in ((48, 12), (96, 24), (168, 48), (336, 96)):
        x = torch.randn(3, L, 7)
        for name in ("CNN", "TCN"):
            assert build_model(name, 7, L, H)(x).shape == (3, H)


def test_param_counts_match_readme():
    assert count_params(CNN(7, 96, 24)) == 161_240
    assert count_params(TCN(7, 96, 24)) == 114_648


def test_forecaster_follows_level_shift():
    """Forecaster odejmuje ostatnią godzinę okna: przesunięcie całego okna o c przesuwa prognozę o c."""
    x = torch.randn(4, 96, 7)
    for name in ("CNN", "TCN"):
        m = build_model(name, 7, 96, 24).eval()
        assert same(m(x + 3.0), m(x) + 3.0)


def test_tcn_forecast_depends_on_first_hour():
    """Prognoza TCN zależy od całego okna: zmiana pierwszej godziny zmienia wynik (zasięg >= L)."""
    m = TCN(7, 96, 24).double().eval()
    x = torch.randn(1, 96, 7, dtype=torch.double, requires_grad=True)
    m(x).sum().backward()
    assert x.grad[0, 0].abs().sum() > 0


# baselines
def test_naive():
    x = torch.randn(5, 96, 7)
    pred = naive(x, 24)
    assert pred.shape == (5, 24)
    assert torch.equal(pred, x[:, -1:, -1].expand(5, 24))


def test_seasonal_naive():
    x = torch.randn(5, 96, 7)
    assert torch.equal(seasonal_naive(x, 24), x[:, -24:, -1])                 # H = doba
    assert torch.equal(seasonal_naive(x, 12), x[:, -24:-12, -1])              # H < doba
    assert torch.equal(seasonal_naive(x, 48), x[:, -24:, -1].repeat(1, 2))    # H > doba: powtórka
    try:
        seasonal_naive(torch.randn(1, 12, 7), 24)
        assert False, "powinien być błąd dla L < 24"
    except ValueError:
        pass


def test_seasonal_naive_is_exact_on_daily_pattern():
    """Na szeregu, który powtarza się co 24 h, seasonal naive nie myli się wcale, a naive tak."""
    t = torch.arange(96 + 24, dtype=torch.float)
    series = torch.sin(2 * torch.pi * t / 24)[None, :, None].expand(1, -1, 7)
    x, y = series[:, :96], series[:, 96:, -1]
    assert same(seasonal_naive(x, 24), y)
    assert not same(naive(x, 24), y)


def test_baselines_have_model_interface():
    x = torch.randn(2, 96, 7)
    for name in BASELINES:
        m = build_baseline(name, 7, 96, 24)
        assert m(x).shape == (2, 24) and count_params(m) == 0


if __name__ == "__main__":
    tests = [f for name, f in dict(globals()).items() if name.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\nWszystkie testy ({len(tests)}) przeszły.")
