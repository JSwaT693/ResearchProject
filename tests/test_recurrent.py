import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from layers import MyGRU, MyLSTM  # noqa: E402
from models import build_model, count_params  # noqa: E402

torch.manual_seed(0)
TOL = 1e-5   # dopuszczalna różnica (błędy zaokrągleń)


def same(a, b):
    return torch.allclose(a, b, atol=TOL)


# LSTM (vs PyTorch)
def test_lstm_matches_pytorch():
    my, ref = MyLSTM(8, 16), nn.LSTM(8, 16, batch_first=True)
    with torch.no_grad():
        ref.weight_ih_l0.copy_(my.W.weight); ref.bias_ih_l0.copy_(my.W.bias)
        ref.weight_hh_l0.copy_(my.U.weight); ref.bias_hh_l0.zero_()   # nasz LSTM ma jeden bias, nie dwa
    x = torch.randn(4, 30, 8)
    outs, h = my(x)
    outs_ref, (h_ref, _) = ref(x)
    assert outs.shape == (4, 30, 16) and h.shape == (4, 16)
    assert same(outs, outs_ref)      # stany h ze wszystkich kroków
    assert same(h, h_ref[0])         # ostatni stan h


# GRU (vs PyTorch)
def test_gru_matches_pytorch():
    my, ref = MyGRU(8, 16), nn.GRU(8, 16, batch_first=True)
    with torch.no_grad():
        ref.weight_ih_l0.copy_(my.Wx.weight); ref.bias_ih_l0.copy_(my.Wx.bias)
        ref.weight_hh_l0.copy_(my.Uh.weight); ref.bias_hh_l0.copy_(my.Uh.bias)
    x = torch.randn(4, 30, 8)
    outs, h = my(x)
    outs_ref, h_ref = ref(x)
    assert outs.shape == (4, 30, 16) and h.shape == (4, 16)
    assert same(outs, outs_ref)
    assert same(h, h_ref[0])


# modele
def test_cnn_rnn_shape():
    for L, H in ((48, 12), (96, 24), (168, 48)):
        x = torch.randn(3, L, 7)
        for name in ("CNN-LSTM", "CNN-GRU"):
            assert build_model(name, 7, L, H)(x).shape == (3, H)


def test_cnn_rnn_param_count():
    # stan h ma 64 liczby niezależnie od L, więc długość okna nie zmienia liczby parametrów
    for L in (96, 336):
        assert count_params(build_model("CNN-LSTM", 7, L, 24)) == 48_344
        assert count_params(build_model("CNN-GRU", 7, L, 24)) == 40_280


def test_cnn_rnn_picks_right_layer():
    assert isinstance(build_model("CNN-LSTM", 7, 96, 24).rnn, MyLSTM)
    assert isinstance(build_model("CNN-GRU", 7, 96, 24).rnn, MyGRU)


if __name__ == "__main__":
    tests = [f for name, f in dict(globals()).items() if name.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"\nWszystkie testy ({len(tests)}) przeszły.")
