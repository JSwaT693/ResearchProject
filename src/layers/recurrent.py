import torch
import torch.nn as nn


class MyLSTM(nn.Module):
    """LSTM krok po kroku.  (B, L, d_in) -> stany h z każdego kroku (B, L, d_h) oraz ostatni stan h (B, d_h)."""

    def __init__(self, d_in, d_h):
        super().__init__()
        self.d_h = d_h
        self.W = nn.Linear(d_in, 4 * d_h)              # wejście x -> 4 bramki naraz
        self.U = nn.Linear(d_h, 4 * d_h, bias=False)   # poprzedni stan h -> 4 bramki naraz

    def forward(self, x):
        B, L, _ = x.shape
        h = x.new_zeros(B, self.d_h)             # stan „krótkotrwały” (wyjście)
        c = x.new_zeros(B, self.d_h)             # pamięć
        Wx = self.W(x)                           # część od x liczymy od razu dla wszystkich kroków
        outs = []
        for t in range(L):
            i, f, g, o = (Wx[:, t] + self.U(h)).chunk(4, dim=-1)   # kolejność jak w nn.LSTM
            i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
            c = f * c + i * g                    # f: ile starej pamięci zostawić, i: ile nowej (g) dopisać
            h = o * torch.tanh(c)                # o: ile pamięci pokazać na zewnątrz
            outs.append(h)
        return torch.stack(outs, dim=1), h


class MyGRU(nn.Module):
    """GRU krok po kroku (wersja z PyTorcha). Wejście i wyjście jak w MyLSTM."""

    def __init__(self, d_in, d_h):
        super().__init__()
        self.d_h = d_h
        self.Wx = nn.Linear(d_in, 3 * d_h)       # wejście x -> (r, z, n)
        self.Uh = nn.Linear(d_h, 3 * d_h)        # poprzedni stan h -> (r, z, n)

    def forward(self, x):
        B, L, _ = x.shape
        h = x.new_zeros(B, self.d_h)
        Wx = self.Wx(x)
        outs = []
        for t in range(L):
            xr, xz, xn = Wx[:, t].chunk(3, dim=-1)
            hr, hz, hn = self.Uh(h).chunk(3, dim=-1)
            r = torch.sigmoid(xr + hr)           # reset: ile przeszłości użyć w kandydacie
            z = torch.sigmoid(xz + hz)           # update: ile starego stanu zachować
            n = torch.tanh(xn + r * hn)          # kandydat na nowy stan
            h = (1 - z) * n + z * h              # mieszanka nowego i starego
            outs.append(h)
        return torch.stack(outs, dim=1), h
