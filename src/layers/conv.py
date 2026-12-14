import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def my_conv1d(x, w, b=None, dilation=1):
    C_out, _, K = w.shape
    L_out = x.shape[2] - dilation * (K - 1)
    y = x.new_zeros(x.shape[0], C_out, L_out)
    for j in range(K):
        x_j = x[:, :, j * dilation: j * dilation + L_out]   # wejście przesunięte o j·d
        y = y + torch.einsum("oc,bcl->bol", w[:, :, j], x_j)  # wagi j-tej pozycji × wejście
    if b is not None:
        y = y + b[None, :, None]
    return y


class MyConv1d(nn.Module):

    def __init__(self, c_in, c_out, k, dilation=1, causal=False):
        super().__init__()
        self.k, self.dilation, self.causal = k, dilation, causal
        self.weight = nn.Parameter(torch.empty(c_out, c_in, k))
        self.bias = nn.Parameter(torch.empty(c_out))
        # losowanie wag tak samo jak w nn.Conv1d
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(c_in * k)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):                        # (B, C_in, L) -> (B, C_out, L)
        pad = self.dilation * (self.k - 1)       # tyle zer trzeba dodać
        if self.causal:
            x = F.pad(x, (pad, 0))               # wszystkie z lewej
        else:
            x = F.pad(x, (pad // 2, pad - pad // 2))  # po połowie z każdej strony
        return my_conv1d(x, self.weight, self.bias, self.dilation)


class TCNBlock(nn.Module):

    def __init__(self, c_in, c_out, k, dilation, dropout=0.1):
        super().__init__()
        self.conv1 = MyConv1d(c_in, c_out, k, dilation, causal=True)
        self.conv2 = MyConv1d(c_out, c_out, k, dilation, causal=True)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Linear(c_in, c_out) if c_in != c_out else None

    def forward(self, x):                        # (B, C_in, L) -> (B, C_out, L)
        y = self.drop(F.relu(self.conv1(x)))
        y = self.drop(F.relu(self.conv2(y)))
        if self.skip is not None:
            x = self.skip(x.transpose(1, 2)).transpose(1, 2)   # Linear działa na ostatniej osi
        return F.relu(y + x)


def tcn_receptive_field(k, dilations):
    return 1 + 2 * (k - 1) * sum(dilations)
