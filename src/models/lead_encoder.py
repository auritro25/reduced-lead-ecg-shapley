from typing import Sequence
import torch
from torch import nn


class ResidualBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=7, stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.proj = None
        if in_ch != out_ch or stride != 1:
            self.proj = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.proj is None else self.proj(x)
        y = self.conv1(x)
        y = self.bn1(y)
        y = self.act(y)
        y = self.dropout(y)
        y = self.conv2(y)
        y = self.bn2(y)
        return self.act(y + identity)


class SharedLeadEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 256,
        channels: Sequence[int] = (64, 128, 256),
        dropout: float = 0.1,
    ):
        super().__init__()
        layers = []
        in_ch = 1
        for out_ch in channels:
            layers.append(ResidualBlock1D(in_ch, out_ch, stride=2, dropout=dropout))
            in_ch = out_ch
        self.backbone = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(in_ch, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N_leads, T]
        x = x.unsqueeze(1)
        h = self.backbone(x)
        h = self.pool(h).squeeze(-1)
        return self.proj(h)
