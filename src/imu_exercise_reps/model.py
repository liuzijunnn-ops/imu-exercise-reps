"""A compact temporal convolutional network for set membership and rep pulses."""

from __future__ import annotations

import torch
from torch import nn


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        padding = (kernel_size // 2) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.norm = nn.BatchNorm1d(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Padding is symmetric, so length is preserved when kernel_size is odd.
        return x + self.drop(self.act(self.norm(self.conv(x))))


class SetRepTCN(nn.Module):
    """Fully convolutional TCN that maps (B, C, T) IMU to set-logits and rep-logits."""

    def __init__(
        self,
        in_channels: int = 12,
        hidden: int = 48,
        kernel_size: int = 5,
        n_blocks: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        dilations = [2 ** i for i in range(n_blocks)]
        self.blocks = nn.ModuleList(
            [TemporalBlock(hidden, kernel_size=kernel_size, dilation=d, dropout=dropout) for d in dilations]
        )
        self.set_head = nn.Conv1d(hidden, 1, kernel_size=1)
        self.rep_head = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        set_logits = self.set_head(h).squeeze(1)
        rep_logits = self.rep_head(h).squeeze(1)
        return set_logits, rep_logits


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
