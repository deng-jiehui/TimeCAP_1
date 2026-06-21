from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[3]
ENCODER_ROOT = REPO_ROOT / "encoder"
if str(ENCODER_ROOT) not in sys.path:
    sys.path.insert(0, str(ENCODER_ROOT))

from layers.Embed import PositionalEmbedding


class PhasePatchEmbedding(nn.Module):
    """
    PhaseFormer-style tokenization for experiment-local use.

    The input sequence is padded to a phase-period multiple, then reshaped so
    each token collects values from the same phase across cycles.
    """

    def __init__(self, d_model: int, seq_len: int, phase_period: int | None = None, dropout: float = 0.0):
        super().__init__()
        if phase_period is None:
            phase_period = max(2, min(12, seq_len // 4 if seq_len >= 4 else seq_len))
        phase_period = max(1, min(seq_len, int(phase_period)))
        self.phase_period = phase_period
        self.num_cycles = max(1, math.ceil(seq_len / self.phase_period))
        self.padded_len = self.phase_period * self.num_cycles
        self.padding = self.padded_len - seq_len

        self.padding_patch_layer = nn.ReplicationPad1d((0, self.padding))
        self.value_embedding = nn.Linear(self.num_cycles, d_model, bias=False)
        self.phase_embedding = nn.Embedding(self.phase_period, d_model)
        self.position_embedding = PositionalEmbedding(d_model, max_len=self.phase_period)
        self.dropout = nn.Dropout(dropout)

        self.token_num = self.phase_period
        self.token_width = self.num_cycles

    def token_targets(self, x: torch.Tensor) -> torch.Tensor:
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.reshape(x.shape[0], n_vars, self.num_cycles, self.phase_period)
        x = x.transpose(-1, -2)
        return x.reshape(x.shape[0] * n_vars, self.phase_period, self.num_cycles)

    def forward(self, x: torch.Tensor):
        n_vars = x.shape[1]
        x = self.token_targets(x)
        phase_ids = torch.arange(self.phase_period, device=x.device)
        x = self.value_embedding(x) + self.position_embedding(x) + self.phase_embedding(phase_ids)[None, :, :]
        return self.dropout(x), n_vars
