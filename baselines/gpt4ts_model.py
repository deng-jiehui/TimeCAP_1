from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gpt2.configuration_gpt2 import GPT2Config
from transformers.models.gpt2.modeling_gpt2 import GPT2Model


def _resolve_source(source: str) -> tuple[str, bool]:
    source_path = Path(source)
    if source_path.exists():
        return str(source_path), True
    return source, False


class DataEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, dropout: float):
        super().__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.value_embedding(x))


class GPT4TSClassificationAdapter(nn.Module):
    """TimeCAP adapter of the official GPT4TS classification backbone."""

    def __init__(
        self,
        seq_len: int,
        num_features: int,
        num_classes: int,
        d_model: int = 768,
        patch_size: int = 8,
        stride: int = 4,
        dropout: float = 0.1,
        gpt_layers: int = 6,
        backbone_source: str = "gpt2",
    ) -> None:
        super().__init__()

        self.seq_len = seq_len
        self.patch_size = patch_size
        self.stride = stride
        self.patch_num = (seq_len - patch_size) // stride + 1
        self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
        self.patch_num += 1

        self.enc_embedding = DataEmbedding(num_features * patch_size, d_model, dropout)
        source, local_only = _resolve_source(backbone_source)
        config = GPT2Config.from_pretrained(source, local_files_only=local_only)
        self.gpt2 = GPT2Model.from_pretrained(
            source,
            config=config,
            local_files_only=local_only,
        )
        self.gpt2.h = self.gpt2.h[:gpt_layers]

        for name, param in self.gpt2.named_parameters():
            if "ln" in name or "wpe" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.act = F.gelu
        self.dropout = nn.Dropout(dropout)
        self.ln_proj = nn.LayerNorm(d_model * self.patch_num)
        self.out_layer = nn.Linear(d_model * self.patch_num, num_classes)

    def forward(self, x_enc: torch.Tensor) -> torch.Tensor:
        batch_size, _, num_features = x_enc.shape
        input_x = x_enc.permute(0, 2, 1)
        input_x = self.padding_patch_layer(input_x)
        input_x = input_x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        input_x = input_x.permute(0, 2, 3, 1).reshape(batch_size, self.patch_num, self.patch_size * num_features)
        outputs = self.enc_embedding(input_x)
        outputs = self.gpt2(inputs_embeds=outputs).last_hidden_state
        outputs = self.act(outputs).reshape(batch_size, -1)
        outputs = self.ln_proj(outputs)
        outputs = self.dropout(outputs)
        return self.out_layer(outputs)
