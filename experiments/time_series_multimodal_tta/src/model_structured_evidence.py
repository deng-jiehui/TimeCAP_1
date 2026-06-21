from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

try:
    from .structured_evidence_encoder import StructuredEvidenceEncoder
    from .phase_patch_embedding import PhasePatchEmbedding
except ImportError:
    from structured_evidence_encoder import StructuredEvidenceEncoder
    from phase_patch_embedding import PhasePatchEmbedding


REPO_ROOT = Path(__file__).resolve().parents[3]
ENCODER_ROOT = REPO_ROOT / "encoder"
if str(ENCODER_ROOT) not in sys.path:
    sys.path.insert(0, str(ENCODER_ROOT))

from layers.Embed import PatchEmbedding
from layers.SelfAttention_Family import AttentionLayer, FullAttention
from layers.Transformer_EncDec import Encoder, EncoderLayer


class TimeCAPStructuredEvidenceModel(nn.Module):
    """
    Experiment-local TimeCAP variant.

    It keeps the original patch encoder + Transformer fusion pattern, but
    replaces generic text-summary embeddings with one structured evidence token.
    """

    def __init__(self, configs, device: torch.device | str | None = None, patch_len: int = 16, stride: int = 8):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = getattr(configs, "pred_len", 0)
        self.enc_in = configs.enc_in
        self.patch_encoder = getattr(configs, "patch_encoder", "patch")
        self.phase_period = getattr(configs, "phase_period", None)
        self.evidence_mode = getattr(configs, "evidence_mode", "structured")
        self.fusion_mode = getattr(configs, "fusion_mode", "append")
        self.freq_mode = getattr(configs, "freq_mode", "none")
        self.device_ref = torch.device(device) if device is not None else None
        padding = stride

        if self.patch_encoder == "phase":
            self.patch_embedding = PhasePatchEmbedding(
                d_model=configs.d_model,
                seq_len=configs.seq_len,
                phase_period=self.phase_period,
                dropout=configs.dropout,
            )
            self.patch_num = self.patch_embedding.token_num
            self.token_target_width = self.patch_embedding.token_width
        else:
            self.patch_embedding = PatchEmbedding(configs.d_model, patch_len, stride, padding, configs.dropout)
            self.patch_num = int((configs.seq_len - patch_len) / stride + 2)
            self.token_target_width = patch_len
        self.evidence_encoder = StructuredEvidenceEncoder(configs)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, configs.d_model))
        self.reconstruction_head = nn.Linear(configs.d_model, self.token_target_width)
        freq_bins = configs.seq_len // 2 + 1
        self.freq_encoder = nn.Sequential(
            nn.LayerNorm(freq_bins * configs.enc_in),
            nn.Linear(freq_bins * configs.enc_in, configs.d_model),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_model, configs.d_model),
        )
        self.fusion_gate = nn.Sequential(
            nn.LayerNorm(configs.d_model),
            nn.Linear(configs.d_model, configs.d_model),
            nn.GELU(),
            nn.Linear(configs.d_model, configs.d_model),
            nn.Sigmoid(),
        )
        self.modality_embedding = nn.Embedding(3, configs.d_model)
        self.modality_score = nn.Sequential(
            nn.LayerNorm(configs.d_model),
            nn.Linear(configs.d_model, configs.d_model),
            nn.GELU(),
            nn.Linear(configs.d_model, 1),
        )

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=configs.output_attention,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
        )

        extra_tokens = (1 if self.evidence_mode == "structured" else 0) + (1 if self.freq_mode == "token" else 0)
        self.head_nf = configs.d_model * (self.patch_num + extra_tokens)
        self.flatten = nn.Flatten(start_dim=-2)
        self.dropout = nn.Dropout(configs.dropout)
        if self.fusion_mode == "late_gate":
            self.projection = nn.Linear(configs.d_model, configs.num_class)
        else:
            self.projection = nn.Linear(self.head_nf * configs.enc_in, configs.num_class)

    @staticmethod
    def _evidence_to_device(evidence: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
        return {key: value.to(device) if torch.is_tensor(value) else value for key, value in evidence.items()}

    def _normalize_time(self, x_enc_time: torch.Tensor) -> torch.Tensor:
        means = x_enc_time.mean(1, keepdim=True).detach()
        x_enc_time = x_enc_time - means
        stdev = torch.sqrt(torch.var(x_enc_time, dim=1, keepdim=True, unbiased=False) + 1e-5)
        return x_enc_time / stdev

    def _token_targets(self, x_norm: torch.Tensor) -> torch.Tensor:
        if self.patch_encoder == "phase":
            return self.patch_embedding.token_targets(x_norm.permute(0, 2, 1))
        x_patched = self.patch_embedding.padding_patch_layer(x_norm.permute(0, 2, 1))
        x_patched = x_patched.unfold(dimension=-1, size=self.patch_embedding.patch_len, step=self.patch_embedding.stride)
        return torch.reshape(x_patched, (x_patched.shape[0] * x_patched.shape[1], x_patched.shape[2], x_patched.shape[3]))

    def _patch_targets(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self._token_targets(x_norm)

    def _freq_base_token(self, x_norm: torch.Tensor) -> torch.Tensor:
        magnitude = torch.fft.rfft(x_norm, dim=1).abs()
        token = self.freq_encoder(magnitude.reshape(magnitude.shape[0], -1))
        return self.dropout(token)

    @staticmethod
    def _expand_token(token: torch.Tensor, n_vars: int) -> torch.Tensor:
        token = token.unsqueeze(1).repeat(1, n_vars, 1)
        return token.reshape(-1, 1, token.shape[-1])

    def _late_gate_fusion(self, items: list[tuple[int, torch.Tensor]]) -> torch.Tensor:
        modality_ids = torch.tensor([item[0] for item in items], device=items[0][1].device, dtype=torch.long)
        vectors = torch.stack([item[1] for item in items], dim=1)
        typed_vectors = vectors + self.modality_embedding(modality_ids).unsqueeze(0)
        weights = torch.softmax(self.modality_score(typed_vectors).squeeze(-1), dim=1).unsqueeze(-1)
        return torch.sum(vectors * weights, dim=1)

    def forward(
        self,
        x_enc_time: torch.Tensor,
        evidence: dict[str, torch.Tensor],
        patch_mask: torch.Tensor | None = None,
        return_reconstruction: bool = False,
    ):
        device = x_enc_time.device
        evidence = self._evidence_to_device(evidence, device)

        x_enc_time = self._normalize_time(x_enc_time)
        x_norm_for_freq = x_enc_time
        patch_targets = self._token_targets(x_enc_time) if return_reconstruction else None

        x_enc_time = x_enc_time.permute(0, 2, 1)
        enc_out, n_vars = self.patch_embedding(x_enc_time)
        patch_num = enc_out.shape[1]

        if patch_mask is not None:
            patch_mask = patch_mask.to(device=device, dtype=torch.bool)
            if patch_mask.shape != enc_out.shape[:2]:
                raise ValueError(f"patch_mask shape {tuple(patch_mask.shape)} != {tuple(enc_out.shape[:2])}")
            enc_out = torch.where(patch_mask.unsqueeze(-1), self.mask_token.to(device), enc_out)

        evidence_token = None
        if self.evidence_mode == "structured":
            evidence_token = self.dropout(self.evidence_encoder(evidence))

        freq_token = None
        freq_base = None
        if self.freq_mode in {"token", "branch"}:
            freq_base = self._freq_base_token(x_norm_for_freq)
        if self.freq_mode == "token":
            freq_token = self._expand_token(freq_base, n_vars)

        if self.fusion_mode == "late_gate":
            enc_out, attns = self.encoder(enc_out)
            reconstruction = self.reconstruction_head(enc_out[:, :patch_num, :]) if return_reconstruction else None
            enc_structured = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
            price_vec = enc_structured.mean(dim=(1, 2))
            items = [(0, price_vec)]
            if evidence_token is not None:
                items.append((1, evidence_token))
            if freq_base is not None:
                items.append((2, freq_base))
            emb = self._late_gate_fusion(items)
            logits = self.projection(emb)
            if return_reconstruction:
                return logits, emb, {"prediction": reconstruction, "target": patch_targets, "mask": patch_mask}
            return logits, emb

        gate_source = evidence_token if evidence_token is not None else freq_base

        if self.fusion_mode == "gate_append" and gate_source is not None:
            gate = self.fusion_gate(gate_source)
            if gate.dim() == 3:
                gate = gate.squeeze(1)
            if evidence_token is not None:
                evidence_token = evidence_token * gate
            elif freq_base is not None:
                freq_base = freq_base * gate
                freq_token = self._expand_token(freq_base, n_vars)
            gate = gate.unsqueeze(1).repeat(1, n_vars, 1)
            gate = gate.reshape(-1, 1, gate.shape[-1])
            enc_out = enc_out * (1.0 + gate)

        tokens = [enc_out]
        if evidence_token is not None:
            evidence_token = self._expand_token(evidence_token, n_vars)
            tokens.append(evidence_token)
        if freq_token is not None:
            tokens.append(freq_token)

        enc_out = torch.cat(tokens, dim=1)
        enc_out, attns = self.encoder(enc_out)
        reconstruction = self.reconstruction_head(enc_out[:, :patch_num, :]) if return_reconstruction else None
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)

        output_time = self.flatten(enc_out)
        output_time = self.dropout(output_time)
        emb = output_time.reshape(output_time.shape[0], -1)
        logits = self.projection(emb)
        if return_reconstruction:
            return logits, emb, {"prediction": reconstruction, "target": patch_targets, "mask": patch_mask}
        return logits, emb
