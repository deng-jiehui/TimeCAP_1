from __future__ import annotations

import torch
from torch import nn

try:
    from .model_structured_evidence import TimeCAPStructuredEvidenceModel
except ImportError:
    from model_structured_evidence import TimeCAPStructuredEvidenceModel


class RetrievalEvidenceMemory(nn.Module):
    """
    Differentiable in-context memory for TimeCAP-style retrieval.

    The memory stores frozen train-set context vectors and their labels. At
    inference/training time, the current sample embedding retrieves top-k
    neighbors, and their label-conditioned context is returned as compact
    in-context evidence.
    """

    def __init__(
        self,
        d_model: int,
        num_class: int,
        top_k: int = 4,
        temperature: float = 0.2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.top_k = top_k
        self.temperature = temperature
        self.label_embedding = nn.Embedding(num_class, d_model)
        self.context_projection = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.register_buffer("keys", torch.empty(0, d_model), persistent=False)
        self.register_buffer("labels", torch.empty(0, dtype=torch.long), persistent=False)

    def set_memory(self, keys: torch.Tensor, labels: torch.Tensor) -> None:
        if keys.ndim != 2:
            raise ValueError(f"memory keys must be 2D, got {tuple(keys.shape)}")
        if labels.ndim != 1:
            labels = labels.reshape(-1)
        if keys.shape[0] != labels.shape[0]:
            raise ValueError(f"keys/labels size mismatch: {keys.shape[0]} != {labels.shape[0]}")
        self.keys = keys.detach().float()
        self.labels = labels.detach().long()

    def has_memory(self) -> bool:
        return self.keys.numel() > 0 and self.labels.numel() > 0

    def forward(self, query: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not self.has_memory():
            empty = query.new_zeros(query.shape[0], query.shape[1])
            return empty, {
                "indices": query.new_empty(query.shape[0], 0, dtype=torch.long),
                "weights": query.new_empty(query.shape[0], 0),
                "labels": query.new_empty(query.shape[0], 0, dtype=torch.long),
            }

        keys = self.keys.to(query.device)
        labels = self.labels.to(query.device)
        q = torch.nn.functional.normalize(query, dim=-1)
        k = torch.nn.functional.normalize(keys, dim=-1)
        scores = torch.matmul(q, k.t())
        top_k = min(self.top_k, scores.shape[-1])
        values, indices = torch.topk(scores, k=top_k, dim=-1)
        weights = torch.softmax(values / max(self.temperature, 1e-6), dim=-1)

        neighbor_keys = keys[indices]
        neighbor_labels = labels[indices]
        label_tokens = self.label_embedding(neighbor_labels)
        neighbor_context = self.context_projection(torch.cat([neighbor_keys, label_tokens], dim=-1))
        context = torch.sum(neighbor_context * weights.unsqueeze(-1), dim=1)
        return context, {
            "indices": indices.detach(),
            "weights": weights.detach(),
            "labels": neighbor_labels.detach(),
        }


class TimeCAPRetrievalEvidenceModel(TimeCAPStructuredEvidenceModel):
    """
    TimeCAP encoder variant with an in-context retrieval adapter.

    This keeps TimeCAP's patch/evidence Transformer path, then augments the
    flattened sample embedding with a retrieved context vector from train-set
    evidence memory before classification.
    """

    def __init__(self, configs, device: torch.device | str | None = None, patch_len: int = 16, stride: int = 8):
        super().__init__(configs, device=device, patch_len=patch_len, stride=stride)
        self.retrieval_mode = getattr(configs, "retrieval_mode", "none")
        self.retrieval_top_k = int(getattr(configs, "retrieval_top_k", 4))
        self.retrieval_temperature = float(getattr(configs, "retrieval_temperature", 0.2))
        self.retrieval_memory = RetrievalEvidenceMemory(
            d_model=configs.d_model,
            num_class=configs.num_class,
            top_k=self.retrieval_top_k,
            temperature=self.retrieval_temperature,
            dropout=configs.dropout,
        )
        self.query_projection = nn.Sequential(
            nn.LayerNorm(self.projection.in_features),
            nn.Linear(self.projection.in_features, configs.d_model),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_model, configs.d_model),
        )
        self.retrieval_fusion = nn.Sequential(
            nn.LayerNorm(self.projection.in_features + configs.d_model),
            nn.Linear(self.projection.in_features + configs.d_model, self.projection.in_features),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(self.projection.in_features, self.projection.in_features),
        )

    def set_retrieval_memory(self, keys: torch.Tensor, labels: torch.Tensor) -> None:
        self.retrieval_memory.set_memory(keys, labels)

    def retrieval_query(self, emb: torch.Tensor) -> torch.Tensor:
        return self.query_projection(emb)

    def classify_embedding(self, emb: torch.Tensor, return_retrieval: bool = False):
        retrieval_info = None
        if self.retrieval_mode == "memory":
            query = self.retrieval_query(emb)
            context, retrieval_info = self.retrieval_memory(query)
            emb = emb + self.retrieval_fusion(torch.cat([emb, context], dim=-1))
        logits = self.projection(emb)
        if return_retrieval:
            return logits, retrieval_info
        return logits

    def forward(
        self,
        x_enc_time: torch.Tensor,
        evidence: dict[str, torch.Tensor],
        patch_mask: torch.Tensor | None = None,
        return_reconstruction: bool = False,
        return_retrieval: bool = False,
    ):
        if return_reconstruction:
            logits, emb, reconstruction = super().forward(
                x_enc_time,
                evidence,
                patch_mask=patch_mask,
                return_reconstruction=True,
            )
            logits, retrieval_info = self.classify_embedding(emb, return_retrieval=True)
            if return_retrieval:
                return logits, emb, reconstruction, retrieval_info
            return logits, emb, reconstruction

        _, emb = super().forward(x_enc_time, evidence, patch_mask=patch_mask, return_reconstruction=False)
        logits, retrieval_info = self.classify_embedding(emb, return_retrieval=True)
        if return_retrieval:
            return logits, emb, retrieval_info
        return logits, emb
