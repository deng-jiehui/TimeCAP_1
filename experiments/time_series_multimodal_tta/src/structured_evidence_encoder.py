import torch
from torch import nn


class StructuredEvidenceEncoder(nn.Module):
    """
    Small set encoder for structured evidence states.

    This is experiment-local code. It consumes field ids and numeric values
    decoded from artifacts/evidence_states, then emits one evidence token per
    sample.
    """

    def __init__(self, configs):
        super().__init__()
        self.num_numeric_fields = getattr(configs, "evidence_num_numeric", 5)

        self.feature_embedding = nn.Embedding(configs.evidence_num_features, configs.d_model)
        self.level_embedding = nn.Embedding(configs.evidence_num_levels, configs.d_model)
        self.trend_embedding = nn.Embedding(configs.evidence_num_trends, configs.d_model)
        self.support_embedding = nn.Embedding(configs.evidence_num_supports, configs.d_model)
        self.strength_embedding = nn.Embedding(configs.evidence_num_strengths, configs.d_model)
        self.uncertainty_embedding = nn.Embedding(configs.evidence_num_uncertainty, configs.d_model)
        self.rank_embedding = nn.Embedding(configs.evidence_top_k, configs.d_model)

        self.numeric_projection = nn.Sequential(
            nn.Linear(self.num_numeric_fields, configs.d_model),
            nn.GELU(),
            nn.Linear(configs.d_model, configs.d_model),
        )
        self.item_norm = nn.LayerNorm(configs.d_model)
        self.item_dropout = nn.Dropout(configs.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model,
            nhead=max(1, min(configs.n_heads, configs.d_model)),
            dim_feedforward=configs.d_ff,
            dropout=configs.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(encoder_layer, num_layers=getattr(configs, "evidence_layers", 1))
        self.attn_score = nn.Sequential(
            nn.LayerNorm(configs.d_model),
            nn.Linear(configs.d_model, configs.d_model),
            nn.GELU(),
            nn.Linear(configs.d_model, 1),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(configs.d_model * 2),
            nn.Linear(configs.d_model * 2, configs.d_model),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_model, configs.d_model),
        )

    def forward(self, evidence):
        feature = evidence["feature"].long()
        level = evidence["level"].long()
        trend = evidence["trend"].long()
        support = evidence["support"].long()
        strength = evidence["strength"].long()
        rank = evidence["rank"].long()
        numeric = evidence["numeric"].float()
        mask = evidence["mask"].bool()
        uncertainty = evidence["uncertainty"].long()

        item = (
            self.feature_embedding(feature)
            + self.level_embedding(level)
            + self.trend_embedding(trend)
            + self.support_embedding(support)
            + self.strength_embedding(strength)
            + self.rank_embedding(rank)
            + self.numeric_projection(numeric)
        )
        item = self.item_dropout(self.item_norm(item))

        encoded = self.set_encoder(item, src_key_padding_mask=~mask)
        scores = self.attn_score(encoded).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = torch.sum(encoded * weights, dim=1)

        unc = self.uncertainty_embedding(uncertainty)
        return self.output(torch.cat([pooled, unc], dim=-1))
