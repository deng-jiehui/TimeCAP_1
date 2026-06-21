from __future__ import annotations

from math import sqrt
from pathlib import Path

import torch
import torch.nn as nn
from transformers import (
    BertConfig,
    BertModel,
    BertTokenizer,
    GPT2Config,
    GPT2Model,
    GPT2Tokenizer,
    LlamaConfig,
    LlamaModel,
    LlamaTokenizer,
)

from encoder.layers.Embed import PatchEmbedding
from encoder.layers.StandardNorm import Normalize


def _resolve_source(source: str) -> tuple[str, bool]:
    source_path = Path(source)
    if source_path.exists():
        return str(source_path), True
    return source, False


class ReprogrammingLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_llm=None, attention_dropout=0.1):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        batch_size, length, _ = target_embedding.shape
        source_length, _ = source_embedding.shape
        n_heads = self.n_heads

        target_embedding = self.query_projection(target_embedding).view(batch_size, length, n_heads, -1)
        source_embedding = self.key_projection(source_embedding).view(source_length, n_heads, -1)
        value_embedding = self.value_projection(value_embedding).view(source_length, n_heads, -1)

        out = self.reprogramming(target_embedding, source_embedding, value_embedding)
        out = out.reshape(batch_size, length, -1)
        return self.out_projection(out)

    def reprogramming(self, target_embedding, source_embedding, value_embedding):
        _, _, _, dim = target_embedding.shape
        scale = 1.0 / sqrt(dim)
        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)
        attention = self.dropout(torch.softmax(scale * scores, dim=-1))
        return torch.einsum("bhls,she->blhe", attention, value_embedding)


class TimeLLMClassificationAdapter(nn.Module):
    """Discrete-label adaptation of the official Time-LLM forecasting model."""

    def __init__(
        self,
        seq_len: int,
        num_features: int,
        num_classes: int,
        class_names: tuple[str, ...],
        dataset_description: str,
        llm_model: str = "GPT2",
        llm_source: str | None = None,
        llm_layers: int = 6,
        llm_dim: int = 768,
        d_model: int = 16,
        n_heads: int = 8,
        d_ff: int = 32,
        patch_len: int = 16,
        stride: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.seq_len = seq_len
        self.num_features = num_features
        self.num_classes = num_classes
        self.class_names = class_names
        self.description = dataset_description
        self.top_k = 5
        self.d_llm = llm_dim
        self.d_ff = d_ff
        self.patch_len = patch_len
        self.stride = stride

        llm_model = llm_model.upper()
        if llm_model == "LLAMA":
            source = llm_source or "huggyllama/llama-7b"
            source, local_only = _resolve_source(source)
            config = LlamaConfig.from_pretrained(source, local_files_only=local_only)
            config.num_hidden_layers = llm_layers
            config.output_attentions = False
            config.output_hidden_states = False
            self.llm_model = LlamaModel.from_pretrained(source, config=config, local_files_only=local_only)
            self.tokenizer = LlamaTokenizer.from_pretrained(source, local_files_only=local_only)
        elif llm_model == "GPT2":
            source = llm_source or "openai-community/gpt2"
            source, local_only = _resolve_source(source)
            config = GPT2Config.from_pretrained(source, local_files_only=local_only)
            config.num_hidden_layers = llm_layers
            config.output_attentions = False
            config.output_hidden_states = False
            self.llm_model = GPT2Model.from_pretrained(source, config=config, local_files_only=local_only)
            self.tokenizer = GPT2Tokenizer.from_pretrained(source, local_files_only=local_only)
        elif llm_model == "BERT":
            source = llm_source or "google-bert/bert-base-uncased"
            source, local_only = _resolve_source(source)
            config = BertConfig.from_pretrained(source, local_files_only=local_only)
            config.num_hidden_layers = llm_layers
            config.output_attentions = False
            config.output_hidden_states = False
            self.llm_model = BertModel.from_pretrained(source, config=config, local_files_only=local_only)
            self.tokenizer = BertTokenizer.from_pretrained(source, local_files_only=local_only)
        else:
            raise ValueError(f"Unsupported llm_model: {llm_model}")

        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        elif self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})

        for param in self.llm_model.parameters():
            param.requires_grad = False

        self.patch_embedding = PatchEmbedding(d_model, patch_len, stride, stride, dropout)
        self.word_embeddings = self.llm_model.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]
        self.num_tokens = 1000
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)
        self.reprogramming_layer = ReprogrammingLayer(d_model, n_heads, d_ff, llm_dim)
        self.patch_nums = int((seq_len - patch_len) / stride + 2)
        self.head_nf = d_ff * self.patch_nums
        self.norm = Normalize(num_features, affine=False)
        self.dropout = nn.Dropout(dropout)
        self.ln_proj = nn.LayerNorm(self.head_nf * num_features)
        self.out_layer = nn.Linear(self.head_nf * num_features, num_classes)

    def calcute_lags(self, x_enc):
        q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags

    def _build_prompts(self, x_flat: torch.Tensor) -> list[str]:
        min_values = torch.min(x_flat, dim=1)[0]
        max_values = torch.max(x_flat, dim=1)[0]
        medians = torch.median(x_flat, dim=1).values
        lags = self.calcute_lags(x_flat)
        trends = x_flat.diff(dim=1).sum(dim=1)
        label_space = ", ".join(self.class_names)

        prompts = []
        for idx in range(x_flat.shape[0]):
            prompt = (
                f"<|start_prompt|>Dataset description: {self.description} "
                f"Task description: classify the next event label given the previous {self.seq_len} steps; "
                f"Candidate labels: {label_space}. "
                "Input statistics: "
                f"min value {min_values[idx].tolist()[0]}, "
                f"max value {max_values[idx].tolist()[0]}, "
                f"median value {medians[idx].tolist()[0]}, "
                f"the trend of input is {'upward' if trends[idx] > 0 else 'downward'}, "
                f"top 5 lags are: {lags[idx].tolist()}. "
                "<|<end_prompt>|>"
            )
            prompts.append(prompt)
        return prompts

    def forward(self, x_enc: torch.Tensor) -> torch.Tensor:
        x_enc = self.norm(x_enc, "norm")
        batch_size, seq_len, num_features = x_enc.size()

        x_flat = x_enc.permute(0, 2, 1).contiguous().reshape(batch_size * num_features, seq_len, 1)
        tokenized = self.tokenizer(
            self._build_prompts(x_flat),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        )
        prompt_ids = tokenized.input_ids.to(x_enc.device)
        prompt_mask = tokenized.attention_mask.to(x_enc.device)
        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt_ids)

        source_embeddings = self.mapping_layer(self.word_embeddings.permute(1, 0)).permute(1, 0)

        patch_input = x_enc.permute(0, 2, 1).contiguous()
        enc_out, n_vars = self.patch_embedding(patch_input)
        enc_out = self.reprogramming_layer(enc_out, source_embeddings, source_embeddings)
        llm_in = torch.cat([prompt_embeddings, enc_out], dim=1)
        patch_mask = torch.ones(enc_out.shape[:2], dtype=prompt_mask.dtype, device=x_enc.device)
        attention_mask = torch.cat([prompt_mask, patch_mask], dim=1)
        dec_out = self.llm_model(inputs_embeds=llm_in, attention_mask=attention_mask).last_hidden_state
        dec_out = dec_out[:, -self.patch_nums :, : self.d_ff]
        dec_out = dec_out.reshape(batch_size, n_vars, self.patch_nums, self.d_ff)
        dec_out = dec_out.permute(0, 1, 3, 2).contiguous().reshape(batch_size, -1)
        dec_out = self.ln_proj(dec_out)
        dec_out = self.dropout(dec_out)
        return self.out_layer(dec_out)
