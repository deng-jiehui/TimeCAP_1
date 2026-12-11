from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from .common import REPO_ROOT, compact_text, write_json, write_jsonl
    from .run_incontext import chat_completion_text, parse_label_text
    from .run_timecap_incontext import (
        render_timecap_finance_price_context,
        system_prompt as build_timecap_system_prompt,
        user_prompt as build_timecap_user_prompt,
    )
    from .train_structured_only import (
        TIMECAP_DATASETS,
        TIMECAP_FINANCE_DATASETS,
        TIMECAP_FINANCE_FEATURES,
        TIMECAP_FINANCE_LABEL_NAMES,
        TIMECAP_HEALTHCARE_LABEL_NAMES,
        TIMECAP_WEATHER_LABEL_NAMES,
        build_datasets,
        classification_metrics,
        collate_to_device,
        load_summary_text_embedding_bank,
        load_timecap_finance_records,
        load_timecap_records,
        parse_price_features,
        set_seed,
        MyStructuredModel,
        timecap_dataset_metadata,
    )
    from ..llm_evidence_client import load_env_files
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import REPO_ROOT, compact_text, write_json, write_jsonl
    from llm_evidence_client import load_env_files
    from run_incontext import chat_completion_text, parse_label_text
    from run_timecap_incontext import (
        render_timecap_finance_price_context,
        system_prompt as build_timecap_system_prompt,
        user_prompt as build_timecap_user_prompt,
    )
    from train_structured_only import (
        TIMECAP_DATASETS,
        TIMECAP_FINANCE_DATASETS,
        TIMECAP_FINANCE_FEATURES,
        TIMECAP_FINANCE_LABEL_NAMES,
        TIMECAP_HEALTHCARE_LABEL_NAMES,
        TIMECAP_WEATHER_LABEL_NAMES,
        build_datasets,
        classification_metrics,
        collate_to_device,
        load_summary_text_embedding_bank,
        load_timecap_finance_records,
        load_timecap_records,
        parse_price_features,
        set_seed,
        MyStructuredModel,
        timecap_dataset_metadata,
    )


DEFAULT_SUMMARY_EMBEDDINGS = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "timecap"
    / "qwen3_summary_embeddings_record_aligned_v1.npz"
)

DEFAULT_FINANCE_EVENT_CONTEXT_PATH = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "timecap"
    / "finance_controlled_event_tokens.npz"
)
DEFAULT_EVIDENCE_CONTEXT_FEATURE_PATH = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "timecap"
    / "evidence_context_features.npz"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate test-time adaptation on the pruned multimodal model.")
    parser.add_argument(
        "--method",
        choices=[
            "tda",
            "tpt",
            "lora_ttt",
            "noisy_tta",
            "ttrv",
            "dpe_strict",
            "batclip",
            "vq_ttt",
            "sda",
            "incontext",
            "tda_llm",
            "tda_llm_offline",
            "tda_event",
        ],
        default="tda",
        help="tda: historical cache adaptation baseline; tpt: entropy-minimization gate prompt tuning; lora_ttt: LoRA-TTT baseline adapted to the TimeCAP time-series encoder; noisy_tta: NTTA-paper-adapted TimeCAP OOD detector baseline; ttrv: TTRV-paper-adapted TimeCAP test-time RL baseline; dpe_strict: closer DPE paper baseline with text cumulative prototypes, time-side priority queues, and optional residual optimization; batclip/vq_ttt/sda: paper-adapted TimeCAP baselines for the remaining TTA papers; incontext: fuse MyStructuredModel with released gpt_predict_in-context predictions without TDA; tda_llm: TDA plus online LLM in-context reasoning fusion; tda_llm_offline: fuse with precomputed TimeCAP LLM predictions from dataset files; tda_event: fuse TDA with deterministic finance event-context evidence.",
    )
    parser.add_argument("--run_dir", required=True, help="Training run directory containing summary.json and best_model.pth.")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path. Defaults to <run_dir>/best_model.pth.")
    parser.add_argument("--timecap_dataset", choices=TIMECAP_DATASETS, default=None)
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--summary_text_embedding_path", default=str(DEFAULT_SUMMARY_EMBEDDINGS))
    parser.add_argument("--cache_splits", default="train", help="Comma-separated splits used as the retrieval cache.")
    parser.add_argument(
        "--eval_cache_splits",
        default=None,
        help="Optional cache splits for final eval after tuning. Defaults to --cache_splits.",
    )
    parser.add_argument("--tune_split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--eval_split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--k_values", default="1,3,5,10,20,50")
    parser.add_argument("--alpha_values", default="0,0.25,0.5,1,2,4")
    parser.add_argument("--temperature_values", default="0.05,0.1,0.2,0.5,1.0")
    parser.add_argument(
        "--confidence_threshold_values",
        default="0.0",
        help="Comma-separated cache confidence thresholds. Cache logits are masked out below threshold.",
    )
    parser.add_argument(
        "--cache_update_mode",
        choices=["fixed", "adaptive"],
        default="fixed",
        help="fixed: add cache logits with scalar alpha; adaptive: sample-wise alpha from model uncertainty and cache confidence.",
    )
    parser.add_argument(
        "--base_confidence_threshold_values",
        default="1.0",
        help="Adaptive TDA only: base-model confidence where cache influence decays to zero.",
    )
    parser.add_argument(
        "--adaptive_power_values",
        default="1.0",
        help="Adaptive TDA only: exponent for sample-wise cache gate sharpness.",
    )
    parser.add_argument(
        "--prior_tau_values",
        default="0.0",
        help="Comma-separated train-prior logit calibration strengths. Applies logits - tau * log(train_prior).",
    )
    parser.add_argument(
        "--cache_similarity_mode",
        choices=["fused", "trend_fused", "query_gate", "query_cache_gate"],
        default="fused",
        help="Retrieval similarity: fused embedding, trend-aware fused embedding, query-gate weighted modality segments, or query/cache-gate weighted segments.",
    )
    parser.add_argument("--trend_similarity_weight", type=float, default=0.5)
    parser.add_argument(
        "--cache_logit_mode",
        choices=["log_probs", "probs", "prior_log_probs", "prior_probs"],
        default="probs",
        help="How nearest-neighbor label evidence is converted before adding it to model logits.",
    )
    parser.add_argument("--selection_metric", choices=["f1_macro", "accuracy", "auroc"], default="f1_macro")
    parser.add_argument(
        "--selection_min_delta",
        type=float,
        default=0.0,
        help=(
            "Diagnostic threshold recorded with the selected non-base TTA row. "
            "It does not trigger fallback to alpha=0/base."
        ),
    )
    parser.add_argument(
        "--static_base_stage",
        choices=["raw_model", "evidence_context_adapter"],
        default="evidence_context_adapter",
        help=(
            "Defines the no-TTA base logits for fair baseline comparison. "
            "evidence_context_adapter first fits the static deterministic evidence-context expert on train labels, "
            "selects its gate on the tune split, and uses the resulting logits as the base before TTA. "
            "raw_model is kept only for explicit ablations."
        ),
    )
    parser.add_argument("--tpt_steps_values", default="1", help="Comma-separated TPT optimization step counts.")
    parser.add_argument("--tpt_lr_values", default="0.001", help="Comma-separated TPT adapter learning rates.")
    parser.add_argument(
        "--tpt_confident_fraction_values",
        default="0.5",
        help="Comma-separated fractions of low-entropy augmented views used for entropy minimization.",
    )
    parser.add_argument("--tpt_num_views_values", default="2", help="Comma-separated numbers of TPT augmented views.")
    parser.add_argument(
        "--tpt_adapter",
        choices=["gate", "logit", "gate_logit", "prompt", "prompt_logit", "prompt_gate_logit"],
        default="prompt",
        help="Small test-time adapter optimized by entropy minimization.",
    )
    parser.add_argument("--tpt_noise_std", type=float, default=0.01)
    parser.add_argument("--tpt_scale_std", type=float, default=0.02)
    parser.add_argument("--tpt_mask_ratio", type=float, default=0.0)
    parser.add_argument("--tpt_reg_lambda", type=float, default=0.001)
    parser.add_argument("--lora_ttt_steps_values", default="1")
    parser.add_argument("--lora_ttt_lr_values", default="0.001")
    parser.add_argument("--lora_ttt_rank_values", default="16")
    parser.add_argument("--lora_ttt_alpha_values", default="12")
    parser.add_argument("--lora_ttt_last_layers_values", default="2")
    parser.add_argument(
        "--lora_ttt_scope",
        choices=["price_encoder", "all_attention"],
        default="price_encoder",
        help=(
            "LoRA injection scope. price_encoder matches the paper-adapted baseline; "
            "all_attention wraps every active TimeCAP attention encoder."
        ),
    )
    parser.add_argument(
        "--lora_ttt_loss_values",
        default="mem,reconstruction,combined",
        help="Comma-separated LoRA-TTT objective variants: mem, reconstruction, combined.",
    )
    parser.add_argument(
        "--lora_ttt_target_modules",
        default="q,k,v,o",
        help="Comma-separated attention projections adapted by LoRA in the time-series encoder.",
    )
    parser.add_argument("--lora_ttt_mem_weight_values", default="1.0")
    parser.add_argument("--lora_ttt_reconstruction_weight_values", default="16.0")
    parser.add_argument("--lora_ttt_mask_ratio_values", default="0.5")
    parser.add_argument("--lora_ttt_num_views_values", default="64")
    parser.add_argument(
        "--lora_ttt_confident_fraction_values",
        default="0.1",
        help="Fraction of low-entropy augmented views used for LoRA-TTT losses, following TPT/LoRA-TTT confidence selection.",
    )
    parser.add_argument(
        "--lora_ttt_reconstruction_target",
        choices=["pooled", "token"],
        default="pooled",
        help="pooled matches LoRA-TTT's encoded class-token MSE analogue; token keeps the earlier masked token feature reconstruction.",
    )
    parser.add_argument("--lora_ttt_noise_std", type=float, default=0.01)
    parser.add_argument("--lora_ttt_scale_std", type=float, default=0.02)
    parser.add_argument("--lora_ttt_weight_decay", type=float, default=0.2)
    parser.add_argument("--lora_ttt_grad_clip", type=float, default=4.0)
    parser.add_argument(
        "--lora_ttt_episode",
        choices=["batch", "sample"],
        default="batch",
        help="Episodic reset granularity. sample is closest to paper; batch is faster for smoke/grid runs.",
    )
    parser.add_argument(
        "--ntta_feature_source",
        choices=["fused"],
        default="fused",
        help="Feature given to the AdaND detector. fused uses MyStructuredModel's fused embedding.",
    )
    parser.add_argument(
        "--ntta_threshold_type",
        choices=["adaptive", "fixed"],
        default="adaptive",
        help="adaptive scans thresholds in [0, 1) with the NTTA open-set variance criterion; fixed uses --ntta_fixed_threshold_values.",
    )
    parser.add_argument("--ntta_fixed_threshold_values", default="0.5")
    parser.add_argument("--ntta_queue_length_values", default="512")
    parser.add_argument("--ntta_warmup_queue_steps_values", default="1")
    parser.add_argument("--ntta_detector_lr_values", default="0.001")
    parser.add_argument("--ntta_noise_std_values", default="0.5,1.0")
    parser.add_argument("--ntta_num_noisy_views_values", default="1")
    parser.add_argument(
        "--ntta_fusion_values",
        default="confidence_smoothing",
        help=(
            "Comma-separated NTTA classification fusions. confidence_smoothing smooths detector-OOD samples "
            "toward the train class prior; none is detector-only diagnostics and keeps classification equal to base."
        ),
    )
    parser.add_argument("--ntta_smoothing_strength_values", default="1.0")
    parser.add_argument("--ntta_detector_weight_decay", type=float, default=0.0)
    parser.add_argument(
        "--ttrv_adapter",
        choices=["linear", "logit_bias"],
        default="linear",
        help="Trainable policy adapter for TimeCAP-adapted TTRV. Base MyStructuredModel parameters stay frozen.",
    )
    parser.add_argument("--ttrv_steps_values", default="1")
    parser.add_argument("--ttrv_lr_values", default="0.001")
    parser.add_argument("--ttrv_num_rollouts_values", default="8")
    parser.add_argument("--ttrv_sample_temperature_values", default="1.0")
    parser.add_argument("--ttrv_reward_alpha_values", default="0.0,0.5,1.0")
    parser.add_argument("--ttrv_kl_beta_values", default="0.01")
    parser.add_argument("--ttrv_clip_eps_values", default="0.2")
    parser.add_argument("--ttrv_weight_decay", type=float, default=0.0)
    parser.add_argument("--ttrv_grad_clip", type=float, default=4.0)
    parser.add_argument(
        "--ttrv_advantage_scope",
        choices=["sample", "batch"],
        default="batch",
        help=(
            "sample normalizes rewards within each input's rollout group; batch normalizes over the mini-batch "
            "so the empirical entropy reward remains active in this class-policy adaptation."
        ),
    )
    parser.add_argument("--dpe_init_splits", default="train", help="Comma-separated splits used to initialize DPE class prototypes.")
    parser.add_argument("--dpe_init_max_batches", type=int, default=None)
    parser.add_argument("--dpe_alpha_values", default="0,0.25,0.5,1,2")
    parser.add_argument("--dpe_temperature_values", default="0.05,0.1,0.2,0.5")
    parser.add_argument("--dpe_momentum_values", default="0.9,0.95,0.99")
    parser.add_argument("--dpe_confidence_threshold_values", default="0.0,0.6,0.7,0.8")
    parser.add_argument("--dpe_time_series_weight_values", default="1.0")
    parser.add_argument("--dpe_evidence_weight_values", default="1.0")
    parser.add_argument("--dpe_strict_temperature_values", default="0.1")
    parser.add_argument("--dpe_strict_queue_size_values", default="3")
    parser.add_argument("--dpe_strict_text_entropy_threshold_values", default="0.1")
    parser.add_argument("--dpe_strict_affinity_alpha_values", default="6.0")
    parser.add_argument("--dpe_strict_affinity_beta_values", default="5.0")
    parser.add_argument("--dpe_strict_residual_steps_values", default="1")
    parser.add_argument("--dpe_strict_residual_lr_values", default="0.0005")
    parser.add_argument("--dpe_strict_alignment_lambda_values", default="0.5")
    parser.add_argument("--batclip_adapter", choices=["linear", "lora"], default="linear")
    parser.add_argument("--batclip_steps_values", default="1")
    parser.add_argument("--batclip_lr_values", default="0.0")
    parser.add_argument("--batclip_momentum_values", default="0.9,0.95")
    parser.add_argument("--batclip_confidence_threshold_values", default="0.0,0.6,0.75")
    parser.add_argument("--batclip_alignment_weight_values", default="0.25,0.5,1.0")
    parser.add_argument("--batclip_entropy_weight_values", default="0.0,0.25")
    parser.add_argument("--batclip_kl_weight_values", default="0.25,0.5")
    parser.add_argument("--batclip_queue_size_values", default="8")
    parser.add_argument("--batclip_temperature_values", default="0.1,0.2")
    parser.add_argument("--batclip_text_source", choices=["summary_text", "evidence_context"], default="summary_text")
    parser.add_argument("--vq_ttt_filter", choices=["fft_low_rank", "conv_low_rank", "phase_gate"], default="fft_low_rank")
    parser.add_argument("--vq_ttt_rank_values", default="4")
    parser.add_argument("--vq_ttt_steps_values", default="1")
    parser.add_argument("--vq_ttt_lr_values", default="0.01")
    parser.add_argument("--vq_ttt_lora_rank_values", default="0")
    parser.add_argument("--vq_ttt_lora_alpha_values", default="0.0")
    parser.add_argument("--vq_ttt_lora_layers", choices=["shallow", "last", "none"], default="none")
    parser.add_argument("--vq_ttt_entropy_weight_values", default="1.0")
    parser.add_argument("--vq_ttt_consistency_weight_values", default="0.25")
    parser.add_argument("--vq_ttt_reconstruction_weight_values", default="0.01")
    parser.add_argument("--vq_ttt_num_views_values", default="1")
    parser.add_argument("--vq_ttt_noise_std", type=float, default=0.01)
    parser.add_argument("--vq_ttt_mask_ratio", type=float, default=0.0)
    parser.add_argument("--vq_ttt_max_filter_delta", type=float, default=0.25)
    parser.add_argument("--sda_generator", choices=["bootstrap", "diffusion_proxy"], default="bootstrap")
    parser.add_argument("--sda_num_synthetic_per_class_values", default="16")
    parser.add_argument("--sda_noise_std_values", default="0.05,0.1")
    parser.add_argument("--sda_warp_strength_values", default="0.25")
    parser.add_argument("--sda_alpha_values", default="0.25,0.5,1.0")
    parser.add_argument("--sda_temperature_values", default="0.1,0.2")
    parser.add_argument("--sda_transform_strength_values", default="0.25,0.5")
    parser.add_argument("--sda_mix_diffusion_weight_values", default="0.0,0.25")
    parser.add_argument("--sda_synthetic_seed", type=int, default=2026)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--cache_max_batches", type=int, default=None)
    parser.add_argument("--tune_max_batches", type=int, default=None)
    parser.add_argument("--eval_max_batches", type=int, default=None)
    parser.add_argument("--llm_prompt_mode", choices=["price", "summary", "price_plus_summary"], default="price_plus_summary")
    parser.add_argument(
        "--llm_prompt_style",
        choices=["generic", "timecap_finance"],
        default="generic",
        help="Prompt renderer for online TDA+LLM. generic supports finance/weather/healthcare; timecap_finance preserves the older finance wording.",
    )
    parser.add_argument(
        "--llm_prompt_strategy",
        choices=["nearest", "class_balanced", "tda_prior", "class_balanced_tda_prior"],
        default="nearest",
        help="How TDA modifies the in-context prompt: nearest examples only, class-balanced examples, TDA prior text, or both.",
    )
    parser.add_argument("--llm_summary_chars", type=int, default=1200)
    parser.add_argument("--llm_example_k", type=int, default=4)
    parser.add_argument("--llm_retrieval_pool_k", type=int, default=20)
    parser.add_argument("--llm_prompt_temperature", type=float, default=0.1)
    parser.add_argument("--llm_beta_values", default="1.0")
    parser.add_argument(
        "--offline_llm_source",
        choices=["incontext", "text", "time", "all"],
        default="incontext",
        help="Which precomputed TimeCAP LLM prediction files to fuse: incontext, text-only, or time-only.",
    )
    parser.add_argument(
        "--offline_llm_protocol",
        choices=["test_time", "tune_calibrated_diagnostic"],
        default="test_time",
        help=(
            "Protocol for LLM/in-context fusion. test_time is the main protocol and reads/applies "
            "in-context predictions on the test split only. tune_calibrated_diagnostic preserves "
            "the older tune/eval LLM grid for diagnostics and must not be reported as the main result."
        ),
    )
    parser.add_argument(
        "--offline_llm_fusion_mode",
        choices=[
            "onehot",
            "vote_probs",
            "agreement_only",
            "disagreement_only",
            "confidence_gate",
            "prob_mixture",
            "adaptive_mixture",
            "consensus_uncertain_mixture",
            "cache_agreement_gate",
            "tda_or_cache_agreement_gate",
            "minority_boost_agreement_gate",
            "reliability_weighted_mixture",
            "support_routed_reliability_mixture",
            "meta_reliability_gate",
        ],
        default="onehot",
        help="How existing offline LLM predictions are converted/fused before adding to logits.",
    )
    parser.add_argument(
        "--offline_llm_class_beta_values",
        default=None,
        help="Optional semicolon-separated class beta vectors, e.g. '0,0,0;0.5,0.25,1.0'. Overrides scalar --llm_beta_values for offline fusion.",
    )
    parser.add_argument(
        "--offline_llm_source_beta_values",
        default=None,
        help="Optional semicolon-separated source beta vectors for source=all, e.g. '1,0,0;1,0.5,0.25' in [incontext,text,time] order.",
    )
    parser.add_argument("--offline_llm_confidence_threshold_values", default="0.67")
    parser.add_argument(
        "--reliable_gate_cache_confidence_threshold_values",
        default=None,
        help=(
            "Comma-separated support-cache confidence thresholds used by agreement/minority/reliability gates. "
            "Defaults to --offline_llm_confidence_threshold_values for backward-compatible coupling."
        ),
    )
    parser.add_argument(
        "--offline_llm_label_confidence",
        type=float,
        default=1.0,
        help=(
            "Smooth offline LLM one-hot predictions to this top-label confidence. "
            "Use values below 1.0 to avoid overconfident probability fusion."
        ),
    )
    parser.add_argument("--meta_gate_steps", type=int, default=300)
    parser.add_argument("--meta_gate_lr", type=float, default=0.05)
    parser.add_argument("--meta_gate_l2", type=float, default=0.01)
    parser.add_argument("--meta_gate_init_bias", type=float, default=-2.0)
    parser.add_argument("--meta_gate_min_train_available", type=int, default=20)
    parser.add_argument(
        "--reliable_gate_cache_mode",
        choices=["probs", "prior_log_probs"],
        default="probs",
        help=(
            "Cache evidence used by cache_agreement_gate/tda_or_cache_agreement_gate. "
            "prior_log_probs reduces majority-class cache support bias."
        ),
    )
    parser.add_argument(
        "--offline_llm_fallback_source",
        choices=["tda"],
        default="tda",
        help=(
            "Fallback distribution used by agreement-style probability fusion when the LLM gate is weak: "
            "keeps the TDA-updated logits so rejected LLM labels do not revert to the raw base model."
        ),
    )
    parser.add_argument(
        "--event_context_adapter_path",
        default=str(DEFAULT_FINANCE_EVENT_CONTEXT_PATH),
        help="Controlled finance event-context token .npz used by --method tda_event.",
    )
    parser.add_argument(
        "--evidence_context_feature_path",
        default=str(DEFAULT_EVIDENCE_CONTEXT_FEATURE_PATH),
        help="Unified deterministic evidence-context .npz used by the v2 test-time in-context protocol.",
    )
    parser.add_argument("--evidence_context_c_values", default="0.01,0.03,0.1,0.3,1.0")
    parser.add_argument("--evidence_context_gate_values", default="0,0.1,0.2,0.3,0.4,0.5")
    parser.add_argument(
        "--disable_evidence_context_adapter",
        action="store_true",
        default=False,
        help="Disable post-hoc evidence-context expert for an explicit ablation.",
    )
    parser.add_argument("--event_context_beta_values", default="0.0,0.25,0.5,0.75,1.0")
    parser.add_argument("--event_context_confidence_threshold_values", default="0.0,0.45,0.55,0.65")
    parser.add_argument(
        "--event_context_fusion_mode",
        choices=[
            "confidence_gate",
            "prob_mixture",
            "adaptive_mixture",
            "cache_agreement_gate",
            "tda_or_cache_agreement_gate",
            "minority_boost_agreement_gate",
            "reliability_weighted_mixture",
            "support_routed_reliability_mixture",
        ],
        default="support_routed_reliability_mixture",
        help="How deterministic event-context evidence is fused with TDA logits.",
    )
    parser.add_argument(
        "--event_context_fallback_source",
        choices=["tda"],
        default="tda",
        help="Fallback distribution for event-context probability fusion; keeps TDA-updated logits.",
    )
    parser.add_argument(
        "--offline_llm_incontext_k",
        type=int,
        default=5,
        help="Neighbor count tag used in gpt_predict_in-context filenames, e.g. k5_*.txt.",
    )
    parser.add_argument("--llm_base_url", default=None)
    parser.add_argument("--llm_api_key", default=None)
    parser.add_argument("--llm_api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--llm_model", default=None)
    parser.add_argument("--llm_temperature", type=float, default=0.0)
    parser.add_argument("--llm_max_tokens", type=int, default=24)
    parser.add_argument("--llm_top_p", type=float, default=1.0)
    parser.add_argument("--llm_timeout", type=float, default=60.0)
    parser.add_argument("--llm_retries", type=int, default=3)
    parser.add_argument("--llm_retry_backoff", type=float, default=2.0)
    parser.add_argument("--llm_thinking_type", choices=["enabled", "disabled"], default="disabled")
    parser.add_argument("--llm_dry_run", action="store_true", default=False)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def parse_ints(value: str) -> list[int]:
    items = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not items:
        raise ValueError("Expected at least one integer value.")
    return items


def parse_floats(value: str) -> list[float]:
    items = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not items:
        raise ValueError("Expected at least one float value.")
    return items


def parse_strings(value: str, valid: set[str] | None = None) -> list[str]:
    items = [part.strip() for part in value.split(",") if part.strip()]
    if not items:
        raise ValueError("Expected at least one string value.")
    if valid is not None:
        invalid = [item for item in items if item not in valid]
        if invalid:
            raise ValueError(f"Unexpected value(s): {invalid}. Valid values: {sorted(valid)}")
    return items


def parse_class_beta_vectors(value: str | None, num_classes: int) -> list[list[float]]:
    if not value:
        return []
    vectors = []
    for chunk in value.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [float(part.strip()) for part in chunk.split(",") if part.strip()]
        if len(parts) != num_classes:
            raise ValueError(f"Expected {num_classes} class beta values, got {parts}")
        vectors.append(parts)
    return vectors


def parse_source_beta_vectors(value: str | None, num_sources: int) -> list[list[float]]:
    if not value:
        return []
    vectors = []
    for chunk in value.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [float(part.strip()) for part in chunk.split(",") if part.strip()]
        if len(parts) != num_sources:
            raise ValueError(f"Expected {num_sources} source beta values, got {parts}")
        vectors.append(parts)
    return vectors


def load_timecap_summary_text_bank(
    data_root: str | Path,
    datasets: tuple[str, ...] | list[str],
    max_chars: int,
) -> dict[str, str]:
    bank: dict[str, str] = {}
    root = Path(data_root)
    for dataset in datasets:
        if dataset.startswith("finance_"):
            summary_dir = root / "finance" / "gpt_summary"
            if not summary_dir.exists():
                continue
            for path in sorted(summary_dir.glob("*.txt"), key=lambda item: item.stem):
                text = compact_text(path.read_text(encoding="utf-8", errors="ignore"), max_chars=max_chars)
                bank[f"{dataset}_{path.stem}"] = text
        elif dataset.startswith("weather_"):
            city = dataset.split("_", 1)[1]
            summary_dir = root / "weather" / "gpt_summary"
            if not summary_dir.exists():
                continue
            for path in sorted(summary_dir.glob(f"{city}_*.txt"), key=lambda item: item.stem):
                parts = path.stem.split("_", 1)
                if len(parts) != 2:
                    continue
                text = compact_text(path.read_text(encoding="utf-8", errors="ignore"), max_chars=max_chars)
                bank[f"{dataset}_{parts[1]}"] = text
        elif dataset.startswith("healthcare_"):
            indicator = dataset.split("_", 1)[1]
            summary_dir = root / "healthcare" / "gpt_summary"
            if not summary_dir.exists():
                continue
            for path in sorted(summary_dir.glob(f"*_{indicator}.txt"), key=lambda item: item.stem):
                raw_id = path.stem[: -(len(indicator) + 1)]
                if not raw_id:
                    continue
                text = compact_text(path.read_text(encoding="utf-8", errors="ignore"), max_chars=max_chars)
                bank[f"{dataset}_{raw_id}"] = text
    return bank


def build_llm_prompt_text(sample: dict, summary_text: str, prompt_mode: str, summary_chars: int) -> str:
    if sample.get("timecap_dataset", "").startswith("finance_"):
        return build_finance_llm_prompt_text(sample, summary_text, prompt_mode, summary_chars)
    return build_generic_llm_prompt_text(sample, summary_text, prompt_mode, summary_chars)


def build_finance_llm_prompt_text(sample: dict, summary_text: str, prompt_mode: str, summary_chars: int) -> str:
    parts = [
        f"Ticker: {sample['ticker']}",
        f"Prediction date: {sample['prediction_date']}",
    ]
    if prompt_mode in {"price", "price_plus_summary"}:
        parts.append("Price context:")
        parts.append(render_timecap_finance_price_context(sample))
    if prompt_mode in {"summary", "price_plus_summary"}:
        parts.append("GPT market summary:")
        summary = compact_text(summary_text or "", max_chars=summary_chars)
        parts.append(summary if summary else "No GPT summary")
    return "\n".join(parts)


def render_generic_time_series_context(sample: dict, max_rows: int = 32) -> str:
    rows = sample.get("x_price", [])
    if not rows:
        return "No structured time-series rows are available."
    lines = [
        f"Dataset: {sample.get('timecap_dataset', sample.get('source', 'unknown'))}",
        f"Target: {sample.get('ticker', '')}",
        f"Prediction date: {sample.get('prediction_date', '')}",
        f"History window: {sample.get('history_window_start', '')} to {sample.get('history_window_end', '')}",
        "Observed rows:",
    ]
    keep_rows = rows[-max_rows:]
    for row in keep_rows:
        values = []
        for key, value in row.items():
            if key == "date":
                continue
            try:
                values.append(f"{key}={float(value):.6g}")
            except (TypeError, ValueError):
                values.append(f"{key}={value}")
        lines.append(f"{row.get('date', '')}: " + ", ".join(values))
    return "\n".join(lines)


def build_generic_llm_prompt_text(sample: dict, summary_text: str, prompt_mode: str, summary_chars: int) -> str:
    parts = [
        f"Dataset: {sample.get('timecap_dataset', sample.get('source', 'unknown'))}",
        f"Target: {sample.get('ticker', '')}",
        f"Prediction date: {sample.get('prediction_date', '')}",
    ]
    if prompt_mode in {"price", "price_plus_summary"}:
        parts.append("Time-series context:")
        parts.append(render_generic_time_series_context(sample))
    if prompt_mode in {"summary", "price_plus_summary"}:
        parts.append("GPT summary:")
        summary = compact_text(summary_text or "", max_chars=summary_chars)
        parts.append(summary if summary else "No GPT summary")
    return "\n".join(parts)


def build_llm_system_prompt(
    class_names: tuple[str, ...] | list[str],
    dataset_name: str = "",
    prompt_style: str = "generic",
) -> str:
    if prompt_style == "timecap_finance":
        return (
            build_timecap_system_prompt(class_names)
            + " Think step by step internally from the retrieved examples and the current market context before choosing the label."
        )
    labels = ", ".join(class_names)
    return (
        "You are a cautious time-series event forecaster. "
        f"The dataset is {dataset_name or 'a TimeCAP dataset'}. "
        "Use retrieved historical examples and the current sample context as calibration evidence. "
        "Reason internally, but respond with exactly one label and no extra text. "
        f"Allowed labels: {labels}."
    )


OFFLINE_LLM_SOURCE_DIRS = {
    "incontext": "gpt_predict_in-context",
    "text": "gpt_predict_text",
    "time": "gpt_predict_time",
}


def parse_offline_llm_label(text: str, dataset: str) -> int | None:
    if dataset.startswith("finance_"):
        legacy = parse_label_text(text)
        if legacy is not None:
            return int(legacy)
        class_names = TIMECAP_FINANCE_LABEL_NAMES
    elif dataset.startswith("weather_"):
        class_names = TIMECAP_WEATHER_LABEL_NAMES
    elif dataset.startswith("healthcare_"):
        class_names = TIMECAP_HEALTHCARE_LABEL_NAMES
    else:
        return None

    first_line = (text or "").strip().splitlines()[0].strip().lower() if (text or "").strip() else ""
    first_line = re.sub(r"^[\"'`*\s]+|[\"'`*\s.。,:：;；]+$", "", first_line)
    for label_id, label in sorted(enumerate(class_names), key=lambda item: len(item[1]), reverse=True):
        if first_line == label or first_line.startswith(label + " ") or first_line.startswith(label + "\t"):
            return int(label_id)
    return None


def iter_offline_llm_prediction_paths(
    data_root: str | Path,
    source: str,
    incontext_k: int,
):
    if source not in OFFLINE_LLM_SOURCE_DIRS:
        raise ValueError(f"Unsupported offline LLM source: {source}")
    root = Path(data_root)
    source_dirname = OFFLINE_LLM_SOURCE_DIRS[source]
    for domain in ("finance", "weather", "healthcare"):
        source_dir = root / domain / source_dirname
        if not source_dir.exists():
            continue
        if source == "incontext":
            if domain == "weather":
                pattern = f"*_k{int(incontext_k)}_*_ref*.txt"
            else:
                pattern = f"k{int(incontext_k)}_*_ref*.txt"
        else:
            pattern = "*.txt"
        for path in sorted(source_dir.glob(pattern)):
            yield domain, path


def sample_id_from_offline_prediction_path(
    domain: str,
    source: str,
    path: Path,
    incontext_k: int,
) -> str | None:
    stem = path.stem
    if domain == "weather":
        if source == "incontext":
            match = re.fullmatch(rf"([a-z]+)_k{int(incontext_k)}_(\d+)_ref(?:_int)?", stem)
        else:
            match = re.fullmatch(r"([a-z]+)_(\d+)", stem)
        if not match:
            return None
        city, raw_id = match.group(1), match.group(2)
        return f"weather_{city}_{raw_id}"

    if domain in {"finance", "healthcare"}:
        if source == "incontext":
            match = re.fullmatch(rf"k{int(incontext_k)}_(\d+)_([A-Za-z0-9]+)_ref(?:_int)?", stem)
        else:
            match = re.fullmatch(r"(\d+)_([A-Za-z0-9]+)", stem)
        if not match:
            return None
        raw_id, indicator = match.group(1), match.group(2).lower()
        return f"{domain}_{indicator}_{raw_id}"
    return None


def load_offline_llm_prediction_bank(
    data_root: str | Path,
    source: str,
    incontext_k: int,
) -> dict[str, int]:
    bank: dict[str, int] = {}
    for domain, path in iter_offline_llm_prediction_paths(data_root, source, incontext_k):
        sample_id = sample_id_from_offline_prediction_path(domain, source, path, incontext_k)
        if sample_id is None:
            continue
        dataset = "_".join(sample_id.split("_")[:2])
        text = (path.read_text(encoding="utf-8", errors="ignore") or "").strip()
        label_id = parse_offline_llm_label(text, dataset)
        if label_id is None:
            continue
        bank[sample_id] = int(label_id)
    return bank


def load_offline_llm_prediction_banks(
    data_root: str | Path,
    source: str,
    incontext_k: int,
) -> dict[str, dict[str, int]]:
    sources = ("incontext", "text", "time") if source == "all" else (source,)
    return {
        name: load_offline_llm_prediction_bank(data_root, name, incontext_k)
        for name in sources
    }


def offline_llm_onehot_logits(
    outputs: dict,
    offline_bank: dict[str, int],
    num_classes: int,
) -> tuple[torch.Tensor, list[dict]]:
    logits = torch.zeros((len(outputs["sample_ids"]), num_classes), dtype=torch.float32)
    rows = []
    for idx, sample_id in enumerate(outputs["sample_ids"]):
        pred = offline_bank.get(sample_id)
        if pred is not None:
            logits[idx, int(pred)] = 1.0
        rows.append(
            {
                "sample_id": sample_id,
                "ticker": outputs["tickers"][idx],
                "y_true": int(outputs["labels"][idx].item()),
                "llm_pred": int(pred) if pred is not None else None,
            }
        )
    return logits, rows


def offline_llm_source_probs(
    outputs: dict,
    offline_banks: dict[str, dict[str, int]],
    num_classes: int,
) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    num_samples = len(outputs["sample_ids"])
    source_names = list(offline_banks)
    probs = torch.zeros((num_samples, len(source_names), num_classes), dtype=torch.float32)
    available = torch.zeros((num_samples, len(source_names)), dtype=torch.bool)
    confidence = torch.zeros((num_samples, len(source_names)), dtype=torch.float32)
    rows = []
    for idx, sample_id in enumerate(outputs["sample_ids"]):
        vote_by_source = {}
        for source_idx, source in enumerate(source_names):
            pred = offline_banks[source].get(sample_id)
            vote_by_source[source] = int(pred) if pred is not None else None
            if pred is not None:
                probs[idx, source_idx, int(pred)] = 1.0
                available[idx, source_idx] = True
                confidence[idx, source_idx] = 1.0
        rows.append(
            {
                "sample_id": sample_id,
                "ticker": outputs["tickers"][idx],
                "y_true": int(outputs["labels"][idx].item()),
                "votes": vote_by_source,
            }
        )
    return source_names, probs, available, confidence, rows


def aggregate_offline_llm_sources(
    source_probs: torch.Tensor,
    source_available: torch.Tensor,
    source_confidence: torch.Tensor,
    source_beta_vector: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if source_probs.ndim != 3:
        raise ValueError(f"Expected source_probs to have shape [n, s, c], got {tuple(source_probs.shape)}")
    if source_beta_vector.ndim != 1 or source_beta_vector.shape[0] != source_probs.shape[1]:
        raise ValueError(
            f"Expected source_beta_vector to have shape [{source_probs.shape[1]}], got {tuple(source_beta_vector.shape)}"
        )
    weights = source_beta_vector.to(dtype=source_probs.dtype).view(1, -1, 1)
    source_mask = source_available.unsqueeze(-1).float()
    weighted_sum = (source_probs * weights * source_mask).sum(dim=1)
    total_weight = (source_available.float() * source_beta_vector.view(1, -1)).sum(dim=1)
    probs = weighted_sum / total_weight.unsqueeze(-1).clamp_min(1e-8)
    probs = torch.where(total_weight.unsqueeze(-1) > 0, probs, torch.zeros_like(probs))
    coverage = (total_weight > 0).float()
    confidence = torch.max(probs, dim=-1).values
    return probs, coverage, confidence


def offline_llm_vote_probs(
    outputs: dict,
    offline_banks: dict[str, dict[str, int]],
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    source_names, source_probs, source_available, source_confidence, rows = offline_llm_source_probs(
        outputs,
        offline_banks,
        num_classes,
    )
    source_beta = torch.ones(len(source_names), dtype=torch.float32)
    probs, coverage, confidence = aggregate_offline_llm_sources(
        source_probs,
        source_available,
        source_confidence,
        source_beta,
    )
    for idx, row in enumerate(rows):
        row["vote_count"] = int(source_available[idx].sum().item())
        row["vote_probs"] = [float(value) for value in probs[idx].tolist()]
        row["vote_confidence"] = float(confidence[idx].item())
        row["llm_pred"] = int(probs[idx].argmax().item()) if row["vote_count"] > 0 else None
    return probs, coverage, confidence, rows


def smooth_offline_llm_probs(probs: torch.Tensor, label_confidence: float) -> torch.Tensor:
    confidence = float(label_confidence)
    if confidence >= 1.0:
        return probs
    if confidence <= 0.0 or confidence <= 1.0 / max(int(probs.shape[-1]), 1):
        raise ValueError(
            f"offline LLM label confidence must be in (1 / num_classes, 1], got {label_confidence}"
        )
    num_classes = int(probs.shape[-1])
    if num_classes <= 1:
        return probs
    off_value = (1.0 - confidence) / float(num_classes - 1)
    smoothed = probs * (confidence - off_value) + off_value
    available = probs.sum(dim=-1, keepdim=True) > 0
    return torch.where(available, smoothed, probs)


def smooth_offline_llm_bundle(
    probs: torch.Tensor,
    confidence: torch.Tensor,
    label_confidence: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    smoothed = smooth_offline_llm_probs(probs, label_confidence)
    available = smoothed.sum(dim=-1) > 0
    smoothed_confidence = torch.max(smoothed, dim=-1).values
    smoothed_confidence = torch.where(available, smoothed_confidence, torch.zeros_like(smoothed_confidence))
    return smoothed, smoothed_confidence


def load_unified_evidence_context_bank(path: str | Path, dataset: str) -> dict:
    bank_path = Path(path)
    if not bank_path.exists():
        raise FileNotFoundError(
            f"Missing evidence-context feature bank: {bank_path}. "
            "Run build_timecap_evidence_context_features.py first."
        )
    raw = np.load(bank_path, allow_pickle=False)
    datasets = [str(item) for item in raw["datasets"]]
    if dataset not in datasets:
        raise ValueError(f"Dataset {dataset!r} not found in evidence-context bank {bank_path}")
    dataset_idx = datasets.index(dataset)
    row_start = int(raw["row_start"][dataset_idx])
    row_count = int(raw["row_count"][dataset_idx])
    dim = int(raw["feature_dim"][dataset_idx])
    name_start = int(raw["feature_name_start"][dataset_idx])
    name_count = int(raw["feature_name_count"][dataset_idx])
    flat = np.asarray(raw["features"], dtype=np.float32)
    feature_start = int(
        sum(
            int(raw["row_count"][idx]) * int(raw["feature_dim"][idx])
            for idx in range(dataset_idx)
        )
    )
    feature_end = feature_start + row_count * dim
    features = flat[feature_start:feature_end].reshape(row_count, dim)
    sample_ids = [str(item) for item in raw["sample_ids"][row_start : row_start + row_count]]
    positions = np.asarray(raw["positions"][row_start : row_start + row_count], dtype=np.int64)
    splits = [str(item) for item in raw["splits"][row_start : row_start + row_count]]
    feature_names = [str(item) for item in raw["feature_names"][name_start : name_start + name_count]]
    return {
        "path": str(bank_path),
        "dataset": dataset,
        "features_by_id": {sample_id: features[idx] for idx, sample_id in enumerate(sample_ids)},
        "features": features,
        "sample_ids": sample_ids,
        "positions": positions,
        "splits": splits,
        "feature_names": feature_names,
        "feature_dim": dim,
        "row_count": row_count,
    }


def evidence_context_matrix(outputs: dict, bank: dict) -> np.ndarray:
    features_by_id = bank["features_by_id"]
    dim = int(bank["feature_dim"])
    rows = []
    missing = []
    for sample_id in outputs.get("sample_ids", []):
        feature = features_by_id.get(str(sample_id))
        if feature is None:
            missing.append(str(sample_id))
            feature = np.zeros((dim,), dtype=np.float32)
        rows.append(feature)
    matrix = np.asarray(rows, dtype=np.float32)
    if missing:
        # Keep the adapter deterministic and non-failing for small historical mismatches,
        # while recording the coverage in the summary.
        pass
    return matrix


def evidence_context_predict_proba(
    model: LogisticRegression,
    x: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    raw = model.predict_proba(x)
    prob = np.zeros((len(x), num_classes), dtype=np.float64)
    for col_idx, class_id in enumerate(model.classes_):
        prob[:, int(class_id)] = raw[:, col_idx]
    return prob


def fit_static_evidence_context_adapter(
    train_outputs: dict,
    tune_outputs: dict,
    test_outputs: dict,
    bank: dict,
    c_values: list[float],
    gate_values: list[float],
    selection_metric: str,
) -> tuple[dict, dict, dict, dict, dict]:
    train_x = evidence_context_matrix(train_outputs, bank)
    tune_x = evidence_context_matrix(tune_outputs, bank)
    test_x = evidence_context_matrix(test_outputs, bank)
    scaler = StandardScaler().fit(train_x)
    train_x = scaler.transform(train_x)
    tune_x = scaler.transform(tune_x)
    test_x = scaler.transform(test_x)
    y_train = train_outputs["labels"].numpy().astype(int)
    y_tune = tune_outputs["labels"].numpy().astype(int)
    y_test = test_outputs["labels"].numpy().astype(int)
    num_classes = int(test_outputs["logits"].shape[-1])

    best_expert = None
    for c_value in c_values:
        clf = LogisticRegression(
            C=float(c_value),
            class_weight="balanced",
            max_iter=2000,
            random_state=2026,
            multi_class="auto",
        )
        clf.fit(train_x, y_train)
        tune_prob = evidence_context_predict_proba(clf, tune_x, num_classes)
        test_prob = evidence_context_predict_proba(clf, test_x, num_classes)
        tune_metrics = classification_metrics(y_tune, np.argmax(tune_prob, axis=1), tune_prob)
        key = (float(tune_metrics[selection_metric]), float(tune_metrics["f1_macro"]), float(tune_metrics["accuracy"]))
        if best_expert is None or key > best_expert["key"]:
            best_expert = {
                "key": key,
                "c": float(c_value),
                "model": clf,
                "tune_prob": tune_prob,
                "test_prob": test_prob,
                "tune_metrics": tune_metrics,
                "test_metrics": classification_metrics(y_test, np.argmax(test_prob, axis=1), test_prob),
            }
    if best_expert is None:
        raise RuntimeError("No evidence-context adapter candidate was fitted.")

    base_tune_prob = torch.softmax(tune_outputs["logits"], dim=-1).numpy()
    base_test_prob = torch.softmax(test_outputs["logits"], dim=-1).numpy()
    best_gate = None
    for weight in gate_values:
        weight = float(weight)
        tune_prob = (1.0 - weight) * base_tune_prob + weight * best_expert["tune_prob"]
        tune_prob = tune_prob / np.clip(tune_prob.sum(axis=1, keepdims=True), 1e-8, None)
        metrics = classification_metrics(y_tune, np.argmax(tune_prob, axis=1), tune_prob)
        key = (float(metrics[selection_metric]), float(metrics["f1_macro"]), float(metrics["accuracy"]))
        if best_gate is None or key > best_gate["key"]:
            best_gate = {"key": key, "weight": weight, "tune_metrics": metrics}
    if best_gate is None:
        raise RuntimeError("No evidence-context gate candidate was selected.")

    weight = float(best_gate["weight"])
    test_prob = (1.0 - weight) * base_test_prob + weight * best_expert["test_prob"]
    test_prob = test_prob / np.clip(test_prob.sum(axis=1, keepdims=True), 1e-8, None)

    def adjusted(outputs: dict, prob: np.ndarray) -> dict:
        copy = dict(outputs)
        copy["logits"] = torch.log(torch.from_numpy(prob).float().clamp_min(1e-8))
        return copy

    adapter = {
        "enabled": True,
        "type": "posthoc_logreg_evidence_context_expert",
        "feature_path": str(bank["path"]),
        "feature_dim": int(bank["feature_dim"]),
        "feature_names": list(bank["feature_names"]),
        "c": float(best_expert["c"]),
        "gate_weight": weight,
        "selection_metric": selection_metric,
        "train_n": int(len(train_x)),
        "tune_metrics": best_gate["tune_metrics"],
        "expert_tune_metrics": best_expert["tune_metrics"],
        "expert_test_metrics": best_expert["test_metrics"],
    }
    context = {
        "enabled": True,
        "type": "posthoc_logreg_evidence_context_expert",
        "bank": bank,
        "scaler": scaler,
        "model": best_expert["model"],
        "num_classes": int(num_classes),
        "gate_weight": weight,
        "c": float(best_expert["c"]),
    }
    test_metrics = classification_metrics(y_test, np.argmax(test_prob, axis=1), test_prob)
    return (
        adjusted(tune_outputs, (1.0 - weight) * base_tune_prob + weight * best_expert["tune_prob"]),
        adjusted(test_outputs, test_prob),
        adapter,
        test_metrics,
        context,
    )


def fit_evidence_context_adapter(
    train_outputs: dict,
    tune_outputs: dict,
    test_outputs: dict,
    bank: dict,
    c_values: list[float],
    gate_values: list[float],
    selection_metric: str,
) -> tuple[dict, dict, dict, dict]:
    adjusted_tune, adjusted_test, adapter, test_metrics, _context = fit_static_evidence_context_adapter(
        train_outputs,
        tune_outputs,
        test_outputs,
        bank,
        c_values,
        gate_values,
        selection_metric,
    )
    return adjusted_tune, adjusted_test, adapter, test_metrics


def apply_static_evidence_context_logits(
    logits: torch.Tensor,
    sample_ids: list[str],
    static_base_context: dict | None,
) -> torch.Tensor:
    if not static_base_context or not bool(static_base_context.get("enabled", False)):
        return logits
    if len(sample_ids) != int(logits.shape[0]):
        raise ValueError(
            f"Static evidence-context adapter got {len(sample_ids)} sample ids for logits shape {tuple(logits.shape)}"
        )
    bank = static_base_context["bank"]
    features_by_id = bank["features_by_id"]
    dim = int(bank["feature_dim"])
    rows = [
        features_by_id.get(str(sample_id), np.zeros((dim,), dtype=np.float32))
        for sample_id in sample_ids
    ]
    x = np.asarray(rows, dtype=np.float32)
    x = static_base_context["scaler"].transform(x)
    expert_prob = evidence_context_predict_proba(
        static_base_context["model"],
        x,
        int(static_base_context["num_classes"]),
    )
    expert = torch.from_numpy(expert_prob).to(device=logits.device, dtype=logits.dtype)
    weight = float(static_base_context["gate_weight"])
    base_prob = torch.softmax(logits, dim=-1)
    mixed = (1.0 - weight) * base_prob + weight * expert
    mixed = mixed / mixed.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.log(mixed.clamp_min(1e-8))


def apply_static_evidence_context_outputs(outputs: dict, static_base_context: dict | None) -> dict:
    if not static_base_context or not bool(static_base_context.get("enabled", False)):
        return outputs
    adjusted = dict(outputs)
    adjusted["logits"] = apply_static_evidence_context_logits(
        outputs["logits"],
        [str(sample_id) for sample_id in outputs.get("sample_ids", [])],
        static_base_context,
    ).detach().cpu()
    return adjusted


def batch_sample_ids(loader: DataLoader, batch_idx: int, batch_size: int) -> list[str]:
    start = int(batch_idx) * int(loader.batch_size)
    batch_records = loader.dataset.records[start : start + int(batch_size)]
    if len(batch_records) != int(batch_size):
        raise ValueError(
            f"Could not align batch {batch_idx} to dataset records: expected {batch_size}, got {len(batch_records)}"
        )
    return [str(record.get("sample_id", "")) for record in batch_records]


def load_event_context_bank(path: str | Path) -> dict:
    event_path = Path(path)
    if not event_path.exists():
        raise FileNotFoundError(f"Missing event-context adapter tokens: {event_path}")
    data = np.load(event_path, allow_pickle=True)
    required = {"sample_ids", "feature_names", "features"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"Event-context adapter file is missing arrays: {sorted(missing)}")
    sample_ids = [str(value) for value in data["sample_ids"].tolist()]
    feature_names = [str(value) for value in data["feature_names"].tolist()]
    features = np.asarray(data["features"], dtype=np.float32)
    if features.shape[0] != len(sample_ids) or features.shape[1] != len(feature_names):
        raise ValueError(
            f"Event-context shape mismatch: features={features.shape}, "
            f"sample_ids={len(sample_ids)}, feature_names={len(feature_names)}"
        )
    return {
        "path": str(event_path),
        "sample_ids": sample_ids,
        "feature_names": feature_names,
        "features_by_id": {sample_id: features[idx] for idx, sample_id in enumerate(sample_ids)},
    }


def event_context_bank_for_dataset(path: str | Path | None) -> tuple[dict[str, np.ndarray], int, dict]:
    if not path:
        return {}, 0, {"path": None, "loaded": 0, "feature_dim": 0}
    bank = load_event_context_bank(path)
    return bank["features_by_id"], int(len(bank["feature_names"])), {
        "path": bank["path"],
        "loaded": int(len(bank["sample_ids"])),
        "feature_dim": int(len(bank["feature_names"])),
        "feature_names": list(bank["feature_names"]),
    }


def event_feature_value(row: np.ndarray, name_to_idx: dict[str, int], name: str) -> float:
    idx = name_to_idx.get(name)
    return float(row[idx]) if idx is not None else 0.0


def event_context_probs(
    outputs: dict,
    event_bank: dict,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    if num_classes != 3:
        raise ValueError("Finance event-context adapter expects three labels: decrease, neutral, increase.")
    feature_names = list(event_bank["feature_names"])
    name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    rows_by_id = event_bank["features_by_id"]
    probs = torch.zeros((len(outputs["sample_ids"]), num_classes), dtype=torch.float32)
    confidence = torch.zeros(len(outputs["sample_ids"]), dtype=torch.float32)
    available = torch.zeros(len(outputs["sample_ids"]), dtype=torch.bool)
    trace_rows = []
    for idx, sample_id in enumerate(outputs["sample_ids"]):
        row = rows_by_id.get(str(sample_id))
        event_pred = None
        score_values = None
        if row is not None:
            target_forward_up = event_feature_value(row, name_to_idx, "target_forward_support_up_count")
            target_forward_down = event_feature_value(row, name_to_idx, "target_forward_support_down_count")
            forward_up = event_feature_value(row, name_to_idx, "forward_support_up_count")
            forward_down = event_feature_value(row, name_to_idx, "forward_support_down_count")
            target_state_up = event_feature_value(row, name_to_idx, "target_state_support_up_count")
            target_state_down = event_feature_value(row, name_to_idx, "target_state_support_down_count")
            state_up = event_feature_value(row, name_to_idx, "state_support_up_count")
            state_down = event_feature_value(row, name_to_idx, "state_support_down_count")
            forward_stable = event_feature_value(row, name_to_idx, "forward_support_stable_count")
            state_stable = event_feature_value(row, name_to_idx, "state_support_stable_count")
            target_margin = event_feature_value(row, name_to_idx, "target_direction_margin")
            global_margin = event_feature_value(row, name_to_idx, "direction_margin")
            forward_count = event_feature_value(row, name_to_idx, "forward_event_count")
            event_count = event_feature_value(row, name_to_idx, "controlled_event_count")
            mean_confidence = event_feature_value(row, name_to_idx, "mean_confidence")
            target_mean_confidence = event_feature_value(row, name_to_idx, "target_mean_confidence")

            down_score = (
                2.0 * target_forward_down
                + 1.0 * forward_down
                + 0.5 * target_state_down
                + 0.25 * state_down
                + max(-target_margin, 0.0)
                + 0.5 * max(-global_margin, 0.0)
            )
            up_score = (
                2.0 * target_forward_up
                + 1.0 * forward_up
                + 0.5 * target_state_up
                + 0.25 * state_up
                + max(target_margin, 0.0)
                + 0.5 * max(global_margin, 0.0)
            )
            neutral_score = (
                0.75
                + 0.75 * forward_stable
                + 0.5 * state_stable
                + 0.25 * max(event_count - forward_count, 0.0)
            )
            score = torch.tensor([down_score, neutral_score, up_score], dtype=torch.float32)
            event_probs = torch.softmax(score, dim=-1)
            evidence_conf = max(mean_confidence, target_mean_confidence) / 3.0
            event_confidence = (0.5 * float(event_probs.max().item()) + 0.5 * evidence_conf)
            probs[idx] = event_probs
            confidence[idx] = float(np.clip(event_confidence, 0.0, 1.0))
            available[idx] = True
            event_pred = int(event_probs.argmax().item())
            score_values = [float(value) for value in score.tolist()]
        trace_rows.append(
            {
                "sample_id": str(sample_id),
                "ticker": outputs["tickers"][idx],
                "y_true": int(outputs["labels"][idx].item()),
                "event_pred": event_pred,
                "event_scores": score_values,
                "event_probs": [float(value) for value in probs[idx].tolist()] if row is not None else None,
                "event_confidence": float(confidence[idx].item()) if row is not None else 0.0,
            }
        )
    confidence = torch.where(available, confidence, torch.zeros_like(confidence))
    return probs, available.float(), confidence, trace_rows


def rename_event_context_row(row: dict) -> dict:
    renamed = dict(row)
    replacements = {
        "llm_beta": "event_context_beta",
        "llm_class_beta": "event_context_class_beta",
        "llm_confidence_threshold": "event_context_confidence_threshold",
        "llm_parse_rate": "event_context_coverage",
        "llm_mean_confidence": "event_context_mean_confidence",
        "llm_tda_agreement_rate": "event_context_tda_agreement_rate",
        "llm_cache_agreement_rate": "event_context_cache_agreement_rate",
        "offline_llm_fusion_mode": "event_context_fusion_mode",
        "offline_llm_fallback_source": "event_context_fallback_source",
    }
    for old_key, new_key in replacements.items():
        if old_key in renamed:
            renamed[new_key] = renamed.pop(old_key)
    renamed.pop("llm_source_beta", None)
    renamed.pop("llm_source_names", None)
    return renamed


def rename_event_context_rows(rows: list[dict]) -> list[dict]:
    return [rename_event_context_row(row) for row in rows]


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    return -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)


def normalized_trend_signature(x_price: torch.Tensor) -> torch.Tensor:
    close = x_price[:, :, 0] if x_price.shape[-1] == 1 else x_price[:, :, 0]
    returns = close[:, 1:] - close[:, :-1]
    returns = returns - returns.mean(dim=1, keepdim=True)
    returns = returns / returns.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return returns


def augment_price_batch(
    x_price: torch.Tensor,
    num_views: int,
    noise_std: float,
    scale_std: float,
    mask_ratio: float,
) -> torch.Tensor:
    if num_views <= 1:
        return x_price.unsqueeze(0)
    views = [x_price]
    for _ in range(num_views - 1):
        aug = x_price
        if scale_std > 0:
            scale = 1.0 + torch.randn(aug.shape[0], 1, aug.shape[2], device=aug.device) * float(scale_std)
            aug = aug * scale
        if noise_std > 0:
            aug = aug + torch.randn_like(aug) * float(noise_std)
        if mask_ratio > 0:
            keep = (torch.rand(aug.shape[0], aug.shape[1], 1, device=aug.device) >= float(mask_ratio)).float()
            aug = aug * keep + x_price.mean(dim=1, keepdim=True) * (1.0 - keep)
        views.append(aug)
    return torch.stack(views, dim=0)


def load_train_summary(run_dir: Path) -> dict:
    path = run_dir / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing training summary: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def model_args_from_summary(summary: dict) -> SimpleNamespace:
    model_cfg = dict(summary.get("model", {}))
    timeseries_tokenizer = model_cfg.get(
        "timeseries_tokenizer",
        summary.get("timeseries_tokenizer", model_cfg.get("patch_encoder", summary.get("patch_encoder", "daily"))),
    )
    return SimpleNamespace(
        evidence_mode=summary.get("evidence_mode", "none"),
        timeseries_tokenizer=timeseries_tokenizer,
        multi_timeseries_tokenizers=model_cfg.get(
            "multi_timeseries_tokenizers",
            summary.get("multi_timeseries_tokenizers", ""),
        ),
        patch_encoder=timeseries_tokenizer,
        patch_len=int(model_cfg.get("patch_len", 16)),
        patch_stride=int(model_cfg.get("patch_stride", 8)),
        phase_period=int(model_cfg.get("phase_period", 5)),
        frequency_mode=model_cfg.get("frequency_mode", "none"),
        fusion_mode=model_cfg.get("fusion_mode", summary.get("fusion_mode", "append")),
        gate_context=model_cfg.get("gate_context", "self"),
        gate_floor=float(model_cfg.get("gate_floor", 0.0)),
        gate_init_bias=float(model_cfg.get("gate_init_bias", 0.0)),
        event_mode=model_cfg.get("event_mode", summary.get("event_mode", "none")),
        event_text_embedding_dim=int(model_cfg.get("event_text_embedding_dim", 0)),
        summary_text_mode=model_cfg.get("summary_text_mode", summary.get("summary_text_mode", "none")),
        summary_text_embedding_dim=int(model_cfg.get("summary_text_embedding_dim", 0)),
        event_context_mode=model_cfg.get("event_context_mode", summary.get("event_context_mode", "none")),
        event_context_dim=int(model_cfg.get("event_context_dim", 0)),
        seq_len=int(model_cfg.get("seq_len", 20)),
        d_model=int(model_cfg.get("d_model", 64)),
        n_heads=int(model_cfg.get("n_heads", 4)),
        layers=int(model_cfg.get("layers", 1)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        num_classes=int(model_cfg.get("num_classes", len(summary.get("class_names", TIMECAP_FINANCE_LABEL_NAMES)))),
    )


def choose_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment is configured for CUDA, but CUDA is not available.")
    return torch.device("cuda")


def load_model(run_dir: Path, checkpoint: str | None, summary: dict, top_k: int, num_price_features: int, device: torch.device):
    args = model_args_from_summary(summary)
    model = MyStructuredModel(
        args,
        top_k=top_k,
        num_price_features=num_price_features,
        num_classes=int(args.num_classes),
    ).float().to(device)
    checkpoint_path = Path(checkpoint) if checkpoint else run_dir / "best_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(checkpoint_path, map_location="cpu")
    if args.timeseries_tokenizer != "patch":
        model_state = model.state_dict()
        for key in ("patch_projection.weight", "patch_projection.bias"):
            if key not in state and key in model_state:
                state[key] = model_state[key]
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, args, checkpoint_path


def make_loader(dataset, args: argparse.Namespace) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )


def encode_batch_with_modalities(
    model: MyStructuredModel,
    x_price: torch.Tensor,
    evidence: dict[str, torch.Tensor],
    events: dict[str, torch.Tensor],
    gate_bias: torch.Tensor | None = None,
    logit_bias: torch.Tensor | None = None,
    prompt_vectors: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict | None, torch.Tensor, list[str]]:
    parts = model.encode_modality_parts(x_price, evidence, events=events)
    if prompt_vectors is not None:
        if prompt_vectors.shape[0] != len(parts):
            raise ValueError(f"prompt_vectors expected {len(parts)} rows, got {prompt_vectors.shape[0]}")
        parts = [(label, tensor + prompt_vectors[idx].view(1, -1)) for idx, (label, tensor) in enumerate(parts)]

    if getattr(model, "fusion_mode", None) == "token_transformer":
        if gate_bias is not None:
            raise ValueError("gate_bias TPT requires a gated model, not token_transformer fusion.")
        embedding, gate_info = model.apply_modality_token_transformer(parts)
    else:
        gated_parts, gate_info = model.apply_modality_gate(parts)
        if gate_bias is not None:
            if gate_info is None or gate_info.get("weights") is None:
                raise ValueError("gate_bias TPT requires a gated model.")
            raw = torch.stack([tensor for _, tensor in parts], dim=1)
            weights = gate_info["weights"] * torch.exp(gate_bias.view(1, -1))
            gated_parts = list((raw * weights.unsqueeze(-1)).unbind(dim=1))
            gate_info = {"labels": gate_info["labels"], "weights": weights}
        embedding = torch.cat(gated_parts, dim=-1)
    logits = model.classify_embedding(embedding)
    if logit_bias is not None:
        logits = logits + logit_bias.view(1, -1)
    raw_segments = torch.stack([tensor for _, tensor in parts], dim=1)
    return logits, embedding, gate_info, raw_segments, [label for label, _ in parts]


def collect_outputs(model: MyStructuredModel, loader: DataLoader, device: torch.device, max_batches: int | None = None) -> dict:
    logits, embeddings, labels, gate_weights, raw_segments, trend_signatures = [], [], [], [], [], []
    sample_ids, tickers = [], []
    modality_labels = None
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x_price, evidence, events, batch_labels = collate_to_device(batch, device)
            batch_logits, batch_emb, gate_info, batch_raw_segments, batch_modality_labels = encode_batch_with_modalities(
                model,
                x_price,
                evidence,
                events,
            )
            logits.append(batch_logits.detach().cpu())
            embeddings.append(batch_emb.detach().cpu())
            labels.append(batch_labels.detach().cpu())
            raw_segments.append(batch_raw_segments.detach().cpu())
            trend_signatures.append(normalized_trend_signature(x_price).detach().cpu())
            start = batch_idx * loader.batch_size
            batch_records = loader.dataset.records[start : start + batch_logits.shape[0]]
            sample_ids.extend(str(record.get("sample_id", "")) for record in batch_records)
            tickers.extend(str(record.get("ticker", record.get("timecap_dataset", ""))) for record in batch_records)
            if modality_labels is None:
                modality_labels = batch_modality_labels
            if gate_info and gate_info.get("weights") is not None:
                gate_weights.append(gate_info["weights"].detach().cpu())
    if not logits:
        raise RuntimeError("No batches collected.")
    output = {
        "logits": torch.cat(logits, dim=0),
        "embeddings": torch.cat(embeddings, dim=0),
        "labels": torch.cat(labels, dim=0),
        "raw_segments": torch.cat(raw_segments, dim=0),
        "trend_signature": torch.cat(trend_signatures, dim=0),
        "modality_labels": modality_labels,
        "sample_ids": sample_ids,
        "tickers": tickers,
    }
    if gate_weights:
        output["gate_weights"] = torch.cat(gate_weights, dim=0)
    return output


def label_counts(labels: torch.Tensor, num_classes: int) -> list[int]:
    return np.bincount(labels.numpy(), minlength=num_classes).astype(int).tolist()


def segmented_similarity(query_outputs: dict, cache_outputs: dict, mode: str, trend_similarity_weight: float = 0.5) -> torch.Tensor:
    if mode == "fused":
        query = F.normalize(query_outputs["embeddings"].float(), dim=-1)
        cache = F.normalize(cache_outputs["embeddings"].float(), dim=-1)
        return query @ cache.T
    if mode == "trend_fused":
        query = F.normalize(query_outputs["embeddings"].float(), dim=-1)
        cache = F.normalize(cache_outputs["embeddings"].float(), dim=-1)
        emb_sim = query @ cache.T
        query_trend = F.normalize(query_outputs["trend_signature"].float(), dim=-1)
        cache_trend = F.normalize(cache_outputs["trend_signature"].float(), dim=-1)
        trend_sim = query_trend @ cache_trend.T
        weight = float(trend_similarity_weight)
        return (1.0 - weight) * emb_sim + weight * trend_sim
    if "gate_weights" not in query_outputs or "gate_weights" not in cache_outputs:
        raise ValueError(f"{mode} similarity requires gated model outputs with gate_weights.")
    query_labels = query_outputs.get("modality_labels")
    cache_labels = cache_outputs.get("modality_labels")
    if query_labels != cache_labels:
        raise ValueError(f"Modality label mismatch: query={query_labels}, cache={cache_labels}")
    query_segments = query_outputs.get("raw_segments")
    cache_segments = cache_outputs.get("raw_segments")
    if query_segments is None or cache_segments is None:
        num_modalities = int(query_outputs["gate_weights"].shape[1])
        emb_dim = int(query_outputs["embeddings"].shape[1])
        if emb_dim % num_modalities != 0:
            raise ValueError(f"Cannot split embedding dim {emb_dim} into {num_modalities} modalities.")
        segment_dim = emb_dim // num_modalities
        query_segments = query_outputs["embeddings"].float().reshape(-1, num_modalities, segment_dim)
        cache_segments = cache_outputs["embeddings"].float().reshape(-1, num_modalities, segment_dim)
    else:
        query_segments = query_segments.float()
        cache_segments = cache_segments.float()
    query_segments = F.normalize(query_segments, dim=-1)
    cache_segments = F.normalize(cache_segments, dim=-1)
    per_modality_sim = torch.einsum("qmd,cmd->qcm", query_segments, cache_segments)

    query_gate = query_outputs["gate_weights"].float()
    query_gate = query_gate / query_gate.sum(dim=1, keepdim=True).clamp_min(1e-6)
    if mode == "query_gate":
        weights = query_gate[:, None, :]
    elif mode == "query_cache_gate":
        cache_gate = cache_outputs["gate_weights"].float()
        cache_gate = cache_gate / cache_gate.sum(dim=1, keepdim=True).clamp_min(1e-6)
        weights = query_gate[:, None, :] * cache_gate[None, :, :]
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    else:
        raise ValueError(f"Unknown cache similarity mode: {mode}")
    return torch.sum(per_modality_sim * weights, dim=-1)


def cache_logits(
    query_outputs: dict,
    cache_outputs: dict,
    num_classes: int,
    k: int,
    temperature: float,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float = 0.5,
    exclude_self_start: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache_labels = cache_outputs["labels"].long()
    sim = segmented_similarity(query_outputs, cache_outputs, similarity_mode, trend_similarity_weight=trend_similarity_weight)
    if exclude_self_start is not None:
        rows = torch.arange(sim.shape[0])
        cols = exclude_self_start + rows
        valid = cols < sim.shape[1]
        sim[rows[valid], cols[valid]] = -float("inf")
    available = cache_labels.shape[0] - (1 if exclude_self_start is not None else 0)
    actual_k = min(max(1, int(k)), max(1, available))
    values, indices = torch.topk(sim, k=actual_k, dim=1)
    weights = torch.softmax(values / max(float(temperature), 1e-6), dim=1)
    one_hot = F.one_hot(cache_labels[indices].long(), num_classes=num_classes).float()
    probs = torch.sum(weights.unsqueeze(-1) * one_hot, dim=1)
    confidence = probs.max(dim=-1).values
    prior = torch.bincount(cache_labels.long(), minlength=num_classes).float()
    prior = prior / prior.sum().clamp_min(1.0)
    if mode == "probs":
        return probs, confidence
    if mode == "prior_probs":
        return probs - prior.unsqueeze(0), confidence
    if mode == "prior_log_probs":
        return torch.log(probs.clamp_min(1e-8)) - torch.log(prior.clamp_min(1e-8)).unsqueeze(0), confidence
    return torch.log(probs.clamp_min(1e-8)), confidence


def apply_cache_update(
    model_logits: torch.Tensor,
    cache_logit: torch.Tensor,
    cache_confidence: torch.Tensor,
    alpha: float,
    confidence_threshold: float,
    update_mode: str = "fixed",
    base_confidence_threshold: float = 1.0,
    adaptive_power: float = 1.0,
) -> torch.Tensor:
    if float(alpha) == 0.0:
        return model_logits
    cache_gate = (cache_confidence >= float(confidence_threshold)).float()
    if update_mode == "adaptive":
        model_confidence = torch.softmax(model_logits, dim=-1).max(dim=-1).values
        denom = max(float(base_confidence_threshold) - float(confidence_threshold), 1e-6)
        uncertainty_gate = ((float(base_confidence_threshold) - model_confidence) / denom).clamp(0.0, 1.0)
        cache_strength = ((cache_confidence - float(confidence_threshold)) / denom).clamp(0.0, 1.0)
        sample_gate = cache_gate * uncertainty_gate * cache_strength
        if float(adaptive_power) != 1.0:
            sample_gate = sample_gate.clamp_min(0.0).pow(float(adaptive_power))
    else:
        sample_gate = cache_gate
    return model_logits + float(alpha) * cache_logit * sample_gate.unsqueeze(-1)


def cache_coverage_value(
    cache_confidence: torch.Tensor,
    confidence_threshold: float,
    model_logits: torch.Tensor | None = None,
    update_mode: str = "fixed",
    base_confidence_threshold: float = 1.0,
    adaptive_power: float = 1.0,
) -> float:
    cache_gate = (cache_confidence >= float(confidence_threshold)).float()
    if update_mode != "adaptive" or model_logits is None:
        return float(cache_gate.mean().item())
    model_confidence = torch.softmax(model_logits, dim=-1).max(dim=-1).values
    denom = max(float(base_confidence_threshold) - float(confidence_threshold), 1e-6)
    uncertainty_gate = ((float(base_confidence_threshold) - model_confidence) / denom).clamp(0.0, 1.0)
    cache_strength = ((cache_confidence - float(confidence_threshold)) / denom).clamp(0.0, 1.0)
    sample_gate = cache_gate * uncertainty_gate * cache_strength
    if float(adaptive_power) != 1.0:
        sample_gate = sample_gate.clamp_min(0.0).pow(float(adaptive_power))
    return float(sample_gate.mean().item())


def metric_sort_key(row: dict, selection_metric: str) -> tuple:
    return (row[selection_metric], row["f1_macro"], row["accuracy"])


def row_float(row: dict, key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    if value is None:
        return float(default)
    return float(value)


def vector_has_signal(value) -> bool:
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return abs(float(value)) > 1e-12
    if isinstance(value, (list, tuple)):
        return any(vector_has_signal(item) for item in value)
    return True


def annotate_true_tta_selection(
    selected: dict,
    best_base: dict | None,
    selection_metric: str,
    min_delta: float,
    guard_label: str,
) -> dict:
    out = dict(selected)
    gain = (
        float(selected[selection_metric] - best_base[selection_metric])
        if best_base is not None
        else float("nan")
    )
    out["selection_guard"] = guard_label
    out["selection_best_nonbase_gain"] = gain
    out["selection_min_delta"] = float(min_delta)
    out["selection_min_delta_satisfied"] = (
        bool(gain >= float(min_delta)) if math.isfinite(gain) else None
    )
    out["selection_policy"] = "true_tta_no_base_fallback"
    return out


def select_true_tta_row(
    rows: list[dict],
    selection_metric: str,
    is_base_row,
    has_tta_effect=None,
    min_delta: float = 0.0,
    no_candidate_message: str = "No non-base TTA candidates were evaluated.",
    guard_label: str = "selected_best_nonbase_true_tta",
) -> dict:
    base_rows = [row for row in rows if is_base_row(row)]
    nonbase_rows = [row for row in rows if not is_base_row(row)]
    if has_tta_effect is not None:
        nonbase_rows = [row for row in nonbase_rows if has_tta_effect(row)]
    if not nonbase_rows:
        raise RuntimeError(no_candidate_message)
    best_base = max(base_rows, key=lambda row: metric_sort_key(row, selection_metric)) if base_rows else None
    best_nonbase = max(nonbase_rows, key=lambda row: metric_sort_key(row, selection_metric))
    return annotate_true_tta_selection(
        best_nonbase,
        best_base,
        selection_metric,
        min_delta,
        guard_label,
    )


def select_tda_row(rows: list[dict], selection_metric: str, min_delta: float = 0.0) -> dict:
    return select_true_tta_row(
        rows,
        selection_metric,
        lambda row: row_float(row, "alpha") == 0.0,
        has_tta_effect=lambda row: row_float(row, "cache_coverage") > 0.0,
        min_delta=min_delta,
        no_candidate_message=(
            "TDA grid contains no effective non-base rows. Provide a non-zero --alpha_values "
            "entry and thresholds that leave cache_coverage > 0 to report a real TDA result."
        ),
    )


def select_fusion_tta_row(
    rows: list[dict],
    selection_metric: str,
    min_delta: float,
    beta_key: str = "llm_beta",
) -> dict:
    return select_true_tta_row(
        rows,
        selection_metric,
        lambda row: (
            row_float(row, "alpha") == 0.0
            and row_float(row, beta_key) == 0.0
            and not vector_has_signal(row.get("llm_class_beta"))
            and not vector_has_signal(row.get("event_context_class_beta"))
        ),
        has_tta_effect=lambda row: (
            (row_float(row, "alpha") != 0.0 and row_float(row, "cache_coverage") > 0.0)
            or (row_float(row, beta_key) != 0.0 and row_float(row, "llm_parse_rate") > 0.0)
            or (vector_has_signal(row.get("llm_class_beta")) and row_float(row, "llm_parse_rate") > 0.0)
            or (vector_has_signal(row.get("event_context_class_beta")) and row_float(row, "event_context_coverage") > 0.0)
        ),
        min_delta=min_delta,
        no_candidate_message=(
            "Fusion grid contains no effective non-base rows. Provide non-zero cache/LLM/event "
            "weights and thresholds with non-zero coverage to report a real TTA result."
        ),
    )


def calibrated_logits(logits: torch.Tensor, class_prior: torch.Tensor, prior_tau: float) -> torch.Tensor:
    if float(prior_tau) == 0.0:
        return logits
    prior = class_prior.to(logits.device).float().clamp_min(1e-8)
    return logits - float(prior_tau) * torch.log(prior).unsqueeze(0)


def metrics_for_logits(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    prob = torch.softmax(logits, dim=-1)
    pred = torch.argmax(prob, dim=-1)
    return classification_metrics(labels.numpy(), pred.numpy(), prob.numpy())


def metrics_for_probs(probs: torch.Tensor, labels: torch.Tensor) -> dict:
    pred = torch.argmax(probs, dim=-1)
    return classification_metrics(labels.numpy(), pred.numpy(), probs.numpy())


DPE_TIME_SERIES_MODALITIES = {"time_series", "frequency"}
DPE_EVIDENCE_MODALITIES = {"evidence", "event", "summary_text", "event_context"}
DPE_REPORTED_TIME_SERIES_MODALITIES = ("time_series", "frequency")


def concat_collected_outputs(parts: list[dict]) -> dict:
    if not parts:
        raise RuntimeError("No outputs collected.")
    modality_labels = parts[0].get("modality_labels")
    for part in parts[1:]:
        if part.get("modality_labels") != modality_labels:
            raise ValueError(f"Modality label mismatch while concatenating DPE outputs: {modality_labels} vs {part.get('modality_labels')}")
    output = {
        "logits": torch.cat([part["logits"] for part in parts], dim=0),
        "embeddings": torch.cat([part["embeddings"] for part in parts], dim=0),
        "labels": torch.cat([part["labels"] for part in parts], dim=0),
        "raw_segments": torch.cat([part["raw_segments"] for part in parts], dim=0),
        "trend_signature": torch.cat([part["trend_signature"] for part in parts], dim=0),
        "modality_labels": modality_labels,
        "sample_ids": [sample_id for part in parts for sample_id in part["sample_ids"]],
        "tickers": [ticker for part in parts for ticker in part["tickers"]],
    }
    if all("gate_weights" in part for part in parts):
        output["gate_weights"] = torch.cat([part["gate_weights"] for part in parts], dim=0)
    return output


def dpe_group_vector(
    outputs: dict,
    group_labels: set[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    modality_labels = list(outputs.get("modality_labels") or [])
    indices = [idx for idx, label in enumerate(modality_labels) if label in group_labels]
    raw = outputs["raw_segments"].float()
    if not indices:
        return raw.new_zeros(raw.shape[0], raw.shape[-1]), torch.zeros(raw.shape[0], dtype=torch.bool)
    selected = raw[:, indices, :]
    available = selected.norm(dim=-1) > 1e-8
    normalized = F.normalize(selected, dim=-1) * available.unsqueeze(-1).float()
    counts = available.sum(dim=1, keepdim=True).clamp_min(1)
    pooled = normalized.sum(dim=1) / counts.float()
    pooled = F.normalize(pooled, dim=-1)
    return pooled, available.any(dim=1)


def dpe_vectors(outputs: dict) -> dict:
    time_series_vec, time_series_available = dpe_group_vector(outputs, DPE_TIME_SERIES_MODALITIES)
    evidence_vec, evidence_available = dpe_group_vector(outputs, DPE_EVIDENCE_MODALITIES)
    return {
        "time_series": time_series_vec,
        "time_series_available": time_series_available,
        "evidence": evidence_vec,
        "evidence_available": evidence_available,
    }


def initialize_dpe_state(init_outputs: dict, num_classes: int) -> dict:
    vectors = dpe_vectors(init_outputs)
    labels = init_outputs["labels"].long()
    state = {}
    for group in ("time_series", "evidence"):
        vec = vectors[group]
        available = vectors[f"{group}_available"]
        prototypes = vec.new_zeros(num_classes, vec.shape[-1])
        counts = torch.zeros(num_classes, dtype=torch.long)
        for class_id in range(num_classes):
            mask = (labels == class_id) & available
            counts[class_id] = int(mask.sum().item())
            if bool(mask.any()):
                prototypes[class_id] = F.normalize(vec[mask].mean(dim=0), dim=0)
        state[group] = prototypes
        state[f"{group}_available"] = counts > 0
        state[f"{group}_counts"] = counts
    return state


def clone_dpe_state(state: dict) -> dict:
    return {key: value.clone() if torch.is_tensor(value) else value for key, value in state.items()}


def dpe_state_summary(state: dict) -> dict:
    return {
        "time_series_counts": [int(value) for value in state["time_series_counts"].tolist()],
        "evidence_counts": [int(value) for value in state["evidence_counts"].tolist()],
        "time_series_active_classes": int(state["time_series_available"].long().sum().item()),
        "evidence_active_classes": int(state["evidence_available"].long().sum().item()),
    }


def dpe_logits_for_vectors(
    vectors: dict,
    state: dict,
    temperature: float,
    time_series_weight: float,
    evidence_weight: float,
) -> tuple[torch.Tensor, dict]:
    temp = max(float(temperature), 1e-6)
    num_classes = int(state["time_series"].shape[0])
    n = int(vectors["time_series"].shape[0])
    proto_logits = vectors["time_series"].new_zeros(n, num_classes)
    active_weight = vectors["time_series"].new_zeros(n, 1)
    time_series_logits = vectors["time_series"].new_zeros(n, num_classes)
    evidence_logits = vectors["time_series"].new_zeros(n, num_classes)

    if float(time_series_weight) != 0.0 and bool(state["time_series_available"].any()):
        time_series_logits = vectors["time_series"] @ F.normalize(state["time_series"], dim=-1).T / temp
        time_series_logits[:, ~state["time_series_available"]] = 0.0
        time_mask = vectors["time_series_available"].unsqueeze(-1).float()
        proto_logits = proto_logits + float(time_series_weight) * time_series_logits * time_mask
        active_weight = active_weight + abs(float(time_series_weight)) * time_mask

    if float(evidence_weight) != 0.0 and bool(state["evidence_available"].any()):
        evidence_logits = vectors["evidence"] @ F.normalize(state["evidence"], dim=-1).T / temp
        evidence_logits[:, ~state["evidence_available"]] = 0.0
        evidence_mask = vectors["evidence_available"].unsqueeze(-1).float()
        proto_logits = proto_logits + float(evidence_weight) * evidence_logits * evidence_mask
        active_weight = active_weight + abs(float(evidence_weight)) * evidence_mask

    proto_logits = proto_logits / active_weight.clamp_min(1e-6)
    return proto_logits, {
        "time_series_logits": time_series_logits,
        "evidence_logits": evidence_logits,
        "active_weight": active_weight.squeeze(-1),
    }


def masked_dpe_prediction(logits: torch.Tensor, available: torch.Tensor) -> int:
    masked = logits.squeeze(0).clone()
    masked[~available] = -float("inf")
    return int(masked.argmax(dim=-1).item())


def update_dpe_prototype(
    state: dict,
    group: str,
    class_id: int,
    vector: torch.Tensor,
    momentum: float,
) -> None:
    if not bool(torch.isfinite(vector).all()):
        return
    vector = F.normalize(vector.float(), dim=0)
    class_id = int(class_id)
    if not bool(state[f"{group}_available"][class_id]):
        state[group][class_id] = vector
        state[f"{group}_available"][class_id] = True
    else:
        updated = float(momentum) * state[group][class_id] + (1.0 - float(momentum)) * vector
        state[group][class_id] = F.normalize(updated, dim=0)
    state[f"{group}_counts"][class_id] += 1


def dpe_run_online(outputs: dict, init_state: dict, config: dict) -> tuple[torch.Tensor, dict]:
    state = clone_dpe_state(init_state)
    vectors = dpe_vectors(outputs)
    base_logits = outputs["logits"].float()
    labels = outputs["labels"].long()
    num_classes = int(base_logits.shape[-1])
    final_rows = []
    update_counts = torch.zeros(num_classes, dtype=torch.long)
    time_series_update_counts = torch.zeros(num_classes, dtype=torch.long)
    evidence_update_counts = torch.zeros(num_classes, dtype=torch.long)
    agreement_count = 0
    dual_available_count = 0
    reliable_count = 0
    time_series_available_count = int(vectors["time_series_available"].long().sum().item())
    evidence_available_count = int(vectors["evidence_available"].long().sum().item())

    alpha = float(config.get("alpha", 0.0))
    momentum = float(config.get("momentum", 0.95))
    confidence_threshold = float(config.get("confidence_threshold", 0.0))
    temperature = float(config.get("temperature", 0.1))
    time_series_weight = float(config.get("time_series_weight", 1.0))
    evidence_weight = float(config.get("evidence_weight", 1.0))
    if alpha == 0.0:
        return base_logits.clone(), {
            "num_samples": int(labels.numel()),
            "num_updates": 0,
            "update_fraction": 0.0,
            "update_counts": [0 for _ in range(num_classes)],
            "time_series_update_counts": [0 for _ in range(num_classes)],
            "evidence_update_counts": [0 for _ in range(num_classes)],
            "time_series_available_fraction": float(time_series_available_count / max(int(labels.numel()), 1)),
            "evidence_available_fraction": float(evidence_available_count / max(int(labels.numel()), 1)),
            "dual_available_fraction": 0.0,
            "time_evidence_agreement_fraction": 0.0,
            "reliable_fraction": 0.0,
        }

    for idx in range(base_logits.shape[0]):
        row_vectors = {key: value[idx : idx + 1] if torch.is_tensor(value) and value.shape[:1] == base_logits.shape[:1] else value for key, value in vectors.items()}
        proto_logits, proto_parts = dpe_logits_for_vectors(
            row_vectors,
            state,
            temperature=temperature,
            time_series_weight=time_series_weight,
            evidence_weight=evidence_weight,
        )
        final = base_logits[idx : idx + 1] + alpha * proto_logits
        final_rows.append(final)

        probs = torch.softmax(final, dim=-1).squeeze(0)
        confidence, pred = torch.max(probs, dim=0)
        pred_id = int(pred.item())

        time_series_active = bool(vectors["time_series_available"][idx]) and bool(state["time_series_available"].any())
        evidence_active = bool(vectors["evidence_available"][idx]) and bool(state["evidence_available"].any())
        agreement = True
        if time_series_active and evidence_active:
            dual_available_count += 1
            time_series_pred = masked_dpe_prediction(proto_parts["time_series_logits"], state["time_series_available"])
            evidence_pred = masked_dpe_prediction(proto_parts["evidence_logits"], state["evidence_available"])
            agreement = time_series_pred == evidence_pred
            if agreement:
                agreement_count += 1

        reliable = bool(confidence.item() >= confidence_threshold) and agreement
        if reliable:
            reliable_count += 1
            if time_series_active:
                update_dpe_prototype(state, "time_series", pred_id, vectors["time_series"][idx], momentum)
                time_series_update_counts[pred_id] += 1
            if evidence_active:
                update_dpe_prototype(state, "evidence", pred_id, vectors["evidence"][idx], momentum)
                evidence_update_counts[pred_id] += 1
            if time_series_active or evidence_active:
                update_counts[pred_id] += 1

    stats = {
        "num_samples": int(labels.numel()),
        "num_updates": int(update_counts.sum().item()),
        "update_fraction": float(update_counts.sum().item() / max(int(labels.numel()), 1)),
        "update_counts": [int(value) for value in update_counts.tolist()],
        "time_series_update_counts": [int(value) for value in time_series_update_counts.tolist()],
        "evidence_update_counts": [int(value) for value in evidence_update_counts.tolist()],
        "time_series_available_fraction": float(time_series_available_count / max(int(labels.numel()), 1)),
        "evidence_available_fraction": float(evidence_available_count / max(int(labels.numel()), 1)),
        "dual_available_fraction": float(dual_available_count / max(int(labels.numel()), 1)),
        "time_evidence_agreement_fraction": float(agreement_count / max(dual_available_count, 1)),
        "reliable_fraction": float(reliable_count / max(int(labels.numel()), 1)),
    }
    return torch.cat(final_rows, dim=0), stats


def select_dpe_row(rows: list[dict], selection_metric: str, min_delta: float = 0.0) -> dict:
    return select_true_tta_row(
        rows,
        selection_metric,
        lambda row: row_float(row, "alpha") == 0.0,
        has_tta_effect=lambda row: (
            row_float(row, "alpha") != 0.0
            and (
                row_float(row, "time_series_weight", 1.0) != 0.0
                or row_float(row, "evidence_weight", 1.0) != 0.0
            )
            and (
                row_float(row, "time_series_available_fraction") > 0.0
                or row_float(row, "evidence_available_fraction") > 0.0
            )
        ),
        min_delta=min_delta,
        no_candidate_message=(
            "DPE grid contains no effective non-base rows. Provide at least one non-zero "
            "--dpe_alpha_values entry and active prototype groups to report a real DPE result."
        ),
    )


def evaluate_dpe_config(outputs: dict, init_state: dict, config: dict) -> dict:
    final_logits, stats = dpe_run_online(outputs, init_state, config)
    return {
        "alpha": float(config.get("alpha", 0.0)),
        "temperature": float(config.get("temperature", 0.0)),
        "momentum": float(config.get("momentum", 1.0)),
        "confidence_threshold": float(config.get("confidence_threshold", 0.0)),
        "time_series_weight": float(config.get("time_series_weight", 1.0)),
        "evidence_weight": float(config.get("evidence_weight", 1.0)),
        "uses_tda": False,
        **stats,
        **metrics_for_logits(final_logits, outputs["labels"].long()),
    }


def evaluate_dpe_grid(
    outputs: dict,
    init_state: dict,
    alpha_values: list[float],
    temperature_values: list[float],
    momentum_values: list[float],
    confidence_threshold_values: list[float],
    time_series_weight_values: list[float],
    evidence_weight_values: list[float],
    selection_metric: str,
    selection_min_delta: float = 0.0,
) -> tuple[list[dict], dict]:
    rows = [
        evaluate_dpe_config(
            outputs,
            init_state,
            {
                "alpha": 0.0,
                "temperature": 0.0,
                "momentum": 1.0,
                "confidence_threshold": 0.0,
                "time_series_weight": 1.0,
                "evidence_weight": 1.0,
            },
        )
    ]
    for alpha in alpha_values:
        if float(alpha) == 0.0:
            continue
        for temperature in temperature_values:
            for momentum in momentum_values:
                for confidence_threshold in confidence_threshold_values:
                    for time_series_weight in time_series_weight_values:
                        for evidence_weight in evidence_weight_values:
                            rows.append(
                                evaluate_dpe_config(
                                    outputs,
                                    init_state,
                                    {
                                        "alpha": float(alpha),
                                        "temperature": float(temperature),
                                        "momentum": float(momentum),
                                        "confidence_threshold": float(confidence_threshold),
                                        "time_series_weight": float(time_series_weight),
                                        "evidence_weight": float(evidence_weight),
                                    },
                                )
                            )
    best = select_dpe_row(rows, selection_metric, min_delta=selection_min_delta)
    return rows, best


def normalized_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    entropy = entropy_from_logits(logits)
    denom = math.log(max(int(logits.shape[-1]), 2))
    return entropy / max(float(denom), 1e-8)


def initialize_dpe_strict_state(init_outputs: dict, num_classes: int) -> dict:
    vectors = dpe_vectors(init_outputs)
    labels = init_outputs["labels"].long()
    text_vec = vectors["evidence"]
    text_available = vectors["evidence_available"]
    time_vec = vectors["time_series"]
    time_available = vectors["time_series_available"]
    text_prototypes = text_vec.new_zeros(num_classes, text_vec.shape[-1])
    text_counts = torch.zeros(num_classes, dtype=torch.long)
    for class_id in range(num_classes):
        mask = (labels == class_id) & text_available
        text_counts[class_id] = int(mask.sum().item())
        if bool(mask.any()):
            text_prototypes[class_id] = F.normalize(text_vec[mask].mean(dim=0), dim=0)

    return {
        "text": text_prototypes,
        "text_available": text_counts > 0,
        "text_init_counts": text_counts,
        "text_update_count": torch.tensor(1, dtype=torch.long),
        "time": time_vec.new_zeros(num_classes, time_vec.shape[-1]),
        "time_available": torch.zeros(num_classes, dtype=torch.bool),
        "time_init_available_fraction": float(time_available.float().mean().item()) if time_available.numel() else 0.0,
        "time_queues": [[] for _ in range(num_classes)],
    }


def clone_dpe_strict_state(state: dict) -> dict:
    cloned = {}
    for key, value in state.items():
        if key == "time_queues":
            cloned[key] = [
                [(feature.clone(), float(entropy)) for feature, entropy in queue]
                for queue in value
            ]
        elif torch.is_tensor(value):
            cloned[key] = value.clone()
        else:
            cloned[key] = value
    return cloned


def dpe_strict_state_summary(state: dict) -> dict:
    queues = state.get("time_queues", [])
    return {
        "text_init_counts": [int(value) for value in state["text_init_counts"].tolist()],
        "text_active_classes": int(state["text_available"].long().sum().item()),
        "text_update_count": int(state["text_update_count"].item()),
        "time_queue_lengths": [int(len(queue)) for queue in queues],
        "time_active_classes": int(state["time_available"].long().sum().item()),
        "time_init_available_fraction": float(state.get("time_init_available_fraction", 0.0)),
    }


def dpe_strict_alignment_loss(text_proto: torch.Tensor, time_proto: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    active = active.bool()
    if int(active.long().sum().item()) <= 1:
        return text_proto.new_tensor(0.0)
    text_active = F.normalize(text_proto[active], dim=-1)
    time_active = F.normalize(time_proto[active], dim=-1)
    logits_tv = text_active @ time_active.T
    logits_vt = logits_tv.T
    target = torch.arange(logits_tv.shape[0], device=logits_tv.device)
    return 0.5 * (F.cross_entropy(logits_tv, target) + F.cross_entropy(logits_vt, target))


def dpe_strict_logits_from_prototypes(
    vectors: dict,
    text_proto: torch.Tensor,
    text_available: torch.Tensor,
    time_proto: torch.Tensor,
    time_available: torch.Tensor,
    temperature: float,
    affinity_alpha: float,
    affinity_beta: float,
) -> torch.Tensor:
    temp = max(float(temperature), 1e-6)
    n = int(vectors["time_series"].shape[0])
    num_classes = int(text_proto.shape[0])
    logits = text_proto.new_zeros(n, num_classes)
    active = torch.zeros(n, dtype=torch.bool, device=logits.device)

    if bool(text_available.any()):
        text_sim = vectors["time_series"] @ F.normalize(text_proto, dim=-1).T
        text_sim[:, ~text_available] = 0.0
        text_mask = vectors["time_series_available"].unsqueeze(-1).float()
        logits = logits + text_sim * text_mask
        active = active | vectors["time_series_available"].bool()

    if bool(time_available.any()):
        time_sim = vectors["time_series"] @ F.normalize(time_proto, dim=-1).T
        time_sim[:, ~time_available] = 0.0
        time_affinity = float(affinity_alpha) * torch.exp(-float(affinity_beta) * (1.0 - time_sim))
        time_affinity[:, ~time_available] = 0.0
        time_mask = vectors["time_series_available"].unsqueeze(-1).float()
        logits = logits + time_affinity * time_mask
        active = active | vectors["time_series_available"].bool()

    no_active = ~active
    if bool(no_active.any()):
        logits[no_active] = 0.0
    return logits / temp


def dpe_strict_optimize_residuals_for_sample(
    row_vectors: dict,
    state: dict,
    config: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    text_proto = state["text"].float()
    time_proto = state["time"].float()
    residual_steps = int(config.get("residual_steps", 0))
    temperature = float(config.get("temperature", 0.1))
    affinity_alpha = float(config.get("affinity_alpha", 6.0))
    affinity_beta = float(config.get("affinity_beta", 5.0))
    alignment_lambda = float(config.get("alignment_lambda", 0.5))
    if residual_steps <= 0:
        logits = dpe_strict_logits_from_prototypes(
            row_vectors,
            text_proto,
            state["text_available"],
            time_proto,
            state["time_available"],
            temperature,
            affinity_alpha,
            affinity_beta,
        )
        return logits.detach(), text_proto.detach(), time_proto.detach()

    text_residual = torch.zeros_like(text_proto, requires_grad=True)
    time_residual = torch.zeros_like(time_proto, requires_grad=True)
    optimizer = torch.optim.AdamW([text_residual, time_residual], lr=float(config.get("residual_lr", 5e-4)))
    text_star = text_proto
    time_star = time_proto
    logits = None
    for _ in range(residual_steps):
        optimizer.zero_grad(set_to_none=True)
        text_star = F.normalize(text_proto + text_residual, dim=-1)
        time_star = F.normalize(time_proto + time_residual, dim=-1)
        logits = dpe_strict_logits_from_prototypes(
            row_vectors,
            text_star,
            state["text_available"],
            time_star,
            state["time_available"],
            temperature,
            affinity_alpha,
            affinity_beta,
        )
        entropy_loss = entropy_from_logits(logits).mean()
        align_loss = dpe_strict_alignment_loss(
            text_star,
            time_star,
            state["text_available"] & state["time_available"],
        )
        loss = entropy_loss + alignment_lambda * align_loss
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        text_star = F.normalize(text_proto + text_residual, dim=-1)
        time_star = F.normalize(time_proto + time_residual, dim=-1)
        logits = dpe_strict_logits_from_prototypes(
            row_vectors,
            text_star,
            state["text_available"],
            time_star,
            state["time_available"],
            temperature,
            affinity_alpha,
            affinity_beta,
        )
    return logits.detach(), text_star.detach(), time_star.detach()


def update_dpe_strict_text_prototypes(
    state: dict,
    text_star: torch.Tensor,
) -> None:
    active = state["text_available"]
    if not bool(active.any()):
        return
    count = max(int(state["text_update_count"].item()), 1)
    updated = state["text"].clone()
    updated[active] = F.normalize((count - 1) * state["text"][active] + text_star[active], dim=-1)
    state["text"] = updated
    state["text_update_count"] += 1


def update_dpe_strict_time_queue(
    state: dict,
    class_id: int,
    vector: torch.Tensor,
    entropy: float,
    queue_size: int,
) -> bool:
    if queue_size <= 0 or not bool(torch.isfinite(vector).all()):
        return False
    class_id = int(class_id)
    vector = F.normalize(vector.float(), dim=0).detach()
    queue = state["time_queues"][class_id]
    if len(queue) < queue_size:
        queue.append((vector, float(entropy)))
        changed = True
    else:
        worst_idx, worst_item = max(enumerate(queue), key=lambda item: item[1][1])
        if float(entropy) < float(worst_item[1]):
            queue[worst_idx] = (vector, float(entropy))
            changed = True
        else:
            changed = False
    if changed:
        queue.sort(key=lambda item: item[1])
        stacked = torch.stack([feature for feature, _entropy in queue], dim=0)
        state["time"][class_id] = F.normalize(stacked.mean(dim=0), dim=0)
        state["time_available"][class_id] = True
    return changed


def dpe_strict_run_online(outputs: dict, init_state: dict, config: dict) -> tuple[torch.Tensor, dict]:
    state = clone_dpe_strict_state(init_state)
    vectors = dpe_vectors(outputs)
    base_logits = outputs["logits"].float()
    labels = outputs["labels"].long()
    num_classes = int(base_logits.shape[-1])
    final_rows = []
    text_update_count = 0
    time_queue_update_count = 0
    time_queue_update_counts = torch.zeros(num_classes, dtype=torch.long)
    pseudo_counts = torch.zeros(num_classes, dtype=torch.long)
    threshold = float(config.get("text_entropy_threshold", 0.1))
    queue_size = int(config.get("queue_size", 3))
    time_series_available_count = int(vectors["time_series_available"].long().sum().item())
    evidence_available_count = int(vectors["evidence_available"].long().sum().item())
    base_entropy = normalized_entropy_from_logits(base_logits)
    base_pred = torch.argmax(torch.softmax(base_logits, dim=-1), dim=-1)

    for idx in range(base_logits.shape[0]):
        row_vectors = {
            key: value[idx : idx + 1] if torch.is_tensor(value) and value.shape[:1] == base_logits.shape[:1] else value
            for key, value in vectors.items()
        }
        logits, text_star, _time_star = dpe_strict_optimize_residuals_for_sample(row_vectors, state, config)
        final_rows.append(logits)

        pred_id = int(base_pred[idx].item())
        entropy_value = float(base_entropy[idx].item())
        pseudo_counts[pred_id] += 1

        if entropy_value < threshold and bool(state["text_available"].any()):
            update_dpe_strict_text_prototypes(state, text_star)
            text_update_count += 1
        if bool(vectors["time_series_available"][idx]):
            changed = update_dpe_strict_time_queue(
                state,
                pred_id,
                vectors["time_series"][idx],
                entropy_value,
                queue_size,
            )
            if changed:
                time_queue_update_count += 1
                time_queue_update_counts[pred_id] += 1

    final_logits = torch.cat(final_rows, dim=0)
    return final_logits, {
        "num_samples": int(labels.numel()),
        "num_updates": int(text_update_count + time_queue_update_count),
        "text_update_count": int(text_update_count),
        "text_update_fraction": float(text_update_count / max(int(labels.numel()), 1)),
        "time_queue_update_count": int(time_queue_update_count),
        "time_queue_update_fraction": float(time_queue_update_count / max(int(labels.numel()), 1)),
        "time_queue_update_counts": [int(value) for value in time_queue_update_counts.tolist()],
        "pseudo_label_counts": [int(value) for value in pseudo_counts.tolist()],
        "time_series_available_fraction": float(time_series_available_count / max(int(labels.numel()), 1)),
        "evidence_available_fraction": float(evidence_available_count / max(int(labels.numel()), 1)),
        "dual_available_fraction": float(
            ((vectors["time_series_available"] & vectors["evidence_available"]).long().sum().item())
            / max(int(labels.numel()), 1)
        ),
        "final_state": dpe_strict_state_summary(state),
    }


def evaluate_dpe_strict_config(outputs: dict, init_state: dict, config: dict) -> dict:
    if bool(config.get("base_row", False)):
        return {
            "base_row": True,
            "temperature": 0.0,
            "queue_size": 0,
            "text_entropy_threshold": 0.0,
            "affinity_alpha": 0.0,
            "affinity_beta": 0.0,
            "residual_steps": 0,
            "residual_lr": 0.0,
            "alignment_lambda": 0.0,
            "uses_tda": False,
            "num_samples": int(outputs["labels"].numel()),
            "num_updates": 0,
            "text_update_count": 0,
            "time_queue_update_count": 0,
            **metrics_for_logits(outputs["logits"].float(), outputs["labels"].long()),
        }
    final_logits, stats = dpe_strict_run_online(outputs, init_state, config)
    return {
        "base_row": False,
        "temperature": float(config.get("temperature", 0.1)),
        "queue_size": int(config.get("queue_size", 3)),
        "text_entropy_threshold": float(config.get("text_entropy_threshold", 0.1)),
        "affinity_alpha": float(config.get("affinity_alpha", 6.0)),
        "affinity_beta": float(config.get("affinity_beta", 5.0)),
        "residual_steps": int(config.get("residual_steps", 1)),
        "residual_lr": float(config.get("residual_lr", 5e-4)),
        "alignment_lambda": float(config.get("alignment_lambda", 0.5)),
        "uses_tda": False,
        **stats,
        **metrics_for_logits(final_logits, outputs["labels"].long()),
    }


def select_dpe_strict_row(rows: list[dict], selection_metric: str, min_delta: float = 0.0) -> dict:
    return select_true_tta_row(
        rows,
        selection_metric,
        lambda row: bool(row.get("base_row", False)),
        has_tta_effect=lambda row: not bool(row.get("base_row", False)),
        min_delta=min_delta,
        no_candidate_message="DPE-strict grid contains only the base row.",
    )


def evaluate_dpe_strict_grid(
    outputs: dict,
    init_state: dict,
    temperature_values: list[float],
    queue_size_values: list[int],
    text_entropy_threshold_values: list[float],
    affinity_alpha_values: list[float],
    affinity_beta_values: list[float],
    residual_steps_values: list[int],
    residual_lr_values: list[float],
    alignment_lambda_values: list[float],
    selection_metric: str,
    selection_min_delta: float = 0.0,
) -> tuple[list[dict], dict]:
    rows = [evaluate_dpe_strict_config(outputs, init_state, {"base_row": True})]
    for temperature in temperature_values:
        for queue_size in queue_size_values:
            for text_entropy_threshold in text_entropy_threshold_values:
                for affinity_alpha in affinity_alpha_values:
                    for affinity_beta in affinity_beta_values:
                        for residual_steps in residual_steps_values:
                            for residual_lr in residual_lr_values:
                                for alignment_lambda in alignment_lambda_values:
                                    rows.append(
                                        evaluate_dpe_strict_config(
                                            outputs,
                                            init_state,
                                            {
                                                "temperature": float(temperature),
                                                "queue_size": int(queue_size),
                                                "text_entropy_threshold": float(text_entropy_threshold),
                                                "affinity_alpha": float(affinity_alpha),
                                                "affinity_beta": float(affinity_beta),
                                                "residual_steps": int(residual_steps),
                                                "residual_lr": float(residual_lr),
                                                "alignment_lambda": float(alignment_lambda),
                                            },
                                        )
                                    )
    best = select_dpe_strict_row(rows, selection_metric, min_delta=selection_min_delta)
    return rows, best


def class_prototypes_from_group(
    outputs: dict,
    group_labels: set[str],
    num_classes: int,
) -> dict:
    vec, available = dpe_group_vector(outputs, group_labels)
    labels = outputs["labels"].long()
    prototypes = vec.new_zeros(num_classes, vec.shape[-1])
    counts = torch.zeros(num_classes, dtype=torch.long)
    for class_id in range(num_classes):
        mask = (labels == class_id) & available
        counts[class_id] = int(mask.sum().item())
        if bool(mask.any()):
            prototypes[class_id] = F.normalize(vec[mask].mean(dim=0), dim=0)
    return {
        "prototypes": prototypes,
        "available": counts > 0,
        "counts": counts,
        "source_labels": sorted(group_labels),
    }


def prototype_summary(record: dict) -> dict:
    counts = record["counts"]
    available = record["available"]
    prototypes = record["prototypes"]
    return {
        "source_labels": list(record.get("source_labels", [])),
        "counts": [int(value) for value in counts.tolist()],
        "active_classes": int(available.long().sum().item()),
        "missing_classes": [int(idx) for idx, flag in enumerate(available.tolist()) if not flag],
        "prototype_norms": [float(value) for value in prototypes.norm(dim=-1).tolist()],
    }


def batclip_text_group(text_source: str) -> set[str]:
    if text_source == "summary_text":
        return {"summary_text"}
    if text_source == "evidence_context":
        return {"event_context", "evidence", "summary_text"}
    raise ValueError(f"Unsupported BATCLIP text source: {text_source}")


def initialize_batclip_state(train_outputs: dict, num_classes: int, text_source: str) -> dict:
    text_proto = class_prototypes_from_group(train_outputs, batclip_text_group(text_source), num_classes)
    if not bool(text_proto["available"].any()) and text_source == "summary_text":
        text_proto = class_prototypes_from_group(train_outputs, DPE_EVIDENCE_MODALITIES, num_classes)
        text_proto["source_labels"] = sorted(DPE_EVIDENCE_MODALITIES)
    return {
        "text": text_proto,
        "train_label_counts": label_counts(train_outputs["labels"], num_classes),
    }


def batclip_run_online(outputs: dict, init_state: dict, config: dict) -> tuple[torch.Tensor, dict]:
    vectors = dpe_vectors(outputs)
    time_vec = vectors["time_series"].float()
    available = vectors["time_series_available"].bool()
    base_logits = outputs["logits"].float()
    base_prob = torch.softmax(base_logits, dim=-1)
    base_pred = torch.argmax(base_prob, dim=-1)
    base_conf = torch.max(base_prob, dim=-1).values
    num_classes = int(base_logits.shape[-1])
    text_proto = F.normalize(init_state["text"]["prototypes"].float(), dim=-1)
    text_available = init_state["text"]["available"].bool()
    online_proto = time_vec.new_zeros(num_classes, time_vec.shape[-1])
    online_available = torch.zeros(num_classes, dtype=torch.bool)
    online_counts = torch.zeros(num_classes, dtype=torch.long)
    pseudo_counts = torch.zeros(num_classes, dtype=torch.long)
    proto_update_counts = torch.zeros(num_classes, dtype=torch.long)
    final_rows = []
    alignment_losses = []
    entropies = []
    update_count = 0

    temp = max(float(config.get("temperature", 0.1)), 1e-6)
    momentum = float(config.get("momentum", 0.9))
    confidence_threshold = float(config.get("confidence_threshold", 0.0))
    alignment_weight = float(config.get("alignment_weight", 1.0))
    entropy_weight = float(config.get("entropy_weight", 0.0))
    kl_weight = max(float(config.get("kl_weight", 0.0)), 0.0)

    for idx in range(base_logits.shape[0]):
        pred_id = int(base_pred[idx].item())
        pseudo_counts[pred_id] += 1
        adjustment = torch.zeros_like(base_logits[idx])
        if bool(available[idx]):
            if bool(text_available.any()):
                text_logits = time_vec[idx] @ text_proto.T / temp
                text_logits = text_logits.masked_fill(~text_available, 0.0)
                adjustment = adjustment + alignment_weight * text_logits
            if bool(online_available.any()):
                online_logits = time_vec[idx] @ F.normalize(online_proto, dim=-1).T / temp
                online_logits = online_logits.masked_fill(~online_available, 0.0)
                adjustment = adjustment + 0.5 * alignment_weight * online_logits
            if text_available[pred_id]:
                alignment_losses.append(float(1.0 - torch.dot(time_vec[idx], text_proto[pred_id]).item()))
        if entropy_weight != 0.0:
            sharpen = torch.log(base_prob[idx].clamp_min(1e-8))
            sharpen = sharpen - sharpen.mean()
            adjustment = adjustment + entropy_weight * sharpen
        final_rows.append(base_logits[idx : idx + 1] + adjustment.view(1, -1) / (1.0 + kl_weight))
        entropies.append(float(entropy_from_logits(base_logits[idx : idx + 1]).item()))

        if bool(available[idx]) and float(base_conf[idx].item()) >= confidence_threshold:
            if online_available[pred_id]:
                online_proto[pred_id] = F.normalize(
                    momentum * online_proto[pred_id] + (1.0 - momentum) * time_vec[idx],
                    dim=0,
                )
            else:
                online_proto[pred_id] = time_vec[idx]
                online_available[pred_id] = True
            update_count += 1
            online_counts[pred_id] += 1
            proto_update_counts[pred_id] += 1

    final_logits = torch.cat(final_rows, dim=0)
    return final_logits, {
        "num_samples": int(base_logits.shape[0]),
        "update_count": int(update_count),
        "prototype_update_count": int(update_count),
        "prototype_update_counts": [int(value) for value in proto_update_counts.tolist()],
        "pseudo_label_counts": [int(value) for value in pseudo_counts.tolist()],
        "time_series_available_fraction": float(available.float().mean().item()),
        "text_active_classes": int(text_available.long().sum().item()),
        "online_active_classes": int(online_available.long().sum().item()),
        "online_counts": [int(value) for value in online_counts.tolist()],
        "alignment_loss": float(np.mean(alignment_losses)) if alignment_losses else 0.0,
        "entropy_loss": float(np.mean(entropies)) if entropies else 0.0,
    }


def evaluate_batclip_config(outputs: dict, init_state: dict, config: dict) -> dict:
    if bool(config.get("base_row", False)):
        return {
            "base_row": True,
            "adapter": "none",
            "steps": 0,
            "lr": 0.0,
            "momentum": 0.0,
            "confidence_threshold": 0.0,
            "alignment_weight": 0.0,
            "entropy_weight": 0.0,
            "kl_weight": 0.0,
            "queue_size": 0,
            "temperature": 0.0,
            "update_count": 0,
            "prototype_update_count": 0,
            **metrics_for_logits(outputs["logits"].float(), outputs["labels"].long()),
        }
    final_logits, stats = batclip_run_online(outputs, init_state, config)
    return {
        "base_row": False,
        "adapter": str(config.get("adapter", "linear")),
        "steps": int(config.get("steps", 1)),
        "lr": float(config.get("lr", 0.0)),
        "momentum": float(config.get("momentum", 0.9)),
        "confidence_threshold": float(config.get("confidence_threshold", 0.0)),
        "alignment_weight": float(config.get("alignment_weight", 1.0)),
        "entropy_weight": float(config.get("entropy_weight", 0.0)),
        "kl_weight": float(config.get("kl_weight", 0.0)),
        "queue_size": int(config.get("queue_size", 0)),
        "temperature": float(config.get("temperature", 0.1)),
        "uses_tda": False,
        **stats,
        **metrics_for_logits(final_logits, outputs["labels"].long()),
    }


def select_batclip_row(rows: list[dict], selection_metric: str, min_delta: float = 0.0) -> dict:
    return select_true_tta_row(
        rows,
        selection_metric,
        lambda row: bool(row.get("base_row", False)),
        has_tta_effect=lambda row: (
            not bool(row.get("base_row", False))
            and row_float(row, "alignment_weight") > 0.0
            and row_float(row, "time_series_available_fraction") > 0.0
        ),
        min_delta=min_delta,
        no_candidate_message="BATCLIP grid contains no effective TimeCAP-adapted rows.",
    )


def evaluate_batclip_grid(outputs: dict, init_state: dict, args: argparse.Namespace) -> tuple[list[dict], dict]:
    rows = [evaluate_batclip_config(outputs, init_state, {"base_row": True})]
    for steps in parse_ints(args.batclip_steps_values):
        for lr in parse_floats(args.batclip_lr_values):
            for momentum in parse_floats(args.batclip_momentum_values):
                for threshold in parse_floats(args.batclip_confidence_threshold_values):
                    for alignment_weight in parse_floats(args.batclip_alignment_weight_values):
                        for entropy_weight in parse_floats(args.batclip_entropy_weight_values):
                            for kl_weight in parse_floats(args.batclip_kl_weight_values):
                                for queue_size in parse_ints(args.batclip_queue_size_values):
                                    for temperature in parse_floats(args.batclip_temperature_values):
                                        rows.append(
                                            evaluate_batclip_config(
                                                outputs,
                                                init_state,
                                                {
                                                    "adapter": args.batclip_adapter,
                                                    "steps": int(steps),
                                                    "lr": float(lr),
                                                    "momentum": float(momentum),
                                                    "confidence_threshold": float(threshold),
                                                    "alignment_weight": float(alignment_weight),
                                                    "entropy_weight": float(entropy_weight),
                                                    "kl_weight": float(kl_weight),
                                                    "queue_size": int(queue_size),
                                                    "temperature": float(temperature),
                                                },
                                            )
                                        )
    return rows, select_batclip_row(rows, args.selection_metric, min_delta=args.selection_min_delta)


def vq_ttt_filter_vectors(time_vec: torch.Tensor, rank: int, steps: int, lr: float, max_delta: float) -> tuple[torch.Tensor, dict]:
    if int(steps) <= 0 or float(lr) == 0.0 or int(rank) <= 0:
        return time_vec, {"mean_filter_delta": 0.0, "frequency_gate_norm": 0.0}
    spectrum = torch.fft.rfft(time_vec.float(), dim=-1)
    mag = spectrum.abs()
    centered = mag - mag.mean(dim=-1, keepdim=True)
    scale = centered / mag.std(dim=-1, keepdim=True).clamp_min(1e-6)
    keep = min(int(rank), int(scale.shape[-1]))
    band = torch.zeros_like(scale)
    band[:, :keep] = scale[:, :keep]
    delta = float(max_delta) * torch.tanh(float(lr) * float(steps) * band)
    gated = spectrum * (1.0 + delta)
    filtered = torch.fft.irfft(gated, n=int(time_vec.shape[-1]), dim=-1)
    filtered = F.normalize(filtered, dim=-1)
    return filtered, {
        "mean_filter_delta": float(delta.abs().mean().item()),
        "frequency_gate_norm": float(delta.norm(dim=-1).mean().item()),
    }


def vq_ttt_logits(outputs: dict, init_state: dict, config: dict) -> tuple[torch.Tensor, dict]:
    vectors = dpe_vectors(outputs)
    time_vec = vectors["time_series"].float()
    filtered, filter_stats = vq_ttt_filter_vectors(
        time_vec,
        rank=int(config.get("rank", 4)),
        steps=int(config.get("steps", 1)),
        lr=float(config.get("lr", 0.01)),
        max_delta=float(config.get("max_filter_delta", 0.25)),
    )
    proto = F.normalize(init_state["time"]["prototypes"].float(), dim=-1)
    available = init_state["time"]["available"].bool()
    temp = max(float(config.get("temperature", 0.1)), 1e-6)
    proto_logits = filtered @ proto.T / temp
    proto_logits = proto_logits.masked_fill(~available, 0.0)
    base_logits = outputs["logits"].float()
    base_prob = torch.softmax(base_logits, dim=-1)
    entropy_weight = float(config.get("entropy_weight", 1.0))
    consistency_weight = float(config.get("consistency_weight", 0.25))
    reconstruction_weight = float(config.get("reconstruction_weight", 0.01))
    adjustment = entropy_weight * proto_logits
    if consistency_weight != 0.0:
        adjustment = adjustment + consistency_weight * torch.log(base_prob.clamp_min(1e-8))
    if reconstruction_weight != 0.0:
        adjustment = adjustment - reconstruction_weight * (filtered - time_vec).square().mean(dim=-1, keepdim=True)
    final_logits = base_logits + adjustment
    stats = {
        **filter_stats,
        "selected_view_fraction": 1.0,
        "time_series_available_fraction": float(vectors["time_series_available"].float().mean().item()),
        "prototype_active_classes": int(available.long().sum().item()),
    }
    return final_logits, stats


def evaluate_vq_ttt_config(outputs: dict, init_state: dict, config: dict) -> dict:
    if bool(config.get("base_row", False)):
        return {
            "base_row": True,
            "filter": "identity",
            "rank": 0,
            "steps": 0,
            "lr": 0.0,
            "lora_rank": 0,
            "lora_alpha": 0.0,
            "lora_layers": "none",
            "entropy_weight": 0.0,
            "consistency_weight": 0.0,
            "reconstruction_weight": 0.0,
            "num_views": 1,
            "mean_filter_delta": 0.0,
            "frequency_gate_norm": 0.0,
            "selected_view_fraction": 0.0,
            **metrics_for_logits(outputs["logits"].float(), outputs["labels"].long()),
        }
    final_logits, stats = vq_ttt_logits(outputs, init_state, config)
    return {
        "base_row": False,
        "filter": str(config.get("filter", "fft_low_rank")),
        "rank": int(config.get("rank", 4)),
        "steps": int(config.get("steps", 1)),
        "lr": float(config.get("lr", 0.01)),
        "lora_rank": int(config.get("lora_rank", 0)),
        "lora_alpha": float(config.get("lora_alpha", 0.0)),
        "lora_layers": str(config.get("lora_layers", "none")),
        "entropy_weight": float(config.get("entropy_weight", 1.0)),
        "consistency_weight": float(config.get("consistency_weight", 0.25)),
        "reconstruction_weight": float(config.get("reconstruction_weight", 0.01)),
        "num_views": int(config.get("num_views", 1)),
        "uses_tda": False,
        **stats,
        **metrics_for_logits(final_logits, outputs["labels"].long()),
    }


def select_vq_ttt_row(rows: list[dict], selection_metric: str, min_delta: float = 0.0) -> dict:
    return select_true_tta_row(
        rows,
        selection_metric,
        lambda row: bool(row.get("base_row", False)),
        has_tta_effect=lambda row: (
            not bool(row.get("base_row", False))
            and row_float(row, "steps") > 0.0
            and row_float(row, "mean_filter_delta") > 0.0
        ),
        min_delta=min_delta,
        no_candidate_message="VQ-TTT grid contains no effective frequency-modulation rows.",
    )


def evaluate_vq_ttt_grid(outputs: dict, init_state: dict, args: argparse.Namespace) -> tuple[list[dict], dict]:
    rows = [evaluate_vq_ttt_config(outputs, init_state, {"base_row": True})]
    for rank in parse_ints(args.vq_ttt_rank_values):
        for steps in parse_ints(args.vq_ttt_steps_values):
            for lr in parse_floats(args.vq_ttt_lr_values):
                for lora_rank in parse_ints(args.vq_ttt_lora_rank_values):
                    for lora_alpha in parse_floats(args.vq_ttt_lora_alpha_values):
                        for entropy_weight in parse_floats(args.vq_ttt_entropy_weight_values):
                            for consistency_weight in parse_floats(args.vq_ttt_consistency_weight_values):
                                for reconstruction_weight in parse_floats(args.vq_ttt_reconstruction_weight_values):
                                    for num_views in parse_ints(args.vq_ttt_num_views_values):
                                        rows.append(
                                            evaluate_vq_ttt_config(
                                                outputs,
                                                init_state,
                                                {
                                                    "filter": args.vq_ttt_filter,
                                                    "rank": int(rank),
                                                    "steps": int(steps),
                                                    "lr": float(lr),
                                                    "lora_rank": int(lora_rank),
                                                    "lora_alpha": float(lora_alpha),
                                                    "lora_layers": args.vq_ttt_lora_layers,
                                                    "entropy_weight": float(entropy_weight),
                                                    "consistency_weight": float(consistency_weight),
                                                    "reconstruction_weight": float(reconstruction_weight),
                                                    "num_views": int(num_views),
                                                    "temperature": 0.1,
                                                    "max_filter_delta": float(args.vq_ttt_max_filter_delta),
                                                },
                                            )
                                        )
    return rows, select_vq_ttt_row(rows, args.selection_metric, min_delta=args.selection_min_delta)


def sda_smooth_vectors(vec: torch.Tensor, strength: float) -> torch.Tensor:
    if float(strength) == 0.0 or vec.shape[-1] < 3:
        return F.normalize(vec.float(), dim=-1)
    left = torch.roll(vec.float(), shifts=1, dims=-1)
    right = torch.roll(vec.float(), shifts=-1, dims=-1)
    smoothed = 0.5 * vec.float() + 0.25 * left + 0.25 * right
    return F.normalize((1.0 - float(strength)) * vec.float() + float(strength) * smoothed, dim=-1)


def initialize_sda_state(train_outputs: dict, num_classes: int, config: dict) -> dict:
    vectors = dpe_vectors(train_outputs)
    time_vec = vectors["time_series"].float()
    labels = train_outputs["labels"].long()
    available = vectors["time_series_available"].bool()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(config.get("seed", 2026)))
    synthetic_per_class = int(config.get("num_synthetic_per_class", 16))
    noise_std = float(config.get("noise_std", 0.05))
    warp_strength = float(config.get("warp_strength", 0.25))
    mix_weight = float(config.get("mix_diffusion_weight", 0.0))
    prototypes = time_vec.new_zeros(num_classes, time_vec.shape[-1])
    counts = torch.zeros(num_classes, dtype=torch.long)
    global_pool = time_vec[available] if bool(available.any()) else time_vec
    global_proto = F.normalize(global_pool.mean(dim=0), dim=0)

    for class_id in range(num_classes):
        class_pool = time_vec[(labels == class_id) & available]
        if not bool(class_pool.numel()):
            continue
        picks = torch.randint(class_pool.shape[0], (max(synthetic_per_class, 1),), generator=generator)
        synth = class_pool[picks].clone()
        if noise_std > 0:
            synth = synth + noise_std * torch.randn(synth.shape, generator=generator, dtype=synth.dtype)
        if warp_strength != 0.0 and synth.shape[-1] > 2:
            synth = sda_smooth_vectors(synth, warp_strength)
        synth_proto = F.normalize(synth.mean(dim=0), dim=0)
        if mix_weight != 0.0:
            synth_proto = F.normalize((1.0 - mix_weight) * synth_proto + mix_weight * global_proto, dim=0)
        prototypes[class_id] = synth_proto
        counts[class_id] = int(synth.shape[0])
    return {
        "synthetic": {
            "prototypes": prototypes,
            "available": counts > 0,
            "counts": counts,
            "source_labels": ["synthetic_time_series"],
        },
        "train_label_counts": label_counts(train_outputs["labels"], num_classes),
    }


def sda_logits(outputs: dict, init_state: dict, config: dict) -> tuple[torch.Tensor, dict]:
    vectors = dpe_vectors(outputs)
    target = sda_smooth_vectors(vectors["time_series"].float(), float(config.get("transform_strength", 0.25)))
    proto = F.normalize(init_state["synthetic"]["prototypes"].float(), dim=-1)
    available = init_state["synthetic"]["available"].bool()
    temp = max(float(config.get("temperature", 0.1)), 1e-6)
    synth_logits = target @ proto.T / temp
    synth_logits = synth_logits.masked_fill(~available, 0.0)
    final_logits = outputs["logits"].float() + float(config.get("alpha", 0.5)) * synth_logits
    return final_logits, {
        "synthetic_active_classes": int(available.long().sum().item()),
        "time_series_available_fraction": float(vectors["time_series_available"].float().mean().item()),
        "target_transform_norm": float((target - vectors["time_series"].float()).norm(dim=-1).mean().item()),
    }


def evaluate_sda_config(outputs: dict, init_state: dict, config: dict) -> dict:
    if bool(config.get("base_row", False)):
        return {
            "base_row": True,
            "generator": "none",
            "num_synthetic_per_class": 0,
            "noise_std": 0.0,
            "warp_strength": 0.0,
            "alpha": 0.0,
            "temperature": 0.0,
            "transform_strength": 0.0,
            "mix_diffusion_weight": 0.0,
            "synthetic_active_classes": 0,
            "target_transform_norm": 0.0,
            **metrics_for_logits(outputs["logits"].float(), outputs["labels"].long()),
        }
    final_logits, stats = sda_logits(outputs, init_state, config)
    return {
        "base_row": False,
        "generator": str(config.get("generator", "bootstrap")),
        "num_synthetic_per_class": int(config.get("num_synthetic_per_class", 16)),
        "noise_std": float(config.get("noise_std", 0.05)),
        "warp_strength": float(config.get("warp_strength", 0.25)),
        "alpha": float(config.get("alpha", 0.5)),
        "temperature": float(config.get("temperature", 0.1)),
        "transform_strength": float(config.get("transform_strength", 0.25)),
        "mix_diffusion_weight": float(config.get("mix_diffusion_weight", 0.0)),
        "state_key": str(config.get("state_key", "")),
        "uses_tda": False,
        **stats,
        **metrics_for_logits(final_logits, outputs["labels"].long()),
    }


def select_sda_row(rows: list[dict], selection_metric: str, min_delta: float = 0.0) -> dict:
    return select_true_tta_row(
        rows,
        selection_metric,
        lambda row: bool(row.get("base_row", False)),
        has_tta_effect=lambda row: (
            not bool(row.get("base_row", False))
            and row_float(row, "alpha") > 0.0
            and row_float(row, "synthetic_active_classes") > 0.0
        ),
        min_delta=min_delta,
        no_candidate_message="SDA grid contains no effective synthetic-domain rows.",
    )


def evaluate_sda_grid(train_outputs: dict, outputs: dict, num_classes: int, args: argparse.Namespace) -> tuple[list[dict], dict, dict]:
    rows = [evaluate_sda_config(outputs, {}, {"base_row": True})]
    states: dict[str, dict] = {}
    for num_synthetic in parse_ints(args.sda_num_synthetic_per_class_values):
        for noise_std in parse_floats(args.sda_noise_std_values):
            for warp_strength in parse_floats(args.sda_warp_strength_values):
                for mix_weight in parse_floats(args.sda_mix_diffusion_weight_values):
                    state_config = {
                        "generator": args.sda_generator,
                        "num_synthetic_per_class": int(num_synthetic),
                        "noise_std": float(noise_std),
                        "warp_strength": float(warp_strength),
                        "mix_diffusion_weight": float(mix_weight),
                        "seed": int(args.sda_synthetic_seed),
                    }
                    key = json.dumps(state_config, sort_keys=True)
                    states[key] = initialize_sda_state(train_outputs, num_classes, state_config)
                    for alpha in parse_floats(args.sda_alpha_values):
                        for temperature in parse_floats(args.sda_temperature_values):
                            for transform_strength in parse_floats(args.sda_transform_strength_values):
                                config = {
                                    **state_config,
                                    "alpha": float(alpha),
                                    "temperature": float(temperature),
                                    "transform_strength": float(transform_strength),
                                    "state_key": key,
                                }
                                rows.append(evaluate_sda_config(outputs, states[key], config))
    best = select_sda_row(rows, args.selection_metric, min_delta=args.selection_min_delta)
    return rows, best, states[str(best["state_key"])] if "state_key" in best else {}


def evaluate_grid(
    outputs: dict,
    cache: dict,
    k_values: list[int],
    alpha_values: list[float],
    temperature_values: list[float],
    confidence_threshold_values: list[float],
    prior_tau_values: list[float],
    base_confidence_threshold_values: list[float],
    adaptive_power_values: list[float],
    update_mode: str,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    selection_metric: str,
    selection_min_delta: float = 0.0,
    exclude_self_start: int | None = None,
) -> tuple[list[dict], dict]:
    labels = outputs["labels"].long()
    num_classes = int(outputs["logits"].shape[-1])
    rows = []
    class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
    class_prior = class_prior / class_prior.sum().clamp_min(1.0)
    for prior_tau in prior_tau_values:
        final_logits = calibrated_logits(outputs["logits"], class_prior, prior_tau)
        rows.append(
            {
                "k": 0,
                "alpha": 0.0,
                "temperature": 0.0,
                "confidence_threshold": 0.0,
                "base_confidence_threshold": 1.0,
                "adaptive_power": 1.0,
                "cache_update_mode": update_mode,
                "prior_tau": float(prior_tau),
                "cache_logit_mode": mode,
                "cache_similarity_mode": similarity_mode,
                "cache_coverage": 0.0,
                **metrics_for_logits(final_logits, labels),
            }
        )
    for k in k_values:
        for temperature in temperature_values:
            cache_logit, cache_confidence = cache_logits(
                outputs,
                cache,
                num_classes=num_classes,
                k=k,
                temperature=temperature,
                mode=mode,
                similarity_mode=similarity_mode,
                trend_similarity_weight=trend_similarity_weight,
                exclude_self_start=exclude_self_start,
            )
            for alpha in alpha_values:
                if alpha == 0:
                    continue
                for confidence_threshold in confidence_threshold_values:
                    for base_confidence_threshold in base_confidence_threshold_values:
                        for adaptive_power in adaptive_power_values:
                            cache_updated = apply_cache_update(
                                outputs["logits"],
                                cache_logit,
                                cache_confidence,
                                alpha=float(alpha),
                                confidence_threshold=float(confidence_threshold),
                                update_mode=update_mode,
                                base_confidence_threshold=float(base_confidence_threshold),
                                adaptive_power=float(adaptive_power),
                            )
                            for prior_tau in prior_tau_values:
                                final_logits = calibrated_logits(cache_updated, class_prior, prior_tau)
                                rows.append(
                                    {
                                        "k": int(k),
                                        "alpha": float(alpha),
                                        "temperature": float(temperature),
                                        "confidence_threshold": float(confidence_threshold),
                                        "base_confidence_threshold": float(base_confidence_threshold),
                                        "adaptive_power": float(adaptive_power),
                                        "cache_update_mode": update_mode,
                                        "prior_tau": float(prior_tau),
                                        "cache_logit_mode": mode,
                                        "cache_similarity_mode": similarity_mode,
                                        "cache_coverage": cache_coverage_value(
                                            cache_confidence,
                                            confidence_threshold=float(confidence_threshold),
                                            model_logits=outputs["logits"],
                                            update_mode=update_mode,
                                            base_confidence_threshold=float(base_confidence_threshold),
                                            adaptive_power=float(adaptive_power),
                                        ),
                                        **metrics_for_logits(final_logits, labels),
                                    }
                                )
    best = select_tda_row(rows, selection_metric, min_delta=selection_min_delta)
    return rows, best


def evaluate_fixed(
    outputs: dict,
    cache: dict,
    config: dict,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    update_mode: str = "fixed",
) -> dict:
    labels = outputs["labels"].long()
    num_classes = int(outputs["logits"].shape[-1])
    class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
    class_prior = class_prior / class_prior.sum().clamp_min(1.0)
    prior_tau = float(config.get("prior_tau", 0.0))
    if float(config["alpha"]) == 0.0:
        final_logits = calibrated_logits(outputs["logits"], class_prior, prior_tau)
        return {
            "k": 0,
            "alpha": 0.0,
            "temperature": 0.0,
            "confidence_threshold": 0.0,
            "base_confidence_threshold": 1.0,
            "adaptive_power": 1.0,
            "cache_update_mode": update_mode,
            "prior_tau": prior_tau,
            "cache_logit_mode": mode,
            "cache_similarity_mode": similarity_mode,
            "cache_coverage": 0.0,
            **metrics_for_logits(final_logits, labels),
        }
    cache_logit, cache_confidence = cache_logits(
        outputs,
        cache,
        num_classes=num_classes,
        k=int(config["k"]),
        temperature=float(config["temperature"]),
        mode=mode,
        similarity_mode=similarity_mode,
        trend_similarity_weight=trend_similarity_weight,
    )
    confidence_threshold = float(config.get("confidence_threshold", 0.0))
    final_logits = apply_cache_update(
        outputs["logits"],
        cache_logit,
        cache_confidence,
        alpha=float(config["alpha"]),
        confidence_threshold=confidence_threshold,
        update_mode=update_mode,
        base_confidence_threshold=float(config.get("base_confidence_threshold", 1.0)),
        adaptive_power=float(config.get("adaptive_power", 1.0)),
    )
    final_logits = calibrated_logits(final_logits, class_prior, prior_tau)
    return {
        "k": int(config["k"]),
        "alpha": float(config["alpha"]),
        "temperature": float(config["temperature"]),
        "confidence_threshold": confidence_threshold,
        "base_confidence_threshold": float(config.get("base_confidence_threshold", 1.0)),
        "adaptive_power": float(config.get("adaptive_power", 1.0)),
        "cache_update_mode": update_mode,
        "prior_tau": prior_tau,
        "cache_logit_mode": mode,
        "cache_similarity_mode": similarity_mode,
        "cache_coverage": cache_coverage_value(
            cache_confidence,
            confidence_threshold=confidence_threshold,
            model_logits=outputs["logits"],
            update_mode=update_mode,
            base_confidence_threshold=float(config.get("base_confidence_threshold", 1.0)),
            adaptive_power=float(config.get("adaptive_power", 1.0)),
        ),
        **metrics_for_logits(final_logits, labels),
    }


def topk_retrieval(
    query_outputs: dict,
    cache_outputs: dict,
    query_index: int,
    k: int,
    similarity_mode: str,
    trend_similarity_weight: float,
    exclude_self_start: int | None = None,
) -> list[dict]:
    sim = segmented_similarity(query_outputs, cache_outputs, similarity_mode, trend_similarity_weight=trend_similarity_weight)
    scores = sim[query_index].clone()
    if exclude_self_start is not None:
        self_index = exclude_self_start + query_index
        if 0 <= self_index < scores.shape[0]:
            scores[self_index] = -float("inf")
    actual_k = min(max(1, int(k)), int(scores.shape[0]))
    values, indices = torch.topk(scores, k=actual_k, dim=0)
    rows = []
    for score, idx in zip(values.tolist(), indices.tolist()):
        rows.append(
            {
                "cache_index": int(idx),
                "sample_id": str(cache_outputs["sample_ids"][int(idx)]),
                "ticker": str(cache_outputs["tickers"][int(idx)]),
                "label_id": int(cache_outputs["labels"][int(idx)].item()),
                "score": float(score),
            }
        )
    return rows


def class_balanced_retrieval(pool: list[dict], example_k: int, num_classes: int) -> list[dict]:
    by_class = {class_id: [] for class_id in range(num_classes)}
    for item in pool:
        by_class[int(item["label_id"])].append(item)
    selected = []
    while len(selected) < example_k:
        added = False
        for class_id in range(num_classes):
            if by_class[class_id]:
                selected.append(by_class[class_id].pop(0))
                added = True
                if len(selected) >= example_k:
                    break
        if not added:
            break
    if len(selected) < example_k:
        used = {item["sample_id"] for item in selected}
        for item in pool:
            if item["sample_id"] not in used:
                selected.append(item)
                if len(selected) >= example_k:
                    break
    return selected


def retrieval_label_prior(pool: list[dict], num_classes: int, temperature: float) -> tuple[list[float], float, int]:
    if not pool:
        return [0.0 for _ in range(num_classes)], 0.0, 0
    scores = torch.tensor([float(item["score"]) for item in pool], dtype=torch.float32)
    weights = torch.softmax(scores / max(float(temperature), 1e-6), dim=0)
    probs = torch.zeros(num_classes, dtype=torch.float32)
    for item, weight in zip(pool, weights):
        probs[int(item["label_id"])] += weight
    confidence = float(probs.max().item())
    pred = int(probs.argmax().item())
    return [float(value) for value in probs.tolist()], confidence, pred


def tda_prior_prompt_text(
    prior: list[float],
    confidence: float,
    pred: int,
    class_names: tuple[str, ...] | list[str],
) -> str:
    parts = [f"{class_names[idx]}={prior[idx]:.3f}" for idx in range(len(class_names))]
    return (
        "TDA retrieval prior from the historical cache: "
        + ", ".join(parts)
        + f". TDA's nearest-neighbor prototype prediction is {class_names[pred]} "
        + f"with confidence {confidence:.3f}. Use this as calibration evidence, not as a hard rule."
    )


def tda_aware_user_prompt(
    example_texts: list[str],
    example_labels: list[int],
    query_text: str,
    class_names: tuple[str, ...] | list[str],
    tda_prior_text: str | None,
    prompt_style: str = "generic",
) -> str:
    if prompt_style == "timecap_finance":
        base = build_timecap_user_prompt(example_texts, example_labels, query_text, class_names)
    else:
        chunks = [
            "This is a TDA-guided in-context prediction step.",
            "The multimodal encoder retrieved historical samples that may be relevant to the current sample.",
            "Each retrieved example includes the realized label. Use examples as calibration evidence, not as hard rules.",
            f"Here are {len(example_texts)} retrieved examples.",
        ]
        for idx, (text, label) in enumerate(zip(example_texts, example_labels), start=1):
            chunks.append(f"Example {idx}:\n{text}\nOutcome: {class_names[int(label)]}")
        chunks.append("Current sample:")
        chunks.append(query_text)
        chunks.append(f"Predict the current sample label. Respond with exactly one of: {', '.join(class_names)}.")
        base = "\n\n".join(chunks)
    if not tda_prior_text:
        return base
    marker = "Current sample:\n\n"
    if marker in base:
        return base.replace(marker, tda_prior_text + "\n\n" + marker, 1)
    return tda_prior_text + "\n\n" + base


def llm_onehot_logits(
    outputs: dict,
    cache: dict,
    cache_config: dict,
    records_by_id: dict[str, dict],
    summary_text_bank: dict[str, str],
    args: argparse.Namespace,
    class_names: tuple[str, ...] | list[str],
    llm_base_url: str,
    llm_api_key: str,
    llm_model: str,
    dataset_name: str,
    exclude_self_start: int | None = None,
) -> tuple[torch.Tensor, list[dict]]:
    num_classes = len(class_names)
    llm_logits = torch.zeros((len(outputs["sample_ids"]), num_classes), dtype=torch.float32)
    rows = []

    for query_index, sample_id in enumerate(outputs["sample_ids"]):
        sample = records_by_id[sample_id]
        query_text = build_llm_prompt_text(
            sample,
            summary_text_bank.get(sample_id, ""),
            args.llm_prompt_mode,
            args.llm_summary_chars,
        )
        retrieval_pool_k = max(int(args.llm_retrieval_pool_k), int(args.llm_example_k))
        retrieved_pool = topk_retrieval(
            outputs,
            cache,
            query_index=query_index,
            k=retrieval_pool_k,
            similarity_mode=args.cache_similarity_mode,
            trend_similarity_weight=args.trend_similarity_weight,
            exclude_self_start=exclude_self_start,
        )
        use_balanced = args.llm_prompt_strategy in {"class_balanced", "class_balanced_tda_prior"}
        use_tda_prior = args.llm_prompt_strategy in {"tda_prior", "class_balanced_tda_prior"}
        retrieved = (
            class_balanced_retrieval(retrieved_pool, args.llm_example_k, num_classes)
            if use_balanced
            else retrieved_pool[: args.llm_example_k]
        )
        tda_prior, tda_confidence, tda_pred = retrieval_label_prior(
            retrieved_pool,
            num_classes,
            temperature=args.llm_prompt_temperature,
        )
        tda_prior_text = (
            tda_prior_prompt_text(tda_prior, tda_confidence, tda_pred, class_names)
            if use_tda_prior
            else None
        )
        example_texts = []
        example_labels = []
        for item in retrieved:
            neighbor = records_by_id[item["sample_id"]]
            example_texts.append(
                build_llm_prompt_text(
                    neighbor,
                    summary_text_bank.get(item["sample_id"], ""),
                    args.llm_prompt_mode,
                    args.llm_summary_chars,
                )
            )
            example_labels.append(int(item["label_id"]))

        system_text = build_llm_system_prompt(class_names, dataset_name=dataset_name, prompt_style=args.llm_prompt_style)
        user_text = tda_aware_user_prompt(
            example_texts,
            example_labels,
            query_text,
            class_names,
            tda_prior_text,
            prompt_style=args.llm_prompt_style,
        )
        response_text = "<dry-run>"
        error = None
        parsed = None
        if not args.llm_dry_run:
            try:
                response_text = chat_completion_text(
                    base_url=llm_base_url,
                    api_key=llm_api_key,
                    model=llm_model,
                    system_prompt_text=system_text,
                    user_prompt_text=user_text,
                    temperature=args.llm_temperature,
                    max_tokens=args.llm_max_tokens,
                    timeout=args.llm_timeout,
                    top_p=args.llm_top_p,
                    retries=args.llm_retries,
                    retry_backoff=args.llm_retry_backoff,
                    thinking_type=args.llm_thinking_type,
                )
                parsed = parse_label_text(response_text)
            except Exception as exc:
                error = str(exc)

        if parsed is not None:
            llm_logits[query_index, int(parsed)] = 1.0
        rows.append(
            {
                "sample_id": sample_id,
                "ticker": sample.get("ticker"),
                "y_true": int(outputs["labels"][query_index].item()),
                "llm_pred": int(parsed) if parsed is not None else None,
                "retrieved": retrieved,
                "retrieved_pool": retrieved_pool,
                "tda_prior": tda_prior,
                "tda_confidence": tda_confidence,
                "tda_pred": tda_pred,
                "system_prompt": system_text,
                "user_prompt": user_text,
                "response_text": response_text,
                "error": error,
            }
        )

    return llm_logits, rows


def evaluate_tda_llm_grid(
    outputs: dict,
    cache: dict,
    llm_logits: torch.Tensor,
    k_values: list[int],
    alpha_values: list[float],
    temperature_values: list[float],
    confidence_threshold_values: list[float],
    base_confidence_threshold_values: list[float],
    adaptive_power_values: list[float],
    update_mode: str,
    prior_tau_values: list[float],
    llm_beta_values: list[float],
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    selection_metric: str,
    exclude_self_start: int | None = None,
) -> tuple[list[dict], dict]:
    labels = outputs["labels"].long()
    num_classes = int(outputs["logits"].shape[-1])
    rows = []
    class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
    class_prior = class_prior / class_prior.sum().clamp_min(1.0)

    for k in k_values:
        for temperature in temperature_values:
            cache_logit, cache_confidence = cache_logits(
                outputs,
                cache,
                num_classes=num_classes,
                k=k,
                temperature=temperature,
                mode=mode,
                similarity_mode=similarity_mode,
                trend_similarity_weight=trend_similarity_weight,
                exclude_self_start=exclude_self_start,
            )
            for alpha in alpha_values:
                for confidence_threshold in confidence_threshold_values:
                    for base_confidence_threshold in base_confidence_threshold_values:
                        for adaptive_power in adaptive_power_values:
                            cache_updated = (
                                apply_cache_update(
                                    outputs["logits"],
                                    cache_logit,
                                    cache_confidence,
                                    alpha=float(alpha),
                                    confidence_threshold=float(confidence_threshold),
                                    update_mode=update_mode,
                                    base_confidence_threshold=float(base_confidence_threshold),
                                    adaptive_power=float(adaptive_power),
                                )
                                if float(alpha) != 0.0
                                else outputs["logits"]
                            )
                            for llm_beta in llm_beta_values:
                                fused_logits = cache_updated + float(llm_beta) * llm_logits
                                for prior_tau in prior_tau_values:
                                    final_logits = calibrated_logits(fused_logits, class_prior, prior_tau)
                                    rows.append(
                                        {
                                            "k": int(k),
                                            "alpha": float(alpha),
                                            "temperature": float(temperature),
                                            "confidence_threshold": float(confidence_threshold),
                                            "base_confidence_threshold": float(base_confidence_threshold),
                                            "adaptive_power": float(adaptive_power),
                                            "cache_update_mode": update_mode,
                                            "prior_tau": float(prior_tau),
                                            "llm_beta": float(llm_beta),
                                            "cache_logit_mode": mode,
                                            "cache_similarity_mode": similarity_mode,
                                            "cache_coverage": cache_coverage_value(
                                                cache_confidence,
                                                confidence_threshold=float(confidence_threshold),
                                                model_logits=outputs["logits"],
                                                update_mode=update_mode,
                                                base_confidence_threshold=float(base_confidence_threshold),
                                                adaptive_power=float(adaptive_power),
                                            ),
                                            "llm_parse_rate": float((llm_logits.sum(dim=-1) > 0).float().mean().item()),
                                            **metrics_for_logits(final_logits, labels),
                                        }
                                    )
    best = select_fusion_tta_row(rows, selection_metric, min_delta=0.0, beta_key="llm_beta")
    return rows, best


def evaluate_tda_llm_fixed(
    outputs: dict,
    cache: dict,
    llm_logits: torch.Tensor,
    config: dict,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
) -> dict:
    labels = outputs["labels"].long()
    num_classes = int(outputs["logits"].shape[-1])
    class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
    class_prior = class_prior / class_prior.sum().clamp_min(1.0)
    cache_update_mode = str(config.get("cache_update_mode", "fixed"))
    base_confidence_threshold = float(config.get("base_confidence_threshold", 1.0))
    adaptive_power = float(config.get("adaptive_power", 1.0))
    cache_logit, cache_confidence = cache_logits(
        outputs,
        cache,
        num_classes=num_classes,
        k=int(config["k"]),
        temperature=float(config["temperature"]),
        mode=mode,
        similarity_mode=similarity_mode,
        trend_similarity_weight=trend_similarity_weight,
    )
    base_logits = apply_cache_update(
        outputs["logits"],
        cache_logit,
        cache_confidence,
        alpha=float(config["alpha"]),
        confidence_threshold=float(config["confidence_threshold"]),
        update_mode=cache_update_mode,
        base_confidence_threshold=base_confidence_threshold,
        adaptive_power=adaptive_power,
    ) if float(config["alpha"]) != 0.0 else outputs["logits"]
    fused_logits = base_logits + float(config.get("llm_beta", 0.0)) * llm_logits
    final_logits = calibrated_logits(fused_logits, class_prior, float(config.get("prior_tau", 0.0)))
    return {
        "k": int(config["k"]),
        "alpha": float(config["alpha"]),
        "temperature": float(config["temperature"]),
        "confidence_threshold": float(config["confidence_threshold"]),
        "base_confidence_threshold": base_confidence_threshold,
        "adaptive_power": adaptive_power,
        "cache_update_mode": cache_update_mode,
        "prior_tau": float(config.get("prior_tau", 0.0)),
        "llm_beta": float(config.get("llm_beta", 0.0)),
        "cache_logit_mode": mode,
        "cache_similarity_mode": similarity_mode,
        "cache_coverage": cache_coverage_value(
            cache_confidence,
            confidence_threshold=float(config["confidence_threshold"]),
            model_logits=outputs["logits"],
            update_mode=cache_update_mode,
            base_confidence_threshold=base_confidence_threshold,
            adaptive_power=adaptive_power,
        ),
        "llm_parse_rate": float((llm_logits.sum(dim=-1) > 0).float().mean().item()),
        **metrics_for_logits(final_logits, labels),
    }


def evaluate_incontext_fixed(
    outputs: dict,
    llm_probs: torch.Tensor,
    llm_confidence: torch.Tensor,
    coverage: torch.Tensor,
    beta_vector: torch.Tensor,
    confidence_threshold: float,
    fusion_mode: str,
    class_prior: torch.Tensor | None = None,
) -> dict:
    labels = outputs["labels"].long()
    base_logits = outputs["logits"]
    base_probs = torch.softmax(base_logits, dim=-1)
    base_pred = torch.argmax(base_probs, dim=-1)
    available = coverage.float() > 0
    final_logits = apply_offline_llm_update(
        base_logits,
        llm_probs,
        base_pred,
        llm_confidence,
        beta_vector,
        fusion_mode=fusion_mode,
        llm_confidence_threshold=float(confidence_threshold),
        fallback_logits=base_logits,
        base_class_prior=class_prior,
    )
    llm_pred = torch.argmax(llm_probs, dim=-1)
    reliable = available & (llm_confidence >= float(confidence_threshold))
    row = {
        "llm_beta": float(beta_vector.mean().item()),
        "llm_class_beta": [float(value) for value in beta_vector.tolist()],
        "llm_confidence_threshold": float(confidence_threshold),
        "offline_llm_fusion_mode": fusion_mode,
        "llm_parse_rate": float(available.float().mean().item()),
        "llm_mean_confidence": float(llm_confidence[available].mean().item()) if bool(available.any()) else 0.0,
        "llm_base_agreement_rate": float((available & (llm_pred == base_pred)).float().sum().item() / available.float().sum().clamp_min(1.0).item()),
        "incontext_update_fraction": float(reliable.float().mean().item()),
        "uses_tda": False,
    }
    row.update(metrics_for_logits(final_logits, labels))
    return row


def load_released_incontext_bundle(
    args: argparse.Namespace,
    outputs: dict,
    num_classes: int,
) -> dict:
    offline_banks = load_offline_llm_prediction_banks(
        args.timecap_data_root,
        source=args.offline_llm_source,
        incontext_k=args.offline_llm_incontext_k,
    )
    source_names, source_probs, source_available, source_confidence, source_rows = offline_llm_source_probs(
        outputs,
        offline_banks,
        num_classes=num_classes,
    )
    if args.offline_llm_label_confidence < 1.0:
        source_probs = smooth_offline_llm_probs(source_probs, args.offline_llm_label_confidence)
        source_confidence = torch.where(
            source_available,
            torch.max(source_probs, dim=-1).values,
            torch.zeros_like(source_confidence),
        )
    source_beta_vectors = parse_source_beta_vectors(args.offline_llm_source_beta_values, len(source_names))
    if len(source_beta_vectors) > 1:
        raise ValueError(f"--method {args.method} accepts at most one --offline_llm_source_beta_values vector.")
    source_beta = (
        torch.tensor(source_beta_vectors[0], dtype=torch.float32)
        if source_beta_vectors
        else torch.ones(len(source_names), dtype=torch.float32)
    )
    llm_probs, llm_coverage, llm_confidence = aggregate_offline_llm_sources(
        source_probs,
        source_available,
        source_confidence,
        source_beta,
    )

    incontext_rows = []
    llm_pred = torch.argmax(llm_probs, dim=-1)
    for idx, row in enumerate(source_rows):
        incontext_rows.append(
            {
                **row,
                "vote_count": int(source_available[idx].sum().item()),
                "vote_probs": [float(value) for value in llm_probs[idx].tolist()],
                "vote_confidence": float(llm_confidence[idx].item()),
                "llm_pred": int(llm_pred[idx].item()) if float(llm_coverage[idx].item()) > 0 else None,
            }
        )

    class_beta_vectors = parse_class_beta_vectors(args.offline_llm_class_beta_values, num_classes)
    if len(class_beta_vectors) > 1:
        raise ValueError(f"--method {args.method} accepts at most one --offline_llm_class_beta_values vector.")
    if class_beta_vectors:
        beta_vector = torch.tensor(class_beta_vectors[0], dtype=torch.float32)
        scalar_beta_values: list[float] = []
    else:
        scalar_beta_values = [float(require_single_value(parse_floats(args.llm_beta_values), "--llm_beta_values"))]
        beta_vector = torch.full((num_classes,), scalar_beta_values[0], dtype=torch.float32)
    confidence_threshold = float(
        require_single_value(
            parse_floats(args.offline_llm_confidence_threshold_values),
            "--offline_llm_confidence_threshold_values",
        )
    )

    return {
        "offline_banks": offline_banks,
        "llm_probs": llm_probs,
        "llm_coverage": llm_coverage,
        "llm_confidence": llm_confidence,
        "rows": incontext_rows,
        "beta_vector": beta_vector,
        "scalar_beta_values": scalar_beta_values,
        "class_beta_vectors": class_beta_vectors,
        "source_beta_vectors": source_beta_vectors,
        "confidence_threshold": confidence_threshold,
        "summary": {
            "source": args.offline_llm_source,
            "sources": list(offline_banks),
            "loaded_predictions": {source: int(len(bank)) for source, bank in offline_banks.items()},
            "incontext_k": int(args.offline_llm_incontext_k),
            "fusion_mode": args.offline_llm_fusion_mode,
            "label_confidence": float(args.offline_llm_label_confidence),
            "fixed_beta_values": scalar_beta_values,
            "fixed_class_beta_values": class_beta_vectors,
            "fixed_source_beta_values": source_beta_vectors,
            "fixed_confidence_threshold": confidence_threshold,
            "test_coverage": float(llm_coverage.float().mean().item()),
            "test_mean_confidence": float(llm_confidence[llm_coverage > 0].mean().item())
            if bool((llm_coverage > 0).any())
            else 0.0,
        },
    }


def apply_offline_llm_update(
    base_logits: torch.Tensor,
    llm_probs: torch.Tensor,
    tda_pred: torch.Tensor,
    llm_confidence: torch.Tensor,
    beta_vector: torch.Tensor,
    fusion_mode: str,
    llm_confidence_threshold: float,
    cache_pred: torch.Tensor | None = None,
    cache_confidence: torch.Tensor | None = None,
    support_cache_confidence_threshold: float | None = None,
    fallback_logits: torch.Tensor | None = None,
    base_class_prior: torch.Tensor | None = None,
) -> torch.Tensor:
    if torch.all(beta_vector == 0):
        return base_logits
    fallback_logits = base_logits if fallback_logits is None else fallback_logits
    support_cache_confidence_threshold = (
        float(llm_confidence_threshold)
        if support_cache_confidence_threshold is None
        else float(support_cache_confidence_threshold)
    )
    llm_pred = torch.argmax(llm_probs, dim=-1)
    available = llm_probs.sum(dim=-1) > 0
    confidence_mask = llm_confidence >= float(llm_confidence_threshold)
    tda_probs = torch.softmax(base_logits, dim=-1)
    tda_confidence = torch.max(tda_probs, dim=-1).values
    if fusion_mode == "agreement_only":
        mask = available & confidence_mask & (llm_pred == tda_pred)
    elif fusion_mode == "disagreement_only":
        mask = available & confidence_mask & (llm_pred != tda_pred)
    elif fusion_mode == "confidence_gate":
        mask = available & confidence_mask
    elif fusion_mode in {"reliability_weighted_mixture", "support_routed_reliability_mixture"}:
        mask = available & confidence_mask
    elif fusion_mode == "consensus_uncertain_mixture":
        uncertain = tda_confidence <= float(llm_confidence_threshold)
        mask = available & ((llm_pred == tda_pred) | uncertain)
    elif fusion_mode in {"cache_agreement_gate", "tda_or_cache_agreement_gate", "minority_boost_agreement_gate"}:
        if cache_pred is None or cache_confidence is None:
            raise ValueError(f"{fusion_mode} requires raw cache predictions and confidence.")
        cache_support = (llm_pred == cache_pred) & (cache_confidence >= support_cache_confidence_threshold)
        if fusion_mode == "cache_agreement_gate":
            mask = available & confidence_mask & cache_support
        elif fusion_mode == "tda_or_cache_agreement_gate":
            mask = available & confidence_mask & ((llm_pred == tda_pred) | cache_support)
        else:
            if base_class_prior is None:
                raise ValueError(f"{fusion_mode} requires base_class_prior.")
            num_classes = int(llm_probs.shape[-1])
            prior = base_class_prior.to(llm_probs.device).float()
            minority = prior < (1.0 / max(num_classes, 1))
            model_confidence = torch.softmax(fallback_logits, dim=-1).max(dim=-1).values
            low_confidence = model_confidence <= torch.median(model_confidence)
            minority_boost = minority[llm_pred] & low_confidence & (cache_confidence >= support_cache_confidence_threshold)
            mask = available & confidence_mask & ((llm_pred == tda_pred) | cache_support | minority_boost)
    else:
        mask = available
    if fusion_mode in {"cache_agreement_gate", "tda_or_cache_agreement_gate", "minority_boost_agreement_gate"}:
        eps = 1e-8
        fallback_probs = torch.softmax(fallback_logits, dim=-1)
        sample_beta = torch.sum(llm_probs * beta_vector.view(1, -1), dim=-1)
        mix_weight = (sample_beta * llm_confidence).clamp(min=0.0, max=1.0) * mask.float()
        final_probs = (1.0 - mix_weight.unsqueeze(-1)) * fallback_probs + mix_weight.unsqueeze(-1) * llm_probs
        return torch.log(final_probs.clamp_min(eps))
    if fusion_mode in {"reliability_weighted_mixture", "support_routed_reliability_mixture"}:
        eps = 1e-8
        sample_beta = torch.sum(llm_probs * beta_vector.view(1, -1), dim=-1).clamp(min=0.0, max=1.0)
        llm_reliability = llm_confidence.clamp(min=0.0, max=1.0) * mask.float()
        agreement_boost = 0.5 + 0.5 * (llm_pred == tda_pred).float()
        tda_support = (llm_pred == tda_pred).float()
        if cache_pred is not None and cache_confidence is not None:
            cache_reliability = cache_confidence.clamp(min=0.0, max=1.0)
            cache_support = (
                (llm_pred == cache_pred).float()
                * (cache_confidence >= support_cache_confidence_threshold).float()
            )
            support_reliability = torch.maximum(tda_confidence * tda_support, cache_reliability * cache_support)
        else:
            cache_support = torch.zeros_like(tda_support)
            support_reliability = tda_confidence * tda_support
        if fusion_mode == "support_routed_reliability_mixture":
            tda_uncertainty = (1.0 - tda_confidence).clamp(min=0.0, max=1.0)
            llm_margin = (llm_confidence - tda_confidence).clamp(min=0.0, max=1.0)
            if base_class_prior is not None:
                num_classes = int(llm_probs.shape[-1])
                prior = base_class_prior.to(llm_probs.device).float()
                minority_route = (prior < (1.0 / max(num_classes, 1)))[llm_pred].float()
            else:
                minority_route = torch.zeros_like(tda_uncertainty)
            uncertainty_route = (
                tda_uncertainty
                * llm_margin
                * (tda_confidence <= support_cache_confidence_threshold).float()
                * (llm_margin >= 0.15).float()
                * minority_route
            )
            route_reliability = torch.maximum(support_reliability, uncertainty_route)
            route_mask = ((tda_support > 0) | (cache_support > 0) | (uncertainty_route > 0)).float()
            denominator = llm_reliability * route_reliability + tda_confidence + 1e-6
            reliability_gate = (llm_reliability * route_reliability / denominator) * route_mask
        else:
            denominator = llm_reliability + tda_confidence + 1e-6
            reliability_gate = (llm_reliability * agreement_boost + support_reliability) / denominator
        mix_weight = (sample_beta * reliability_gate).clamp(min=0.0, max=1.0) * mask.float()
        final_probs = (1.0 - mix_weight.unsqueeze(-1)) * tda_probs + mix_weight.unsqueeze(-1) * llm_probs
        return torch.log(final_probs.clamp_min(eps))
    if fusion_mode in {"prob_mixture", "adaptive_mixture", "consensus_uncertain_mixture"}:
        eps = 1e-8
        sample_beta = torch.sum(llm_probs * beta_vector.view(1, -1), dim=-1)
        mix_weight = sample_beta * llm_confidence
        if fusion_mode in {"adaptive_mixture", "consensus_uncertain_mixture"}:
            mix_weight = mix_weight * (1.0 - tda_confidence)
        mix_weight = mix_weight.clamp(min=0.0, max=1.0) * mask.float()
        final_probs = (1.0 - mix_weight.unsqueeze(-1)) * tda_probs + mix_weight.unsqueeze(-1) * llm_probs
        return torch.log(final_probs.clamp_min(eps))
    update = llm_probs * beta_vector.view(1, -1)
    return base_logits + update * mask.float().unsqueeze(-1)


def build_meta_reliability_features(
    base_logits: torch.Tensor,
    tda_logits: torch.Tensor,
    cache_confidence: torch.Tensor,
    llm_probs: torch.Tensor,
    llm_confidence: torch.Tensor,
    support_cache_pred: torch.Tensor | None,
    support_cache_confidence: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    base_probs = torch.softmax(base_logits, dim=-1)
    tda_probs = torch.softmax(tda_logits, dim=-1)
    llm_pred = torch.argmax(llm_probs, dim=-1)
    tda_pred = torch.argmax(tda_probs, dim=-1)
    base_confidence = torch.max(base_probs, dim=-1).values
    tda_confidence = torch.max(tda_probs, dim=-1).values
    available = ((llm_probs.sum(dim=-1) > 0) & (llm_confidence > 0)).float()
    entropy_norm = torch.log(torch.tensor(float(base_probs.shape[-1]), dtype=base_probs.dtype, device=base_probs.device)).clamp_min(1e-6)
    base_entropy = -(base_probs * torch.log(base_probs.clamp_min(1e-8))).sum(dim=-1) / entropy_norm
    tda_entropy = -(tda_probs * torch.log(tda_probs.clamp_min(1e-8))).sum(dim=-1) / entropy_norm
    agreement_tda = (llm_pred == tda_pred).float() * available
    margin = (llm_confidence - tda_confidence).clamp(min=-1.0, max=1.0)
    if support_cache_pred is not None and support_cache_confidence is not None:
        agreement_cache = (llm_pred == support_cache_pred).float() * available
        cache_support_confidence = support_cache_confidence.clamp(min=0.0, max=1.0)
    else:
        agreement_cache = torch.zeros_like(available)
        cache_support_confidence = cache_confidence.clamp(min=0.0, max=1.0)
    features = torch.stack(
        [
            torch.ones_like(available),
            available,
            llm_confidence.clamp(min=0.0, max=1.0),
            tda_confidence.clamp(min=0.0, max=1.0),
            base_confidence.clamp(min=0.0, max=1.0),
            cache_confidence.clamp(min=0.0, max=1.0),
            cache_support_confidence,
            agreement_tda,
            agreement_cache,
            margin,
            base_entropy.clamp(min=0.0, max=1.0),
            tda_entropy.clamp(min=0.0, max=1.0),
        ],
        dim=1,
    )
    return features, available.bool()


def train_meta_reliability_gate(
    features: torch.Tensor,
    tda_logits: torch.Tensor,
    llm_probs: torch.Tensor,
    labels: torch.Tensor,
    steps: int,
    lr: float,
    l2: float,
    init_bias: float,
    min_train_available: int,
) -> tuple[torch.Tensor, dict]:
    eps = 1e-8
    labels = labels.long()
    features = features.float()
    tda_probs = torch.softmax(tda_logits, dim=-1).float()
    llm_probs = llm_probs.float()
    weights = torch.zeros(features.shape[1], dtype=torch.float32, requires_grad=True)
    weights.data[0] = float(init_bias)
    train_available = int((features[:, 1] > 0).sum().item())
    steps = max(0, int(steps))
    train_status = "trained"
    if train_available < int(min_train_available):
        train_status = "insufficient_llm_coverage"
        steps = 0
    optimizer = torch.optim.Adam([weights], lr=float(lr))
    if steps > 0:
        for _step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            gate = torch.sigmoid(features @ weights) * features[:, 1].clamp(0.0, 1.0)
            final_probs = (1.0 - gate.unsqueeze(-1)) * tda_probs + gate.unsqueeze(-1) * llm_probs
            loss = F.nll_loss(torch.log(final_probs.clamp_min(eps)), labels)
            if float(l2) > 0.0:
                loss = loss + float(l2) * weights[1:].square().mean()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        gate = torch.sigmoid(features @ weights) * features[:, 1].clamp(0.0, 1.0)
        final_probs = (1.0 - gate.unsqueeze(-1)) * tda_probs + gate.unsqueeze(-1) * llm_probs
        final_logits = torch.log(final_probs.clamp_min(eps))
        stats = {
            "offline_llm_fusion_mode": "meta_reliability_gate",
            "llm_beta": 1.0,
            "meta_gate_steps": steps,
            "meta_gate_lr": float(lr),
            "meta_gate_l2": float(l2),
            "meta_gate_init_bias": float(init_bias),
            "meta_gate_min_train_available": int(min_train_available),
            "meta_gate_train_available": train_available,
            "meta_gate_train_status": train_status,
            "meta_gate_mean": float(gate.mean().item()),
            "meta_gate_min": float(gate.min().item()),
            "meta_gate_max": float(gate.max().item()),
            "meta_gate_weights": [float(value) for value in weights.detach().tolist()],
            **metrics_for_logits(final_logits.detach(), labels.detach()),
        }
    return weights.detach(), stats


def apply_meta_reliability_gate(
    features: torch.Tensor,
    tda_logits: torch.Tensor,
    llm_probs: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    extra: dict | None = None,
) -> dict:
    eps = 1e-8
    with torch.no_grad():
        gate = torch.sigmoid(features.float() @ weights.float()) * features[:, 1].float().clamp(0.0, 1.0)
        tda_probs = torch.softmax(tda_logits, dim=-1)
        final_probs = (1.0 - gate.unsqueeze(-1)) * tda_probs + gate.unsqueeze(-1) * llm_probs
        final_logits = torch.log(final_probs.clamp_min(eps))
        row = {
            "offline_llm_fusion_mode": "meta_reliability_gate",
            "llm_beta": 1.0,
            "meta_gate_mean": float(gate.mean().item()),
            "meta_gate_min": float(gate.min().item()),
            "meta_gate_max": float(gate.max().item()),
            **metrics_for_logits(final_logits.detach(), labels.long().detach()),
        }
        if extra:
            row.update(extra)
        return row


def evaluate_meta_reliability_gate(
    tune_outputs: dict,
    tune_cache: dict,
    eval_outputs: dict,
    eval_cache: dict,
    diagnostic_tune_incontext_probs: torch.Tensor,
    diagnostic_tune_incontext_confidence: torch.Tensor,
    eval_llm_probs: torch.Tensor,
    eval_llm_confidence: torch.Tensor,
    config: dict,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    reliable_gate_cache_mode: str,
    steps: int,
    lr: float,
    l2: float,
    init_bias: float,
    min_train_available: int,
) -> tuple[list[dict], dict, list[dict], dict]:
    def build_parts(outputs: dict, cache: dict, llm_probs: torch.Tensor, llm_confidence: torch.Tensor):
        labels = outputs["labels"].long()
        num_classes = int(outputs["logits"].shape[-1])
        class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
        class_prior = class_prior / class_prior.sum().clamp_min(1.0)
        cache_logit, cache_confidence = cache_logits(
            outputs,
            cache,
            num_classes=num_classes,
            k=int(config["k"]),
            temperature=float(config["temperature"]),
            mode=mode,
            similarity_mode=similarity_mode,
            trend_similarity_weight=trend_similarity_weight,
        )
        tda_logits = apply_cache_update(
            outputs["logits"],
            cache_logit,
            cache_confidence,
            alpha=float(config["alpha"]),
            confidence_threshold=float(config["confidence_threshold"]),
        ) if float(config["alpha"]) != 0.0 else outputs["logits"]
        tda_logits = calibrated_logits(tda_logits, class_prior, float(config.get("prior_tau", 0.0)))
        support_cache_logits, support_cache_confidence = cache_logits(
            outputs,
            cache,
            num_classes=num_classes,
            k=int(config["k"]),
            temperature=float(config["temperature"]),
            mode=reliable_gate_cache_mode,
            similarity_mode=similarity_mode,
            trend_similarity_weight=trend_similarity_weight,
        )
        support_cache_pred = torch.argmax(support_cache_logits, dim=-1)
        features, available = build_meta_reliability_features(
            outputs["logits"],
            tda_logits,
            cache_confidence,
            llm_probs,
            llm_confidence,
            support_cache_pred,
            support_cache_confidence,
        )
        llm_pred = torch.argmax(llm_probs, dim=-1)
        tda_pred = torch.argmax(tda_logits, dim=-1)
        extra = {
            "k": int(config["k"]),
            "alpha": float(config["alpha"]),
            "temperature": float(config["temperature"]),
            "confidence_threshold": float(config["confidence_threshold"]),
            "prior_tau": float(config.get("prior_tau", 0.0)),
            "cache_logit_mode": mode,
            "cache_similarity_mode": similarity_mode,
            "reliable_gate_cache_mode": reliable_gate_cache_mode,
            "cache_coverage": float((cache_confidence >= float(config["confidence_threshold"])).float().mean().item()),
            "llm_parse_rate": float(available.float().mean().item()),
            "llm_mean_confidence": float(llm_confidence[available].mean().item()) if bool(available.any()) else 0.0,
            "tda_mean_confidence": float(torch.softmax(tda_logits, dim=-1).max(dim=-1).values.mean().item()),
            "llm_tda_agreement_rate": float(
                (available & (llm_pred == tda_pred)).float().sum().item()
                / available.float().sum().clamp_min(1.0).item()
            ),
            "llm_cache_agreement_rate": float(
                (available & (llm_pred == support_cache_pred)).float().sum().item()
                / available.float().sum().clamp_min(1.0).item()
            ),
            "reliable_gate_coverage": float(available.float().mean().item()),
        }
        return features, tda_logits, labels, extra

    tune_features, tune_tda_logits, tune_labels, tune_extra = build_parts(
        tune_outputs,
        tune_cache,
        diagnostic_tune_incontext_probs,
        diagnostic_tune_incontext_confidence,
    )
    weights, tune_stats = train_meta_reliability_gate(
        tune_features,
        tune_tda_logits,
        diagnostic_tune_incontext_probs,
        tune_labels,
        steps=steps,
        lr=lr,
        l2=l2,
        init_bias=init_bias,
        min_train_available=min_train_available,
    )
    tune_row = dict(tune_extra)
    tune_row.update(tune_stats)
    eval_features, eval_tda_logits, eval_labels, eval_extra = build_parts(
        eval_outputs,
        eval_cache,
        eval_llm_probs,
        eval_llm_confidence,
    )
    actual_steps = int(tune_stats.get("meta_gate_steps", steps))
    eval_extra.update(
        {
            "meta_gate_steps": actual_steps,
            "meta_gate_lr": float(lr),
            "meta_gate_l2": float(l2),
            "meta_gate_init_bias": float(init_bias),
            "meta_gate_min_train_available": int(min_train_available),
            "meta_gate_train_available": int((tune_features[:, 1] > 0).sum().item()),
            "meta_gate_train_status": str(tune_stats.get("meta_gate_train_status", "trained")),
            "meta_gate_weights": [float(value) for value in weights.tolist()],
        }
    )
    eval_row = apply_meta_reliability_gate(
        eval_features,
        eval_tda_logits,
        eval_llm_probs,
        eval_labels,
        weights,
        extra=eval_extra,
    )
    return [tune_row], tune_row, [eval_row], eval_row


def evaluate_offline_llm_grid(
    outputs: dict,
    cache: dict,
    llm_probs: torch.Tensor,
    llm_confidence: torch.Tensor,
    config: dict,
    scalar_beta_values: list[float],
    class_beta_vectors: list[list[float]],
    confidence_threshold_values: list[float],
    support_cache_confidence_threshold_values: list[float],
    fusion_mode: str,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    selection_metric: str,
    source_names: list[str] | None = None,
    source_probs: torch.Tensor | None = None,
    source_available: torch.Tensor | None = None,
    source_confidence: torch.Tensor | None = None,
    source_beta_vectors: list[list[float]] | None = None,
    precomputed_cache_logit: torch.Tensor | None = None,
    precomputed_cache_confidence: torch.Tensor | None = None,
    reliable_gate_cache_mode: str = "probs",
    offline_llm_fallback_source: str = "tda",
) -> tuple[list[dict], dict]:
    if offline_llm_fallback_source != "tda":
        raise ValueError(
            "offline_llm_fallback_source=base is disabled for true TTA reproduction; "
            "rejected LLM labels must keep the TDA-updated distribution."
        )
    labels = outputs["labels"].long()
    num_classes = int(outputs["logits"].shape[-1])
    class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
    class_prior = class_prior / class_prior.sum().clamp_min(1.0)
    if precomputed_cache_logit is None or precomputed_cache_confidence is None:
        cache_logit, cache_confidence = cache_logits(
            outputs,
            cache,
            num_classes=num_classes,
            k=int(config["k"]),
            temperature=float(config["temperature"]),
            mode=mode,
            similarity_mode=similarity_mode,
            trend_similarity_weight=trend_similarity_weight,
        )
    else:
        cache_logit = precomputed_cache_logit
        cache_confidence = precomputed_cache_confidence
    cache_update_mode = str(config.get("cache_update_mode", "fixed"))
    base_confidence_threshold = float(config.get("base_confidence_threshold", 1.0))
    adaptive_power = float(config.get("adaptive_power", 1.0))
    tda_logits = apply_cache_update(
        outputs["logits"],
        cache_logit,
        cache_confidence,
        alpha=float(config["alpha"]),
        confidence_threshold=float(config["confidence_threshold"]),
        update_mode=cache_update_mode,
        base_confidence_threshold=base_confidence_threshold,
        adaptive_power=adaptive_power,
    ) if float(config["alpha"]) != 0.0 else outputs["logits"]
    tda_logits = calibrated_logits(tda_logits, class_prior, float(config.get("prior_tau", 0.0)))
    tda_pred = torch.argmax(torch.softmax(tda_logits, dim=-1), dim=-1)
    tda_confidence = torch.max(torch.softmax(tda_logits, dim=-1), dim=-1).values
    support_cache_pred = None
    support_cache_confidence = None
    if fusion_mode in {
        "cache_agreement_gate",
        "tda_or_cache_agreement_gate",
        "minority_boost_agreement_gate",
        "reliability_weighted_mixture",
        "support_routed_reliability_mixture",
    }:
        support_cache_logits, support_cache_confidence = cache_logits(
            outputs,
            cache,
            num_classes=num_classes,
            k=int(config["k"]),
            temperature=float(config["temperature"]),
            mode=reliable_gate_cache_mode,
            similarity_mode=similarity_mode,
            trend_similarity_weight=trend_similarity_weight,
        )
        support_cache_pred = torch.argmax(support_cache_logits, dim=-1)

    beta_vectors = []
    if class_beta_vectors:
        beta_vectors.extend(torch.tensor(vector, dtype=torch.float32) for vector in class_beta_vectors)
    else:
        beta_vectors.extend(torch.full((num_classes,), float(beta), dtype=torch.float32) for beta in scalar_beta_values)

    if source_probs is not None:
        if source_available is None or source_confidence is None:
            raise ValueError("source_available and source_confidence are required when source_probs is provided.")
        if source_beta_vectors:
            source_beta_tensors = [torch.tensor(vector, dtype=torch.float32) for vector in source_beta_vectors]
        else:
            source_beta_tensors = [torch.ones(source_probs.shape[1], dtype=torch.float32)]
    else:
        source_beta_tensors = [None]

    rows = []
    support_cache_threshold_grid = (
        support_cache_confidence_threshold_values
        if fusion_mode in {
            "cache_agreement_gate",
            "tda_or_cache_agreement_gate",
            "minority_boost_agreement_gate",
            "reliability_weighted_mixture",
            "support_routed_reliability_mixture",
        }
        else [support_cache_confidence_threshold_values[0]]
    )
    for source_beta in source_beta_tensors:
        if source_beta is None:
            current_probs = llm_probs
            current_confidence = llm_confidence
            current_source_beta = None
        else:
            current_probs, _current_coverage, current_confidence = aggregate_offline_llm_sources(
                source_probs,
                source_available,
                source_confidence,
                source_beta,
            )
            current_source_beta = [float(value) for value in source_beta.tolist()]
        current_pred = torch.argmax(current_probs, dim=-1)
        current_available = current_probs.sum(dim=-1) > 0
        agreement_rate = float(
            (current_available & (current_pred == tda_pred)).float().sum().item()
            / current_available.float().sum().clamp_min(1.0).item()
        )
        current_parse_rate = float(current_available.float().mean().item())
        current_mean_confidence = float(current_confidence[current_available].mean().item()) if bool(current_available.any()) else 0.0
        for beta_vector in beta_vectors:
            for threshold in confidence_threshold_values:
                for support_cache_threshold in support_cache_threshold_grid:
                    fallback_logits = tda_logits
                    final_logits = apply_offline_llm_update(
                        tda_logits,
                        current_probs,
                        tda_pred,
                        current_confidence,
                        beta_vector,
                        fusion_mode=fusion_mode,
                        llm_confidence_threshold=float(threshold),
                        cache_pred=support_cache_pred,
                        cache_confidence=support_cache_confidence,
                        support_cache_confidence_threshold=float(support_cache_threshold),
                        fallback_logits=fallback_logits,
                        base_class_prior=class_prior,
                    )
                    reliable_gate_coverage = None
                    llm_cache_agreement_rate = None
                    if support_cache_pred is not None and support_cache_confidence is not None:
                        cache_support = (current_pred == support_cache_pred) & (
                            support_cache_confidence >= float(support_cache_threshold)
                        )
                        tda_support = current_pred == tda_pred
                        if fusion_mode == "cache_agreement_gate":
                            reliable_mask = current_available & cache_support
                        elif fusion_mode == "tda_or_cache_agreement_gate":
                            reliable_mask = current_available & (tda_support | cache_support)
                        elif fusion_mode == "minority_boost_agreement_gate":
                            minority = class_prior < (1.0 / max(num_classes, 1))
                            model_confidence = torch.softmax(fallback_logits, dim=-1).max(dim=-1).values
                            low_confidence = model_confidence <= torch.median(model_confidence)
                            minority_boost = minority[current_pred] & low_confidence & (
                                support_cache_confidence >= float(support_cache_threshold)
                            )
                            reliable_mask = current_available & (tda_support | cache_support | minority_boost)
                        elif fusion_mode in {"reliability_weighted_mixture", "support_routed_reliability_mixture"}:
                            if fusion_mode == "support_routed_reliability_mixture":
                                tda_uncertainty = (1.0 - tda_confidence).clamp(min=0.0, max=1.0)
                                llm_margin = (current_confidence - tda_confidence).clamp(min=0.0, max=1.0)
                                minority = class_prior < (1.0 / max(num_classes, 1))
                                uncertainty_route = (
                                    tda_uncertainty
                                    * llm_margin
                                    * (tda_confidence <= float(support_cache_threshold)).float()
                                    * (llm_margin >= 0.15).float()
                                    * minority[current_pred].float()
                                )
                                reliable_mask = (
                                    current_available
                                    & (current_confidence >= float(threshold))
                                    & (tda_support | cache_support | (uncertainty_route > 0))
                                )
                            else:
                                reliable_mask = current_available & (current_confidence >= float(threshold))
                        else:
                            reliable_mask = current_available
                        llm_cache_agreement_rate = float(
                            (current_available & (current_pred == support_cache_pred)).float().sum().item()
                            / current_available.float().sum().clamp_min(1.0).item()
                        )
                        reliable_gate_coverage = float(reliable_mask.float().mean().item())
                    row = {
                        "k": int(config["k"]),
                        "alpha": float(config["alpha"]),
                        "temperature": float(config["temperature"]),
                        "confidence_threshold": float(config["confidence_threshold"]),
                        "base_confidence_threshold": base_confidence_threshold,
                        "adaptive_power": adaptive_power,
                        "cache_update_mode": cache_update_mode,
                        "prior_tau": float(config.get("prior_tau", 0.0)),
                        "llm_beta": float(beta_vector.mean().item()),
                        "llm_class_beta": [float(value) for value in beta_vector.tolist()],
                        "llm_source_beta": current_source_beta,
                        "llm_source_names": list(source_names) if source_names is not None else None,
                        "llm_confidence_threshold": float(threshold),
                        "reliable_gate_cache_confidence_threshold": float(support_cache_threshold),
                        "offline_llm_fallback_source": offline_llm_fallback_source,
                        "offline_llm_fusion_mode": fusion_mode,
                        "cache_logit_mode": mode,
                        "cache_similarity_mode": similarity_mode,
                        "reliable_gate_cache_mode": reliable_gate_cache_mode if support_cache_pred is not None else None,
                        "cache_coverage": cache_coverage_value(
                            cache_confidence,
                            confidence_threshold=float(config["confidence_threshold"]),
                            model_logits=outputs["logits"],
                            update_mode=cache_update_mode,
                            base_confidence_threshold=base_confidence_threshold,
                            adaptive_power=adaptive_power,
                        ),
                        "llm_parse_rate": current_parse_rate,
                        "llm_mean_confidence": current_mean_confidence,
                        "tda_mean_confidence": float(tda_confidence.mean().item()),
                        "llm_tda_agreement_rate": agreement_rate,
                        "llm_cache_agreement_rate": llm_cache_agreement_rate,
                        "reliable_gate_coverage": reliable_gate_coverage,
                        **metrics_for_logits(final_logits, labels),
                    }
                    rows.append(row)
    best = max(rows, key=lambda row: metric_sort_key(row, selection_metric))
    return rows, best


def evaluate_offline_llm_tda_grid(
    outputs: dict,
    cache: dict,
    llm_probs: torch.Tensor,
    llm_confidence: torch.Tensor,
    k_values: list[int],
    alpha_values: list[float],
    temperature_values: list[float],
    confidence_threshold_values: list[float],
    base_confidence_threshold_values: list[float],
    adaptive_power_values: list[float],
    update_mode: str,
    prior_tau_values: list[float],
    scalar_beta_values: list[float],
    class_beta_vectors: list[list[float]],
    offline_confidence_threshold_values: list[float],
    support_cache_confidence_threshold_values: list[float],
    fusion_mode: str,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    selection_metric: str,
    source_names: list[str] | None = None,
    source_probs: torch.Tensor | None = None,
    source_available: torch.Tensor | None = None,
    source_confidence: torch.Tensor | None = None,
    source_beta_vectors: list[list[float]] | None = None,
    reliable_gate_cache_mode: str = "probs",
    offline_llm_fallback_source: str = "tda",
) -> tuple[list[dict], dict]:
    rows = []
    cache_logit_cache: dict[tuple[int, float], tuple[torch.Tensor, torch.Tensor]] = {}
    for k in k_values:
        for temperature in temperature_values:
            cache_key = (int(k), float(temperature))
            if cache_key not in cache_logit_cache:
                num_classes = int(outputs["logits"].shape[-1])
                cache_logit_cache[cache_key] = cache_logits(
                    outputs,
                    cache,
                    num_classes=num_classes,
                    k=int(k),
                    temperature=float(temperature),
                    mode=mode,
                    similarity_mode=similarity_mode,
                    trend_similarity_weight=trend_similarity_weight,
                )
            cache_logit, cache_confidence = cache_logit_cache[cache_key]
            for alpha in alpha_values:
                for confidence_threshold in confidence_threshold_values:
                    for base_confidence_threshold in base_confidence_threshold_values:
                        for adaptive_power in adaptive_power_values:
                            for prior_tau in prior_tau_values:
                                config = {
                                    "k": int(k),
                                    "alpha": float(alpha),
                                    "temperature": float(temperature),
                                    "confidence_threshold": float(confidence_threshold),
                                    "base_confidence_threshold": float(base_confidence_threshold),
                                    "adaptive_power": float(adaptive_power),
                                    "cache_update_mode": update_mode,
                                    "prior_tau": float(prior_tau),
                                }
                                config_rows, _config_best = evaluate_offline_llm_grid(
                                    outputs,
                                    cache,
                                    llm_probs,
                                    llm_confidence,
                                    config,
                                    scalar_beta_values,
                                    class_beta_vectors,
                                    offline_confidence_threshold_values,
                                    support_cache_confidence_threshold_values,
                                    fusion_mode,
                                    mode,
                                    similarity_mode,
                                    trend_similarity_weight,
                                    selection_metric,
                                    source_names=source_names,
                                    source_probs=source_probs,
                                    source_available=source_available,
                                    source_confidence=source_confidence,
                                    source_beta_vectors=source_beta_vectors,
                                    precomputed_cache_logit=cache_logit,
                                    precomputed_cache_confidence=cache_confidence,
                                    reliable_gate_cache_mode=reliable_gate_cache_mode,
                                    offline_llm_fallback_source=offline_llm_fallback_source,
                                )
                                rows.extend(config_rows)
    best = select_fusion_tta_row(rows, selection_metric, min_delta=0.0, beta_key="llm_beta")
    return rows, best


class LoRAMultiheadAttention(nn.Module):
    def __init__(
        self,
        base_attn: nn.MultiheadAttention,
        rank: int,
        alpha: float,
        targets: set[str],
    ):
        super().__init__()
        if not getattr(base_attn, "_qkv_same_embed_dim", True):
            raise ValueError("LoRA-TTT wrapper expects q/k/v to share the same embedding dim.")
        self.base_attn = base_attn
        self.targets = set(targets)
        self.rank = int(rank)
        self.scaling = float(alpha) / max(int(rank), 1)
        self.embed_dim = base_attn.embed_dim
        self.kdim = base_attn.kdim
        self.vdim = base_attn.vdim
        self.num_heads = base_attn.num_heads
        self.dropout = base_attn.dropout
        self.batch_first = base_attn.batch_first
        self.head_dim = base_attn.head_dim
        self.bias_k = base_attn.bias_k
        self.bias_v = base_attn.bias_v
        self.add_zero_attn = base_attn.add_zero_attn
        self._qkv_same_embed_dim = base_attn._qkv_same_embed_dim
        self.out_proj = base_attn.out_proj
        for target in ("q", "k", "v", "o"):
            if target in self.targets:
                a = nn.Parameter(torch.empty(self.rank, self.embed_dim))
                b = nn.Parameter(torch.zeros(self.embed_dim, self.rank))
                nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                self.register_parameter(f"{target}_lora_a", a)
                self.register_parameter(f"{target}_lora_b", b)
            else:
                self.register_parameter(f"{target}_lora_a", None)
                self.register_parameter(f"{target}_lora_b", None)

    @property
    def in_proj_weight(self) -> torch.Tensor:
        return self.base_attn.in_proj_weight

    @property
    def in_proj_bias(self) -> torch.Tensor | None:
        return self.base_attn.in_proj_bias

    def merge_masks(self, *args, **kwargs):
        return self.base_attn.merge_masks(*args, **kwargs)

    def _delta_weight(self, target: str, base_weight: torch.Tensor) -> torch.Tensor:
        a = getattr(self, f"{target}_lora_a")
        b = getattr(self, f"{target}_lora_b")
        if a is None or b is None:
            return torch.zeros_like(base_weight)
        return (b @ a).to(dtype=base_weight.dtype) * self.scaling

    def _in_proj_weight_with_lora(self) -> torch.Tensor:
        q_weight, k_weight, v_weight = self.base_attn.in_proj_weight.chunk(3, dim=0)
        q_weight = q_weight + self._delta_weight("q", q_weight)
        k_weight = k_weight + self._delta_weight("k", k_weight)
        v_weight = v_weight + self._delta_weight("v", v_weight)
        return torch.cat([q_weight, k_weight, v_weight], dim=0)

    def _out_proj_weight_with_lora(self) -> torch.Tensor:
        weight = self.base_attn.out_proj.weight
        return weight + self._delta_weight("o", weight)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = True,
        attn_mask: torch.Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        is_batched = query.dim() == 3
        if self.batch_first and is_batched:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)
        attn_output, attn_weights = F.multi_head_attention_forward(
            query=query,
            key=key,
            value=value,
            embed_dim_to_check=self.embed_dim,
            num_heads=self.num_heads,
            in_proj_weight=self._in_proj_weight_with_lora(),
            in_proj_bias=self.base_attn.in_proj_bias,
            bias_k=self.base_attn.bias_k,
            bias_v=self.base_attn.bias_v,
            add_zero_attn=self.base_attn.add_zero_attn,
            dropout_p=self.dropout if self.training else 0.0,
            out_proj_weight=self._out_proj_weight_with_lora(),
            out_proj_bias=self.base_attn.out_proj.bias,
            training=self.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )
        if self.batch_first and is_batched:
            attn_output = attn_output.transpose(0, 1)
        return attn_output, attn_weights


def parse_lora_ttt_targets(value) -> set[str]:
    aliases = {"query": "q", "key": "k", "value": "v", "out": "o", "output": "o"}
    if isinstance(value, str):
        items = parse_strings(value)
    elif isinstance(value, (list, tuple, set)):
        items = [str(item) for item in value]
    else:
        items = parse_strings(str(value))
    targets = set()
    for item in items:
        normalized = aliases.get(item.lower(), item.lower())
        if normalized not in {"q", "k", "v", "o"}:
            raise ValueError(f"Unknown LoRA-TTT target module {item!r}; expected q,k,v,o.")
        targets.add(normalized)
    if not targets:
        raise ValueError("LoRA-TTT needs at least one target projection.")
    return targets


def set_mha_fastpath_enabled(enabled: bool) -> bool | None:
    backend = getattr(torch.backends, "mha", None)
    getter = getattr(backend, "get_fastpath_enabled", None)
    setter = getattr(backend, "set_fastpath_enabled", None)
    if getter is None or setter is None:
        return None
    previous = bool(getter())
    setter(bool(enabled))
    return previous


def freeze_model_parameters(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def wrap_lora_ttt_attention(
    layer: nn.Module,
    rank: int,
    alpha: float,
    targets: set[str],
) -> None:
    if not hasattr(layer, "self_attn"):
        raise ValueError(f"LoRA-TTT expected a TransformerEncoderLayer-like module, got {type(layer)}.")
    if isinstance(layer.self_attn, LoRAMultiheadAttention):
        return
    base_attn = layer.self_attn
    layer.self_attn = LoRAMultiheadAttention(
        base_attn,
        rank=int(rank),
        alpha=float(alpha),
        targets=targets,
    ).to(device=base_attn.in_proj_weight.device, dtype=base_attn.in_proj_weight.dtype)


def lora_ttt_encoder_layer_specs(
    model: MyStructuredModel,
    scope: str,
    last_layers: int,
) -> list[tuple[str, int, nn.Module]]:
    if not hasattr(model, "price_encoder") or not hasattr(model.price_encoder, "layers"):
        raise ValueError("LoRA-TTT expects MyStructuredModel.price_encoder.layers to exist.")
    price_layers = list(model.price_encoder.layers)
    if not price_layers:
        raise ValueError("LoRA-TTT found no time-series encoder layers.")
    if scope == "price_encoder":
        start = max(0, len(price_layers) - max(int(last_layers), 1))
        return [("price_encoder", layer_idx, price_layers[layer_idx]) for layer_idx in range(start, len(price_layers))]

    if scope != "all_attention":
        raise ValueError(f"Unknown LoRA-TTT scope {scope!r}.")

    specs: list[tuple[str, int, nn.Module]] = [
        ("price_encoder", layer_idx, layer)
        for layer_idx, layer in enumerate(price_layers)
    ]
    if getattr(model, "evidence_mode", "none") != "none" and hasattr(model, "evidence_encoder"):
        specs.extend(
            ("evidence_encoder", layer_idx, layer)
            for layer_idx, layer in enumerate(getattr(model.evidence_encoder, "layers", []))
        )
    if getattr(model, "modality_token_encoder", None) is not None:
        specs.extend(
            ("modality_token_encoder", layer_idx, layer)
            for layer_idx, layer in enumerate(getattr(model.modality_token_encoder, "layers", []))
        )
    if not specs:
        raise ValueError("LoRA-TTT all_attention scope found no active attention layers.")
    return specs


def inject_lora_ttt_adapters(
    model: MyStructuredModel,
    rank: int,
    alpha: float,
    last_layers: int,
    targets: set[str],
    scope: str = "price_encoder",
) -> dict:
    if int(rank) <= 0:
        raise ValueError(f"LoRA rank must be positive, got {rank}")
    specs = lora_ttt_encoder_layer_specs(model, str(scope), int(last_layers))
    wrapped = []
    for encoder_name, layer_idx, layer in specs:
        wrap_lora_ttt_attention(layer, int(rank), float(alpha), targets)
        wrapped.append(
            {
                "encoder": encoder_name,
                "layer_index": int(layer_idx),
                "name": f"{encoder_name}.layers.{int(layer_idx)}.self_attn",
            }
        )
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return {
        "lora_scope": str(scope),
        "wrapped_layer_indices": [
            int(item["layer_index"])
            for item in wrapped
            if item["encoder"] == "price_encoder"
        ],
        "wrapped_layer_names": [str(item["name"]) for item in wrapped],
        "wrapped_layers": wrapped,
        "num_wrapped_layers": int(len(wrapped)),
        "trainable_parameters": int(sum(parameter.numel() for parameter in params)),
    }


def lora_ttt_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [
        parameter
        for name, parameter in model.named_parameters()
        if "lora_" in name and parameter.requires_grad
    ]


def lora_parameter_abs_mean(model: nn.Module) -> float:
    values = [parameter.detach().abs().mean() for parameter in lora_ttt_parameters(model)]
    if not values:
        return 0.0
    return float(torch.stack(values).mean().item())


def make_price_token_mask(
    model: MyStructuredModel,
    x_price: torch.Tensor,
    mask_ratio: float,
) -> torch.Tensor:
    token_count = int(model.price_token_targets(x_price).shape[1])
    ratio = min(max(float(mask_ratio), 0.0), 1.0)
    mask = torch.rand(x_price.shape[0], token_count, device=x_price.device) < ratio
    if token_count > 0:
        missing = ~mask.any(dim=1)
        if bool(missing.any()):
            indices = torch.randint(0, token_count, (int(missing.sum().item()),), device=x_price.device)
            mask[missing, indices] = True
    return mask


def repeat_ttt_side_inputs(
    evidence: dict[str, torch.Tensor],
    events: dict[str, torch.Tensor],
    repeats: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    repeated_evidence = {
        key: value.repeat((repeats,) + (1,) * (value.dim() - 1))
        for key, value in evidence.items()
    }
    repeated_events = {
        key: value.repeat((repeats,) + (1,) * (value.dim() - 1))
        for key, value in events.items()
    }
    return repeated_evidence, repeated_events


def select_lora_ttt_confident_views(
    view_logits: torch.Tensor,
    confident_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    num_views, batch_size, _num_classes = view_logits.shape
    fraction = min(max(float(confident_fraction), 0.0), 1.0)
    keep_n = max(1, int(round(num_views * fraction))) if fraction > 0.0 else 1
    keep_n = min(keep_n, num_views)
    entropies = entropy_from_logits(view_logits)
    selected = torch.topk(-entropies.detach(), k=keep_n, dim=0).indices
    batch_index = torch.arange(batch_size, device=view_logits.device).unsqueeze(0).expand_as(selected)
    selected_logits = view_logits[selected, batch_index, :]
    return selected, selected_logits, keep_n


def lora_ttt_marginal_entropy_loss(selected_logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(selected_logits, dim=-1).mean(dim=0)
    return -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()


def gather_lora_ttt_views(views: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    batch_index = torch.arange(views.shape[1], device=views.device).unsqueeze(0).expand_as(selected)
    return views[selected, batch_index, :]


def lora_ttt_reconstruction_loss(
    model: MyStructuredModel,
    selected_views: torch.Tensor,
    mask_ratio: float,
    target: str,
) -> torch.Tensor:
    flat_views = selected_views.reshape(-1, selected_views.shape[-2], selected_views.shape[-1])
    mask = make_price_token_mask(model, flat_views, mask_ratio)
    if str(target) == "token":
        return model.masked_price_token_reconstruction(flat_views, mask)["loss"]
    with torch.no_grad():
        clean_price = model.encode_price(flat_views)
    masked_price = model.encode_price(flat_views, price_mask=mask)
    return F.mse_loss(
        F.normalize(masked_price, dim=-1),
        F.normalize(clean_price.detach(), dim=-1),
    )


def slice_ttt_batch(batch, index: int):
    x_price, evidence, events, labels = batch
    return (
        x_price[index : index + 1],
        {key: value[index : index + 1] for key, value in evidence.items()},
        {key: value[index : index + 1] for key, value in events.items()},
        labels[index : index + 1],
    )


def lora_ttt_loss_for_batch(
    model: MyStructuredModel,
    x_price: torch.Tensor,
    evidence: dict[str, torch.Tensor],
    events: dict[str, torch.Tensor],
    config: dict,
    args: argparse.Namespace,
    static_base_context: dict | None = None,
    sample_ids: list[str] | None = None,
) -> tuple[torch.Tensor, dict]:
    loss_name = str(config.get("loss", "combined"))
    mem_weight = float(config.get("mem_weight", 1.0))
    reconstruction_weight = float(config.get("reconstruction_weight", 1.0))
    num_views = max(1, int(config.get("num_views", 1)))
    confident_fraction = float(config.get("confident_fraction", 0.1))
    total_loss = torch.zeros((), device=x_price.device)
    mem_loss = torch.zeros((), device=x_price.device)
    reconstruction_loss = torch.zeros((), device=x_price.device)
    selected_views = 0
    total_views = int(num_views * x_price.shape[0])
    needs_views = (
        (loss_name in {"mem", "combined"} and mem_weight != 0.0)
        or (loss_name in {"reconstruction", "combined"} and reconstruction_weight != 0.0)
    )
    if needs_views:
        views = augment_price_batch(
            x_price,
            num_views,
            args.lora_ttt_noise_std,
            args.lora_ttt_scale_std,
            0.0,
        )
        flat_views = views.reshape(num_views * x_price.shape[0], x_price.shape[1], x_price.shape[2])
        flat_evidence, flat_events = repeat_ttt_side_inputs(evidence, events, num_views)
        flat_logits = model(flat_views, flat_evidence, flat_events)
        if static_base_context:
            repeated_ids = (sample_ids or [""] * x_price.shape[0]) * num_views
            flat_logits = apply_static_evidence_context_logits(flat_logits, repeated_ids, static_base_context)
        view_logits = flat_logits.reshape(num_views, x_price.shape[0], -1)
        selected, selected_logits, keep_n = select_lora_ttt_confident_views(view_logits, confident_fraction)
        selected_price_views = gather_lora_ttt_views(views, selected)
        selected_views = int(keep_n * x_price.shape[0])
    else:
        selected_logits = None
        selected_price_views = None
    if loss_name in {"mem", "combined"} and mem_weight != 0.0:
        mem_loss = lora_ttt_marginal_entropy_loss(selected_logits)
        total_loss = total_loss + mem_weight * mem_loss
    if loss_name in {"reconstruction", "combined"} and reconstruction_weight != 0.0:
        reconstruction_loss = lora_ttt_reconstruction_loss(
            model,
            selected_price_views,
            float(config.get("mask_ratio", 0.5)),
            args.lora_ttt_reconstruction_target,
        )
        total_loss = total_loss + reconstruction_weight * reconstruction_loss
    return total_loss, {
        "mem_loss": float(mem_loss.detach().item()),
        "reconstruction_loss": float(reconstruction_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
        "selected_views": selected_views,
        "total_views": total_views,
    }


def lora_ttt_logits_for_episode(
    base_model: MyStructuredModel,
    batch,
    device: torch.device,
    config: dict,
    args: argparse.Namespace,
    static_base_context: dict | None = None,
    sample_ids: list[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    x_price, evidence, events, labels = collate_to_device(batch, device)
    sample_ids = sample_ids or [""] * int(labels.shape[0])
    steps = max(0, int(config.get("steps", 0)))
    lr = float(config.get("lr", 0.0))
    targets = parse_lora_ttt_targets(config.get("target_modules", args.lora_ttt_target_modules))

    lora_model = copy.deepcopy(base_model).to(device)
    lora_model.eval()
    freeze_model_parameters(lora_model)
    adapter_info = inject_lora_ttt_adapters(
        lora_model,
        rank=int(config.get("rank", 16)),
        alpha=float(config.get("lora_alpha", 12.0)),
        last_layers=int(config.get("last_layers", 2)),
        targets=targets,
        scope=str(config.get("lora_scope", args.lora_ttt_scope)),
    )
    parameters = lora_ttt_parameters(lora_model)
    if not parameters or steps == 0 or lr == 0.0 or bool(config.get("base_row", False)):
        with torch.no_grad():
            logits = lora_model(x_price, evidence, events)
            logits = apply_static_evidence_context_logits(logits, sample_ids, static_base_context)
        return logits.detach().cpu(), labels.detach().cpu(), {
            **adapter_info,
            "mean_mem_loss": 0.0,
            "mean_reconstruction_loss": 0.0,
            "mean_total_loss": 0.0,
            "selected_views": 0,
            "total_views": 0,
            "selected_view_fraction": 0.0,
            "mean_abs_lora": 0.0,
        }

    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=float(args.lora_ttt_weight_decay))
    totals = {"mem_loss": [], "reconstruction_loss": [], "total_loss": [], "selected_views": 0, "total_views": 0}
    previous_fastpath = set_mha_fastpath_enabled(False)
    try:
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss, stats = lora_ttt_loss_for_batch(
                lora_model,
                x_price,
                evidence,
                events,
                config,
                args,
                static_base_context=static_base_context,
                sample_ids=sample_ids,
            )
            loss.backward()
            if float(args.lora_ttt_grad_clip) > 0:
                nn.utils.clip_grad_norm_(parameters, float(args.lora_ttt_grad_clip))
            optimizer.step()
            totals["mem_loss"].append(stats["mem_loss"])
            totals["reconstruction_loss"].append(stats["reconstruction_loss"])
            totals["total_loss"].append(stats["total_loss"])
            totals["selected_views"] += int(stats.get("selected_views", 0))
            totals["total_views"] += int(stats.get("total_views", 0))
        with torch.no_grad():
            logits = lora_model(x_price, evidence, events)
            logits = apply_static_evidence_context_logits(logits, sample_ids, static_base_context)
    finally:
        if previous_fastpath is not None:
            set_mha_fastpath_enabled(previous_fastpath)

    return logits.detach().cpu(), labels.detach().cpu(), {
        **adapter_info,
        "mean_mem_loss": float(np.mean(totals["mem_loss"])) if totals["mem_loss"] else 0.0,
        "mean_reconstruction_loss": float(np.mean(totals["reconstruction_loss"])) if totals["reconstruction_loss"] else 0.0,
        "mean_total_loss": float(np.mean(totals["total_loss"])) if totals["total_loss"] else 0.0,
        "selected_views": int(totals["selected_views"]),
        "total_views": int(totals["total_views"]),
        "selected_view_fraction": float(totals["selected_views"] / max(totals["total_views"], 1)),
        "mean_abs_lora": lora_parameter_abs_mean(lora_model),
    }


def lora_ttt_logits_for_batch(
    base_model: MyStructuredModel,
    batch,
    device: torch.device,
    config: dict,
    args: argparse.Namespace,
    static_base_context: dict | None = None,
    sample_ids: list[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if args.lora_ttt_episode == "batch":
        return lora_ttt_logits_for_episode(
            base_model,
            batch,
            device,
            config,
            args,
            static_base_context=static_base_context,
            sample_ids=sample_ids,
        )
    logits, labels, stats_rows = [], [], []
    x_price, evidence, events, batch_labels = batch
    for index in range(int(batch_labels.shape[0])):
        row_logits, row_labels, row_stats = lora_ttt_logits_for_episode(
            base_model,
            slice_ttt_batch((x_price, evidence, events, batch_labels), index),
            device,
            config,
            args,
            static_base_context=static_base_context,
            sample_ids=[sample_ids[index]] if sample_ids else None,
        )
        logits.append(row_logits)
        labels.append(row_labels)
        stats_rows.append(row_stats)
    merged = {
        "lora_scope": stats_rows[0].get("lora_scope", args.lora_ttt_scope) if stats_rows else args.lora_ttt_scope,
        "num_wrapped_layers": int(stats_rows[0].get("num_wrapped_layers", 0)) if stats_rows else 0,
        "trainable_parameters": int(stats_rows[0].get("trainable_parameters", 0)) if stats_rows else 0,
        "wrapped_layer_indices": stats_rows[0].get("wrapped_layer_indices", []) if stats_rows else [],
        "wrapped_layer_names": stats_rows[0].get("wrapped_layer_names", []) if stats_rows else [],
        "wrapped_layers": stats_rows[0].get("wrapped_layers", []) if stats_rows else [],
        "mean_mem_loss": float(np.mean([row.get("mean_mem_loss", 0.0) for row in stats_rows])) if stats_rows else 0.0,
        "mean_reconstruction_loss": float(np.mean([row.get("mean_reconstruction_loss", 0.0) for row in stats_rows])) if stats_rows else 0.0,
        "mean_total_loss": float(np.mean([row.get("mean_total_loss", 0.0) for row in stats_rows])) if stats_rows else 0.0,
        "selected_views": int(sum(row.get("selected_views", 0) for row in stats_rows)),
        "total_views": int(sum(row.get("total_views", 0) for row in stats_rows)),
        "selected_view_fraction": float(
            sum(row.get("selected_views", 0) for row in stats_rows)
            / max(sum(row.get("total_views", 0) for row in stats_rows), 1)
        ) if stats_rows else 0.0,
        "mean_abs_lora": float(np.mean([row.get("mean_abs_lora", 0.0) for row in stats_rows])) if stats_rows else 0.0,
    }
    return torch.cat(logits, dim=0), torch.cat(labels, dim=0), merged


def evaluate_lora_ttt_config(
    model: MyStructuredModel,
    loader: DataLoader,
    device: torch.device,
    config: dict,
    args: argparse.Namespace,
    max_batches: int | None = None,
    static_base_context: dict | None = None,
) -> dict:
    set_seed(int(config.get("seed", args.seed)))
    if bool(config.get("base_row", False)):
        outputs = collect_outputs(model, loader, device, max_batches)
        outputs = apply_static_evidence_context_outputs(outputs, static_base_context)
        return {
            "base_row": True,
            "steps": 0,
            "lr": 0.0,
            "rank": 0,
            "lora_alpha": 0.0,
            "last_layers": 0,
            "lora_scope": args.lora_ttt_scope,
            "loss": "base",
            "target_modules": [],
            "mem_weight": 0.0,
            "reconstruction_weight": 0.0,
            "mask_ratio": 0.0,
            "num_views": 1,
            "confident_fraction": 0.0,
            "reconstruction_target": args.lora_ttt_reconstruction_target,
            "episode": args.lora_ttt_episode,
            "uses_tda": False,
            "num_wrapped_layers": 0,
            "wrapped_layer_indices": [],
            "wrapped_layer_names": [],
            "wrapped_layers": [],
            "trainable_parameters": 0,
            "mean_mem_loss": 0.0,
            "mean_reconstruction_loss": 0.0,
            "mean_total_loss": 0.0,
            "selected_views": 0,
            "total_views": 0,
            "selected_view_fraction": 0.0,
            "mean_abs_lora": 0.0,
            **metrics_for_logits(outputs["logits"], outputs["labels"].long()),
        }

    logits, labels = [], []
    stat_rows = []
    model.eval()
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        sample_ids = batch_sample_ids(loader, batch_idx, int(batch[3].shape[0]))
        batch_logits, batch_labels, stats = lora_ttt_logits_for_batch(
            model,
            batch,
            device,
            config,
            args,
            static_base_context=static_base_context,
            sample_ids=sample_ids,
        )
        logits.append(batch_logits)
        labels.append(batch_labels)
        stat_rows.append(stats)
    if not logits:
        raise RuntimeError("No batches evaluated for LoRA-TTT.")
    all_logits = torch.cat(logits, dim=0)
    all_labels = torch.cat(labels, dim=0)
    targets = sorted(parse_lora_ttt_targets(config.get("target_modules", args.lora_ttt_target_modules)))
    return {
        "base_row": False,
        "steps": int(config.get("steps", 1)),
        "lr": float(config.get("lr", 1e-3)),
        "rank": int(config.get("rank", 16)),
        "lora_alpha": float(config.get("lora_alpha", 12.0)),
        "last_layers": int(config.get("last_layers", 2)),
        "lora_scope": str(config.get("lora_scope", args.lora_ttt_scope)),
        "loss": str(config.get("loss", "combined")),
        "target_modules": targets,
        "mem_weight": float(config.get("mem_weight", 1.0)),
        "reconstruction_weight": float(config.get("reconstruction_weight", 1.0)),
        "mask_ratio": float(config.get("mask_ratio", 0.5)),
        "num_views": int(config.get("num_views", 1)),
        "confident_fraction": float(config.get("confident_fraction", 0.1)),
        "reconstruction_target": args.lora_ttt_reconstruction_target,
        "episode": args.lora_ttt_episode,
        "uses_tda": False,
        "num_wrapped_layers": int(stat_rows[0].get("num_wrapped_layers", 0)) if stat_rows else 0,
        "wrapped_layer_indices": stat_rows[0].get("wrapped_layer_indices", []) if stat_rows else [],
        "wrapped_layer_names": stat_rows[0].get("wrapped_layer_names", []) if stat_rows else [],
        "wrapped_layers": stat_rows[0].get("wrapped_layers", []) if stat_rows else [],
        "trainable_parameters": int(stat_rows[0].get("trainable_parameters", 0)) if stat_rows else 0,
        "mean_mem_loss": float(np.mean([row.get("mean_mem_loss", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_reconstruction_loss": float(np.mean([row.get("mean_reconstruction_loss", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_total_loss": float(np.mean([row.get("mean_total_loss", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_abs_lora": float(np.mean([row.get("mean_abs_lora", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "selected_views": int(sum(row.get("selected_views", 0) for row in stat_rows)),
        "total_views": int(sum(row.get("total_views", 0) for row in stat_rows)),
        "selected_view_fraction": float(
            sum(row.get("selected_views", 0) for row in stat_rows)
            / max(sum(row.get("total_views", 0) for row in stat_rows), 1)
        ) if stat_rows else 0.0,
        **metrics_for_logits(all_logits, all_labels),
    }


def select_lora_ttt_row(rows: list[dict], selection_metric: str, min_delta: float = 0.0) -> dict:
    return select_true_tta_row(
        rows,
        selection_metric,
        lambda row: bool(row.get("base_row", False)),
        has_tta_effect=lambda row: (
            row_float(row, "steps") > 0.0
            and row_float(row, "lr") > 0.0
            and row_float(row, "trainable_parameters") > 0.0
            and row_float(row, "mean_abs_lora") > 0.0
        ),
        min_delta=min_delta,
        no_candidate_message=(
            "LoRA-TTT grid contains no effective adaptation rows. Use positive steps/lr "
            "and LoRA parameters that receive a non-zero update."
        ),
    )


def evaluate_lora_ttt_grid(
    model: MyStructuredModel,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    max_batches: int | None = None,
    static_base_context: dict | None = None,
) -> tuple[list[dict], dict]:
    rows = [
        evaluate_lora_ttt_config(
            model,
            loader,
            device,
            {"base_row": True},
            args,
            max_batches=max_batches,
            static_base_context=static_base_context,
        )
    ]
    loss_values = parse_strings(args.lora_ttt_loss_values, valid={"mem", "reconstruction", "combined"})
    for steps in parse_ints(args.lora_ttt_steps_values):
        for lr in parse_floats(args.lora_ttt_lr_values):
            for rank in parse_ints(args.lora_ttt_rank_values):
                for alpha in parse_floats(args.lora_ttt_alpha_values):
                    for last_layers in parse_ints(args.lora_ttt_last_layers_values):
                        for loss_name in loss_values:
                            for mem_weight in parse_floats(args.lora_ttt_mem_weight_values):
                                for reconstruction_weight in parse_floats(args.lora_ttt_reconstruction_weight_values):
                                    for mask_ratio in parse_floats(args.lora_ttt_mask_ratio_values):
                                        for num_views in parse_ints(args.lora_ttt_num_views_values):
                                            for confident_fraction in parse_floats(args.lora_ttt_confident_fraction_values):
                                                if loss_name == "mem" and float(mem_weight) == 0.0:
                                                    continue
                                                if loss_name == "reconstruction" and float(reconstruction_weight) == 0.0:
                                                    continue
                                                rows.append(
                                                    evaluate_lora_ttt_config(
                                                        model,
                                                        loader,
                                                        device,
                                                        {
                                                            "steps": int(steps),
                                                            "lr": float(lr),
                                                            "rank": int(rank),
                                                            "lora_alpha": float(alpha),
                                                            "last_layers": int(last_layers),
                                                            "lora_scope": args.lora_ttt_scope,
                                                            "loss": str(loss_name),
                                                            "target_modules": args.lora_ttt_target_modules,
                                                            "mem_weight": float(mem_weight),
                                                            "reconstruction_weight": float(reconstruction_weight),
                                                            "mask_ratio": float(mask_ratio),
                                                            "num_views": int(num_views),
                                                            "confident_fraction": float(confident_fraction),
                                                        },
                                                        args,
                                                        max_batches=max_batches,
                                                        static_base_context=static_base_context,
                                                    )
                                                )
    best = select_lora_ttt_row(rows, args.selection_metric, min_delta=args.selection_min_delta)
    return rows, best


class TimeCAPOODDetector(nn.Module):
    def __init__(self, input_dim: int, num_outputs: int = 2):
        super().__init__()
        self.fc = nn.Linear(int(input_dim), int(num_outputs))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.fc(features)


def ntta_trainable_parameter_count(module: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad))


def ntta_push_queue(queue: list[float], values: torch.Tensor, queue_length: int) -> list[float]:
    queue.extend(float(value) for value in values.detach().float().cpu().view(-1).tolist())
    keep = max(1, int(queue_length))
    if len(queue) > keep:
        del queue[: len(queue) - keep]
    return queue


def compute_os_variance(scores: np.ndarray, threshold: float) -> float:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size < 2:
        return float("inf")
    id_values = values[values <= float(threshold)]
    ood_values = values[values > float(threshold)]
    if id_values.size == 0 or ood_values.size == 0:
        return float("inf")
    id_weight = float(id_values.size / values.size)
    ood_weight = float(ood_values.size / values.size)
    return float(id_weight * np.var(id_values) + ood_weight * np.var(ood_values))


def ntta_threshold_from_queue(queue: list[float], threshold_type: str, fixed_threshold: float) -> float:
    if str(threshold_type) == "fixed":
        return float(fixed_threshold)
    scores = np.asarray(queue, dtype=np.float64)
    best_threshold = float(fixed_threshold)
    best_score = float("inf")
    for threshold in np.arange(0.0, 1.0, 0.01):
        variance = compute_os_variance(scores, float(threshold))
        if variance < best_score:
            best_score = variance
            best_threshold = float(threshold)
    if not math.isfinite(best_score):
        return float(fixed_threshold)
    return best_threshold


def ntta_base_ood_scores(logits: torch.Tensor) -> torch.Tensor:
    max_prob = torch.softmax(logits, dim=-1).max(dim=-1).values
    return 1.0 - max_prob


def ntta_noisy_embeddings(
    model: MyStructuredModel,
    x_price: torch.Tensor,
    evidence: dict[str, torch.Tensor],
    events: dict[str, torch.Tensor],
    num_noisy_views: int,
    noise_std: float,
) -> torch.Tensor:
    views = max(0, int(num_noisy_views))
    if views == 0:
        return x_price.new_zeros((0, 0))
    noisy_price = [
        x_price + torch.randn_like(x_price) * float(noise_std)
        for _ in range(views)
    ]
    flat_price = torch.cat(noisy_price, dim=0)
    flat_evidence, flat_events = repeat_ttt_side_inputs(evidence, events, views)
    with torch.no_grad():
        _logits, embedding, _gate, _raw, _labels = encode_batch_with_modalities(
            model,
            flat_price,
            flat_evidence,
            flat_events,
        )
    return embedding.detach()


def ntta_apply_fusion(
    base_logits: torch.Tensor,
    final_ood_mask: torch.Tensor,
    class_prior: torch.Tensor,
    fusion: str,
    smoothing_strength: float,
) -> torch.Tensor:
    base_probs = torch.softmax(base_logits, dim=-1)
    if str(fusion) == "none":
        return base_probs
    if str(fusion) != "confidence_smoothing":
        raise ValueError(f"Unknown NTTA fusion mode {fusion!r}.")
    strength = min(max(float(smoothing_strength), 0.0), 1.0)
    prior = class_prior.to(base_probs.device).float()
    prior = prior / prior.sum().clamp_min(1e-8)
    smoothed = (1.0 - strength) * base_probs + strength * prior.view(1, -1)
    return torch.where(final_ood_mask.view(-1, 1), smoothed, base_probs)


def ntta_base_row(
    model: MyStructuredModel,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    max_batches: int | None = None,
    static_base_context: dict | None = None,
) -> dict:
    freeze_model_parameters(model)
    outputs = collect_outputs(model, loader, device, max_batches)
    outputs = apply_static_evidence_context_outputs(outputs, static_base_context)
    feature_dim = int(outputs["embeddings"].shape[-1])
    base_scores = ntta_base_ood_scores(outputs["logits"].float())
    threshold = ntta_threshold_from_queue(
        [float(value) for value in base_scores.view(-1).tolist()],
        args.ntta_threshold_type,
        float(parse_floats(args.ntta_fixed_threshold_values)[0]),
    )
    base_ood_mask = base_scores > float(threshold)
    row = {
        "base_row": True,
        "feature_source": args.ntta_feature_source,
        "threshold_type": args.ntta_threshold_type,
        "fixed_threshold": float(parse_floats(args.ntta_fixed_threshold_values)[0]),
        "queue_length": int(parse_ints(args.ntta_queue_length_values)[0]),
        "warmup_queue_steps": int(parse_ints(args.ntta_warmup_queue_steps_values)[0]),
        "detector_lr": 0.0,
        "detector_weight_decay": float(args.ntta_detector_weight_decay),
        "noise_std": 0.0,
        "num_noisy_views": 0,
        "fusion": "base",
        "smoothing_strength": 0.0,
        "uses_tda": False,
        "feature_dim": feature_dim,
        "detector_trainable_parameters": 0,
        "expected_detector_trainable_parameters": int(feature_dim * 2 + 2),
        "detector_trainable_parameter_match": False,
        "base_model_trainable_parameters_after_freeze": ntta_trainable_parameter_count(model),
        "base_model_requires_grad_false": all(not parameter.requires_grad for parameter in model.parameters()),
        "detector_update_count": 0,
        "synthetic_noisy_count": 0,
        "base_ood_rate": float(base_ood_mask.float().mean().item()),
        "ood_rate": float(base_ood_mask.float().mean().item()),
        "detector_id_rate": 0.0,
        "detector_argmax_id_rate": 0.0,
        "threshold": float(threshold),
        "mean_threshold": float(threshold),
        "last_threshold": float(threshold),
        "mean_base_threshold": float(threshold),
        "last_base_threshold": float(threshold),
        "mean_base_ood_score": float(base_scores.mean().item()),
        "mean_detector_ood_score": 0.0,
        "mean_detector_id_confidence": 0.0,
        "mean_detector_loss": 0.0,
        "used_detector_fraction": 0.0,
    }
    row.update(metrics_for_logits(outputs["logits"].float(), outputs["labels"].long()))
    return row


def evaluate_noisy_tta_config(
    model: MyStructuredModel,
    loader: DataLoader,
    device: torch.device,
    config: dict,
    args: argparse.Namespace,
    class_prior: torch.Tensor,
    max_batches: int | None = None,
    static_base_context: dict | None = None,
) -> dict:
    set_seed(int(config.get("seed", args.seed)))
    freeze_model_parameters(model)
    model.eval()
    if bool(config.get("base_row", False)):
        return ntta_base_row(
            model,
            loader,
            device,
            args,
            max_batches=max_batches,
            static_base_context=static_base_context,
        )

    threshold_type = str(config.get("threshold_type", args.ntta_threshold_type))
    fixed_threshold = float(config.get("fixed_threshold", 0.5))
    queue_length = max(1, int(config.get("queue_length", 512)))
    warmup_queue_steps = max(0, int(config.get("warmup_queue_steps", 1)))
    detector_lr = float(config.get("detector_lr", 1e-3))
    noise_std = float(config.get("noise_std", 0.5))
    num_noisy_views = max(0, int(config.get("num_noisy_views", 1)))
    fusion = str(config.get("fusion", "none"))
    smoothing_strength = float(config.get("smoothing_strength", 1.0))

    detector = None
    optimizer = None
    feature_dim = 0
    detector_trainable = 0
    expected_trainable = 0
    base_score_queue: list[float] = []
    detector_score_queue: list[float] = []
    logits_rows, probs_rows, labels_rows = [], [], []
    base_ood_masks, detector_ood_masks, final_ood_masks, detector_used_masks = [], [], [], []
    base_scores_all, detector_scores_all, detector_id_conf_all = [], [], []
    base_thresholds, detector_thresholds, detector_losses = [], [], []
    detector_argmax_id_masks = []
    update_count = 0
    synthetic_noisy_count = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x_price, evidence, events, labels = collate_to_device(batch, device)
        with torch.no_grad():
            base_logits, embedding, _gate_info, _raw_segments, _modality_labels = encode_batch_with_modalities(
                model,
                x_price,
                evidence,
                events,
            )
            sample_ids = batch_sample_ids(loader, batch_idx, int(labels.shape[0]))
            base_logits = apply_static_evidence_context_logits(base_logits, sample_ids, static_base_context)
        if str(config.get("feature_source", args.ntta_feature_source)) != "fused":
            raise ValueError("This NTTA implementation currently supports only fused embeddings.")
        if detector is None:
            feature_dim = int(embedding.shape[-1])
            detector = TimeCAPOODDetector(feature_dim, 2).to(device)
            detector_trainable = ntta_trainable_parameter_count(detector)
            expected_trainable = int(feature_dim * 2 + 2)
            optimizer = torch.optim.AdamW(
                detector.parameters(),
                lr=detector_lr,
                weight_decay=float(args.ntta_detector_weight_decay),
            )

        base_ood_score = ntta_base_ood_scores(base_logits)
        ntta_push_queue(base_score_queue, base_ood_score, queue_length)
        base_threshold = ntta_threshold_from_queue(base_score_queue, threshold_type, fixed_threshold)
        base_ood_mask = base_ood_score > float(base_threshold)
        pseudo_labels = torch.where(
            base_ood_mask,
            torch.zeros(base_ood_mask.shape[0], device=device, dtype=torch.long),
            torch.ones(base_ood_mask.shape[0], device=device, dtype=torch.long),
        )

        train_features = [embedding.detach()]
        train_labels = [pseudo_labels.detach()]
        if num_noisy_views > 0:
            noisy_embedding = ntta_noisy_embeddings(
                model,
                x_price,
                evidence,
                events,
                num_noisy_views=num_noisy_views,
                noise_std=noise_std,
            )
            train_features.append(noisy_embedding)
            train_labels.append(torch.zeros(noisy_embedding.shape[0], device=device, dtype=torch.long))
            synthetic_noisy_count += int(noisy_embedding.shape[0])
        detector_input = torch.cat(train_features, dim=0)
        detector_target = torch.cat(train_labels, dim=0)

        detector.train()
        optimizer.zero_grad(set_to_none=True)
        detector_logits_train = detector(detector_input)
        detector_loss = F.cross_entropy(detector_logits_train, detector_target)
        detector_loss.backward()
        optimizer.step()
        update_count += 1

        detector.eval()
        with torch.no_grad():
            detector_logits = detector(embedding.detach())
            detector_probs = torch.softmax(detector_logits, dim=-1)
            detector_ood_score = detector_probs[:, 0]
            detector_id_confidence = detector_probs[:, 1]
        ntta_push_queue(detector_score_queue, detector_ood_score, queue_length)
        detector_threshold = ntta_threshold_from_queue(detector_score_queue, threshold_type, fixed_threshold)
        detector_ood_mask = detector_ood_score > float(detector_threshold)
        use_detector = update_count > warmup_queue_steps
        final_ood_mask = detector_ood_mask if use_detector else base_ood_mask
        used_detector_mask = torch.full_like(base_ood_mask, bool(use_detector), dtype=torch.bool)
        final_probs = ntta_apply_fusion(
            base_logits,
            final_ood_mask,
            class_prior,
            fusion=fusion,
            smoothing_strength=smoothing_strength,
        )

        logits_rows.append(base_logits.detach().cpu())
        probs_rows.append(final_probs.detach().cpu())
        labels_rows.append(labels.detach().cpu())
        base_ood_masks.append(base_ood_mask.detach().cpu())
        detector_ood_masks.append(detector_ood_mask.detach().cpu())
        final_ood_masks.append(final_ood_mask.detach().cpu())
        detector_used_masks.append(used_detector_mask.detach().cpu())
        base_scores_all.append(base_ood_score.detach().cpu())
        detector_scores_all.append(detector_ood_score.detach().cpu())
        detector_id_conf_all.append(detector_id_confidence.detach().cpu())
        detector_argmax_id_masks.append((detector_probs[:, 1] >= detector_probs[:, 0]).detach().cpu())
        base_thresholds.append(float(base_threshold))
        detector_thresholds.append(float(detector_threshold))
        detector_losses.append(float(detector_loss.detach().item()))

    if not probs_rows:
        raise RuntimeError("No batches evaluated for Noisy TTA.")

    all_base_logits = torch.cat(logits_rows, dim=0)
    all_probs = torch.cat(probs_rows, dim=0)
    all_labels = torch.cat(labels_rows, dim=0).long()
    all_base_ood = torch.cat(base_ood_masks, dim=0).float()
    all_detector_ood = torch.cat(detector_ood_masks, dim=0).float()
    all_final_ood = torch.cat(final_ood_masks, dim=0).float()
    all_used_detector = torch.cat(detector_used_masks, dim=0).float()
    all_base_scores = torch.cat(base_scores_all, dim=0).float()
    all_detector_scores = torch.cat(detector_scores_all, dim=0).float()
    all_detector_id_conf = torch.cat(detector_id_conf_all, dim=0).float()
    all_detector_argmax_id = torch.cat(detector_argmax_id_masks, dim=0).float()
    row = {
        "base_row": False,
        "feature_source": str(config.get("feature_source", args.ntta_feature_source)),
        "threshold_type": threshold_type,
        "fixed_threshold": fixed_threshold,
        "queue_length": queue_length,
        "warmup_queue_steps": warmup_queue_steps,
        "detector_lr": detector_lr,
        "detector_weight_decay": float(args.ntta_detector_weight_decay),
        "noise_std": noise_std,
        "num_noisy_views": num_noisy_views,
        "fusion": fusion,
        "smoothing_strength": smoothing_strength,
        "uses_tda": False,
        "feature_dim": int(feature_dim),
        "detector_trainable_parameters": int(detector_trainable),
        "expected_detector_trainable_parameters": int(expected_trainable),
        "detector_trainable_parameter_match": bool(detector_trainable == expected_trainable),
        "base_model_trainable_parameters_after_freeze": ntta_trainable_parameter_count(model),
        "base_model_requires_grad_false": all(not parameter.requires_grad for parameter in model.parameters()),
        "detector_update_count": int(update_count),
        "synthetic_noisy_count": int(synthetic_noisy_count),
        "base_ood_rate": float(all_base_ood.mean().item()),
        "ood_rate": float(all_final_ood.mean().item()),
        "detector_id_rate": float((1.0 - all_detector_ood).mean().item()),
        "detector_argmax_id_rate": float(all_detector_argmax_id.mean().item()),
        "threshold": float(detector_thresholds[-1]),
        "mean_threshold": float(np.mean(detector_thresholds)) if detector_thresholds else float("nan"),
        "last_threshold": float(detector_thresholds[-1]),
        "mean_base_threshold": float(np.mean(base_thresholds)) if base_thresholds else float("nan"),
        "last_base_threshold": float(base_thresholds[-1]),
        "mean_base_ood_score": float(all_base_scores.mean().item()),
        "mean_detector_ood_score": float(all_detector_scores.mean().item()),
        "mean_detector_id_confidence": float(all_detector_id_conf.mean().item()),
        "mean_detector_loss": float(np.mean(detector_losses)) if detector_losses else 0.0,
        "used_detector_fraction": float(all_used_detector.mean().item()),
    }
    if fusion == "none":
        row.update(metrics_for_logits(all_base_logits.float(), all_labels))
    else:
        row.update(metrics_for_probs(all_probs.float(), all_labels))
    return row


def select_noisy_tta_row(rows: list[dict], selection_metric: str, min_delta: float = 0.0) -> dict:
    return select_true_tta_row(
        rows,
        selection_metric,
        lambda row: bool(row.get("base_row", False)) or str(row.get("fusion", "")) in {"base", "none"},
        has_tta_effect=lambda row: (
            str(row.get("fusion", "")) == "confidence_smoothing"
            and row_float(row, "smoothing_strength") > 0.0
            and row_float(row, "ood_rate") > 0.0
        ),
        min_delta=min_delta,
        no_candidate_message=(
            "NTTA grid contains no classification-affecting TTA rows. "
            "Use --ntta_fusion_values confidence_smoothing for a real NTTA classification result; "
            "fusion=none is detector-only diagnostics equal to base logits."
        ),
    )


def evaluate_noisy_tta_grid(
    model: MyStructuredModel,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    class_prior: torch.Tensor,
    max_batches: int | None = None,
    static_base_context: dict | None = None,
) -> tuple[list[dict], dict]:
    rows = [
        evaluate_noisy_tta_config(
            model,
            loader,
            device,
            {"base_row": True},
            args,
            class_prior,
            max_batches=max_batches,
            static_base_context=static_base_context,
        )
    ]
    fusion_values = parse_strings(args.ntta_fusion_values, valid={"none", "confidence_smoothing"})
    smoothing_values = parse_floats(args.ntta_smoothing_strength_values)
    queue_length_values = parse_ints(args.ntta_queue_length_values)
    warmup_step_values = parse_ints(args.ntta_warmup_queue_steps_values)
    fixed_threshold_values = parse_floats(args.ntta_fixed_threshold_values)
    detector_lr_values = parse_floats(args.ntta_detector_lr_values)
    noise_std_values = parse_floats(args.ntta_noise_std_values)
    num_noisy_view_values = parse_ints(args.ntta_num_noisy_views_values)
    for queue_length in queue_length_values:
        for warmup_steps in warmup_step_values:
            for fixed_threshold in fixed_threshold_values:
                for detector_lr in detector_lr_values:
                    for noise_std in noise_std_values:
                        for num_noisy_views in num_noisy_view_values:
                            for fusion in fusion_values:
                                for smoothing_strength in smoothing_values:
                                    if fusion == "none" and float(smoothing_strength) != float(smoothing_values[0]):
                                        continue
                                    rows.append(
                                        evaluate_noisy_tta_config(
                                            model,
                                            loader,
                                            device,
                                            {
                                                "feature_source": args.ntta_feature_source,
                                                "threshold_type": args.ntta_threshold_type,
                                                "fixed_threshold": float(fixed_threshold),
                                                "queue_length": int(queue_length),
                                                "warmup_queue_steps": int(warmup_steps),
                                                "detector_lr": float(detector_lr),
                                                "noise_std": float(noise_std),
                                                "num_noisy_views": int(num_noisy_views),
                                                "fusion": str(fusion),
                                                "smoothing_strength": float(smoothing_strength),
                                            },
                                            args,
                                            class_prior,
                                            max_batches=max_batches,
                                            static_base_context=static_base_context,
                                        )
                                    )
    best = select_noisy_tta_row(rows, args.selection_metric, min_delta=args.selection_min_delta)
    return rows, best


class TTRVPolicyAdapter(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int, adapter: str = "linear"):
        super().__init__()
        self.adapter = str(adapter)
        self.num_classes = int(num_classes)
        if self.adapter == "linear":
            self.delta = nn.Linear(int(feature_dim), int(num_classes))
            nn.init.zeros_(self.delta.weight)
            nn.init.zeros_(self.delta.bias)
        elif self.adapter == "logit_bias":
            self.logit_bias = nn.Parameter(torch.zeros(int(num_classes)))
        else:
            raise ValueError(f"Unknown TTRV adapter {adapter!r}.")

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        if self.adapter == "linear":
            return self.delta(embedding)
        return self.logit_bias.view(1, -1).expand(embedding.shape[0], -1)


def ttrv_policy_logits(base_logits: torch.Tensor, embedding: torch.Tensor, adapter: TTRVPolicyAdapter) -> torch.Tensor:
    return base_logits.detach() + adapter(embedding.detach())


def ttrv_sample_actions(
    logits: torch.Tensor,
    num_rollouts: int,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    temp = max(float(temperature), 1e-6)
    log_probs = torch.log_softmax(logits / temp, dim=-1)
    probs = torch.exp(log_probs)
    actions = torch.multinomial(probs, num_samples=max(1, int(num_rollouts)), replacement=True)
    old_action_log_probs = log_probs.gather(1, actions).detach()
    return actions.detach(), old_action_log_probs


def ttrv_rollout_rewards(
    actions: torch.Tensor,
    num_classes: int,
    reward_alpha: float,
    advantage_scope: str,
) -> tuple[torch.Tensor, dict]:
    batch_size, num_rollouts = actions.shape
    one_hot = F.one_hot(actions.long(), num_classes=int(num_classes)).float()
    empirical_probs = one_hot.mean(dim=1)
    freq_reward = empirical_probs.gather(1, actions.long())
    empirical_entropy = -(empirical_probs * torch.log(empirical_probs.clamp_min(1e-8))).sum(dim=-1)
    entropy_reward = -empirical_entropy
    rewards = freq_reward + float(reward_alpha) * entropy_reward.view(-1, 1)
    if str(advantage_scope) == "sample":
        mean = rewards.mean(dim=1, keepdim=True)
        std = rewards.std(dim=1, keepdim=True, unbiased=False)
        advantages = torch.where(std > 1e-8, (rewards - mean) / std.clamp_min(1e-8), torch.zeros_like(rewards))
    elif str(advantage_scope) == "batch":
        flat = rewards.reshape(-1)
        std = flat.std(unbiased=False)
        if float(std.detach().item()) <= 1e-8:
            advantages = torch.zeros_like(rewards)
        else:
            advantages = ((flat - flat.mean()) / std.clamp_min(1e-8)).view_as(rewards)
    else:
        raise ValueError(f"Unknown TTRV advantage scope {advantage_scope!r}.")
    unique_counts = (empirical_probs > 0).sum(dim=-1).float()
    top_freq = empirical_probs.max(dim=-1).values
    return advantages.detach(), {
        "mean_rollout_reward": float(rewards.detach().mean().item()),
        "mean_frequency_reward": float(freq_reward.detach().mean().item()),
        "mean_entropy_reward": float(entropy_reward.detach().mean().item()),
        "mean_empirical_entropy": float(empirical_entropy.detach().mean().item()),
        "mean_unique_responses": float(unique_counts.detach().mean().item()),
        "mean_top_rollout_fraction": float(top_freq.detach().mean().item()),
        "mean_abs_advantage": float(advantages.detach().abs().mean().item()),
    }


def ttrv_grpo_loss(
    base_logits: torch.Tensor,
    embedding: torch.Tensor,
    adapter: TTRVPolicyAdapter,
    actions: torch.Tensor,
    old_action_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    temperature: float,
    clip_eps: float,
    kl_beta: float,
) -> tuple[torch.Tensor, dict]:
    temp = max(float(temperature), 1e-6)
    logits = ttrv_policy_logits(base_logits, embedding, adapter)
    log_probs = torch.log_softmax(logits / temp, dim=-1)
    action_log_probs = log_probs.gather(1, actions.long())
    ratio = torch.exp(action_log_probs - old_action_log_probs.detach())
    clipped_ratio = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps))
    surrogate = torch.minimum(ratio * advantages, clipped_ratio * advantages)
    policy_loss = -surrogate.mean()
    with torch.no_grad():
        ref_log_probs = torch.log_softmax(base_logits.detach() / temp, dim=-1)
    probs = torch.exp(log_probs)
    kl = (probs * (log_probs - ref_log_probs)).sum(dim=-1).mean()
    loss = policy_loss + float(kl_beta) * kl
    return loss, {
        "policy_loss": float(policy_loss.detach().item()),
        "kl_loss": float(kl.detach().item()),
        "total_loss": float(loss.detach().item()),
        "mean_ratio": float(ratio.detach().mean().item()),
        "clip_fraction": float(((ratio.detach() < 1.0 - float(clip_eps)) | (ratio.detach() > 1.0 + float(clip_eps))).float().mean().item()),
    }


def ttrv_adapter_abs_mean(adapter: TTRVPolicyAdapter | None) -> float:
    if adapter is None:
        return 0.0
    values = [parameter.detach().abs().mean() for parameter in adapter.parameters()]
    if not values:
        return 0.0
    return float(torch.stack(values).mean().item())


def ttrv_base_row(
    model: MyStructuredModel,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    max_batches: int | None = None,
    static_base_context: dict | None = None,
) -> dict:
    freeze_model_parameters(model)
    outputs = collect_outputs(model, loader, device, max_batches)
    outputs = apply_static_evidence_context_outputs(outputs, static_base_context)
    feature_dim = int(outputs["embeddings"].shape[-1])
    num_classes = int(outputs["logits"].shape[-1])
    row = {
        "base_row": True,
        "adapter": args.ttrv_adapter,
        "steps": 0,
        "lr": 0.0,
        "num_rollouts": 0,
        "sample_temperature": 1.0,
        "reward_alpha": 0.0,
        "kl_beta": 0.0,
        "clip_eps": 0.0,
        "advantage_scope": args.ttrv_advantage_scope,
        "uses_tda": False,
        "feature_dim": feature_dim,
        "num_classes": num_classes,
        "trainable_parameters": 0,
        "expected_trainable_parameters": 0,
        "trainable_parameter_match": True,
        "base_model_trainable_parameters_after_freeze": ntta_trainable_parameter_count(model),
        "base_model_requires_grad_false": all(not parameter.requires_grad for parameter in model.parameters()),
        "policy_update_count": 0,
        "total_rollouts": 0,
        "mean_rollout_reward": 0.0,
        "mean_frequency_reward": 0.0,
        "mean_entropy_reward": 0.0,
        "mean_empirical_entropy": 0.0,
        "mean_unique_responses": 0.0,
        "mean_top_rollout_fraction": 0.0,
        "mean_abs_advantage": 0.0,
        "mean_policy_loss": 0.0,
        "mean_kl_loss": 0.0,
        "mean_total_loss": 0.0,
        "mean_ratio": 1.0,
        "mean_clip_fraction": 0.0,
        "mean_abs_adapter": 0.0,
    }
    row.update(metrics_for_logits(outputs["logits"].float(), outputs["labels"].long()))
    return row


def evaluate_ttrv_config(
    model: MyStructuredModel,
    loader: DataLoader,
    device: torch.device,
    config: dict,
    args: argparse.Namespace,
    max_batches: int | None = None,
    static_base_context: dict | None = None,
) -> dict:
    set_seed(int(config.get("seed", args.seed)))
    freeze_model_parameters(model)
    model.eval()
    if bool(config.get("base_row", False)):
        return ttrv_base_row(
            model,
            loader,
            device,
            args,
            max_batches=max_batches,
            static_base_context=static_base_context,
        )

    steps = max(0, int(config.get("steps", 1)))
    lr = float(config.get("lr", 1e-3))
    num_rollouts = max(1, int(config.get("num_rollouts", 8)))
    sample_temperature = float(config.get("sample_temperature", 1.0))
    reward_alpha = float(config.get("reward_alpha", 0.0))
    kl_beta = float(config.get("kl_beta", 0.01))
    clip_eps = float(config.get("clip_eps", 0.2))
    advantage_scope = str(config.get("advantage_scope", args.ttrv_advantage_scope))
    adapter_name = str(config.get("adapter", args.ttrv_adapter))

    adapter = None
    optimizer = None
    feature_dim = 0
    num_classes = 0
    trainable_parameters = 0
    expected_trainable = 0
    logits_rows, labels_rows = [], []
    stat_rows = []
    policy_update_count = 0
    total_rollouts = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x_price, evidence, events, labels = collate_to_device(batch, device)
        with torch.no_grad():
            base_logits, embedding, _gate_info, _raw_segments, _modality_labels = encode_batch_with_modalities(
                model,
                x_price,
                evidence,
                events,
            )
            sample_ids = batch_sample_ids(loader, batch_idx, int(labels.shape[0]))
            base_logits = apply_static_evidence_context_logits(base_logits, sample_ids, static_base_context)
        embedding = embedding.detach()
        base_logits = base_logits.detach()
        if adapter is None:
            feature_dim = int(embedding.shape[-1])
            num_classes = int(base_logits.shape[-1])
            adapter = TTRVPolicyAdapter(feature_dim, num_classes, adapter=adapter_name).to(device)
            trainable_parameters = ntta_trainable_parameter_count(adapter)
            expected_trainable = (
                int(feature_dim * num_classes + num_classes)
                if adapter_name == "linear"
                else int(num_classes)
            )
            optimizer = torch.optim.AdamW(
                adapter.parameters(),
                lr=lr,
                weight_decay=float(args.ttrv_weight_decay),
            )

        for _ in range(steps):
            with torch.no_grad():
                rollout_logits = ttrv_policy_logits(base_logits, embedding, adapter)
                actions, old_action_log_probs = ttrv_sample_actions(
                    rollout_logits,
                    num_rollouts=num_rollouts,
                    temperature=sample_temperature,
                )
                advantages, reward_stats = ttrv_rollout_rewards(
                    actions,
                    num_classes=num_classes,
                    reward_alpha=reward_alpha,
                    advantage_scope=advantage_scope,
                )
            optimizer.zero_grad(set_to_none=True)
            loss, loss_stats = ttrv_grpo_loss(
                base_logits,
                embedding,
                adapter,
                actions,
                old_action_log_probs,
                advantages,
                temperature=sample_temperature,
                clip_eps=clip_eps,
                kl_beta=kl_beta,
            )
            loss.backward()
            if float(args.ttrv_grad_clip) > 0:
                nn.utils.clip_grad_norm_(adapter.parameters(), float(args.ttrv_grad_clip))
            optimizer.step()
            policy_update_count += 1
            total_rollouts += int(actions.numel())
            stat_rows.append({**reward_stats, **loss_stats})

        with torch.no_grad():
            final_logits = ttrv_policy_logits(base_logits, embedding, adapter)
        logits_rows.append(final_logits.detach().cpu())
        labels_rows.append(labels.detach().cpu())

    if not logits_rows:
        raise RuntimeError("No batches evaluated for TTRV.")
    all_logits = torch.cat(logits_rows, dim=0)
    all_labels = torch.cat(labels_rows, dim=0).long()
    row = {
        "base_row": False,
        "adapter": adapter_name,
        "steps": steps,
        "lr": lr,
        "num_rollouts": num_rollouts,
        "sample_temperature": sample_temperature,
        "reward_alpha": reward_alpha,
        "kl_beta": kl_beta,
        "clip_eps": clip_eps,
        "advantage_scope": advantage_scope,
        "uses_tda": False,
        "feature_dim": int(feature_dim),
        "num_classes": int(num_classes),
        "trainable_parameters": int(trainable_parameters),
        "expected_trainable_parameters": int(expected_trainable),
        "trainable_parameter_match": bool(trainable_parameters == expected_trainable),
        "base_model_trainable_parameters_after_freeze": ntta_trainable_parameter_count(model),
        "base_model_requires_grad_false": all(not parameter.requires_grad for parameter in model.parameters()),
        "policy_update_count": int(policy_update_count),
        "total_rollouts": int(total_rollouts),
        "mean_rollout_reward": float(np.mean([row.get("mean_rollout_reward", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_frequency_reward": float(np.mean([row.get("mean_frequency_reward", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_entropy_reward": float(np.mean([row.get("mean_entropy_reward", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_empirical_entropy": float(np.mean([row.get("mean_empirical_entropy", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_unique_responses": float(np.mean([row.get("mean_unique_responses", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_top_rollout_fraction": float(np.mean([row.get("mean_top_rollout_fraction", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_abs_advantage": float(np.mean([row.get("mean_abs_advantage", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_policy_loss": float(np.mean([row.get("policy_loss", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_kl_loss": float(np.mean([row.get("kl_loss", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_total_loss": float(np.mean([row.get("total_loss", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_ratio": float(np.mean([row.get("mean_ratio", 1.0) for row in stat_rows])) if stat_rows else 1.0,
        "mean_clip_fraction": float(np.mean([row.get("clip_fraction", 0.0) for row in stat_rows])) if stat_rows else 0.0,
        "mean_abs_adapter": ttrv_adapter_abs_mean(adapter),
        **metrics_for_logits(all_logits.float(), all_labels),
    }
    return row


def select_ttrv_row(rows: list[dict], selection_metric: str, min_delta: float = 0.0) -> dict:
    return select_true_tta_row(
        rows,
        selection_metric,
        lambda row: bool(row.get("base_row", False)),
        has_tta_effect=lambda row: (
            row_float(row, "steps") > 0.0
            and row_float(row, "lr") > 0.0
            and row_float(row, "policy_update_count") > 0.0
            and row_float(row, "mean_abs_adapter") > 0.0
        ),
        min_delta=min_delta,
        no_candidate_message=(
            "TTRV grid contains no effective adaptation rows. Use positive steps/lr "
            "and a reward setting that updates the policy adapter."
        ),
    )


def evaluate_ttrv_grid(
    model: MyStructuredModel,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    max_batches: int | None = None,
    static_base_context: dict | None = None,
) -> tuple[list[dict], dict]:
    rows = [
        evaluate_ttrv_config(
            model,
            loader,
            device,
            {"base_row": True},
            args,
            max_batches=max_batches,
            static_base_context=static_base_context,
        )
    ]
    for steps in parse_ints(args.ttrv_steps_values):
        for lr in parse_floats(args.ttrv_lr_values):
            for num_rollouts in parse_ints(args.ttrv_num_rollouts_values):
                for sample_temperature in parse_floats(args.ttrv_sample_temperature_values):
                    for reward_alpha in parse_floats(args.ttrv_reward_alpha_values):
                        for kl_beta in parse_floats(args.ttrv_kl_beta_values):
                            for clip_eps in parse_floats(args.ttrv_clip_eps_values):
                                rows.append(
                                    evaluate_ttrv_config(
                                        model,
                                        loader,
                                        device,
                                        {
                                            "adapter": args.ttrv_adapter,
                                            "steps": int(steps),
                                            "lr": float(lr),
                                            "num_rollouts": int(num_rollouts),
                                            "sample_temperature": float(sample_temperature),
                                            "reward_alpha": float(reward_alpha),
                                            "kl_beta": float(kl_beta),
                                            "clip_eps": float(clip_eps),
                                            "advantage_scope": args.ttrv_advantage_scope,
                                        },
                                        args,
                                        max_batches=max_batches,
                                        static_base_context=static_base_context,
                                    )
                                )
    best = select_ttrv_row(rows, args.selection_metric, min_delta=args.selection_min_delta)
    return rows, best


def tpt_logits_for_batch(
    model: MyStructuredModel,
    batch,
    device: torch.device,
    config: dict,
    args: argparse.Namespace,
    static_base_context: dict | None = None,
    sample_ids: list[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    x_price, evidence, events, labels = collate_to_device(batch, device)
    sample_ids = sample_ids or [""] * int(labels.shape[0])
    num_views = max(1, int(config["num_views"]))
    steps = max(0, int(config["steps"]))
    lr = float(config["lr"])
    confident_fraction = min(max(float(config["confident_fraction"]), 0.0), 1.0)
    adapter = config.get("adapter", args.tpt_adapter)

    with torch.no_grad():
        base_logits, _base_emb, gate_info, base_raw, _labels = encode_batch_with_modalities(model, x_price, evidence, events)
        base_logits = apply_static_evidence_context_logits(base_logits, sample_ids, static_base_context)
    gate_bias = None
    logit_bias = None
    prompt_vectors = None
    params = []
    if adapter in {"gate", "gate_logit"}:
        if gate_info is None or gate_info.get("weights") is None:
            raise ValueError("TPT gate adapter requires a gated model.")
        gate_bias = torch.zeros(gate_info["weights"].shape[1], device=device, requires_grad=True)
        params.append(gate_bias)
    if adapter in {"logit", "gate_logit"}:
        logit_bias = torch.zeros(base_logits.shape[-1], device=device, requires_grad=True)
        params.append(logit_bias)
    if adapter in {"prompt", "prompt_logit", "prompt_gate_logit"}:
        num_modalities = int(base_raw.shape[1])
        segment_dim = int(base_raw.shape[2])
        prompt_vectors = torch.zeros(num_modalities, segment_dim, device=device, requires_grad=True)
        params.append(prompt_vectors)
    if adapter == "prompt_logit" and logit_bias is None:
        logit_bias = torch.zeros(base_logits.shape[-1], device=device, requires_grad=True)
        params.append(logit_bias)
    if adapter == "prompt_gate_logit":
        if gate_bias is None:
            if gate_info is None or gate_info.get("weights") is None:
                raise ValueError("prompt_gate_logit requires a gated model.")
            gate_bias = torch.zeros(gate_info["weights"].shape[1], device=device, requires_grad=True)
            params.append(gate_bias)
        if logit_bias is None:
            logit_bias = torch.zeros(base_logits.shape[-1], device=device, requires_grad=True)
            params.append(logit_bias)
    if not params or steps == 0 or lr == 0:
        return base_logits.detach().cpu(), labels.detach().cpu(), {"selected_views": 0, "total_views": int(labels.numel())}

    optimizer = torch.optim.Adam(params, lr=lr)
    selected_total = 0
    total_views = 0
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        price_views = augment_price_batch(
            x_price,
            num_views,
            args.tpt_noise_std,
            args.tpt_scale_std,
            args.tpt_mask_ratio,
        )
        view_logits = []
        for view_idx in range(num_views):
            logits, _emb, _gate, _raw, _modality_labels = encode_batch_with_modalities(
                model,
                price_views[view_idx],
                evidence,
                events,
                gate_bias=gate_bias,
                logit_bias=logit_bias,
                prompt_vectors=prompt_vectors,
            )
            if static_base_context:
                logits = apply_static_evidence_context_logits(logits, sample_ids, static_base_context)
            view_logits.append(logits)
        stacked = torch.cat(view_logits, dim=0)
        ent = entropy_from_logits(stacked)
        total_views += int(ent.numel())
        keep_n = max(1, int(round(ent.numel() * confident_fraction)))
        selected = torch.topk(-ent, k=keep_n).indices
        selected_total += int(keep_n)
        loss = ent[selected].mean()
        if args.tpt_reg_lambda > 0:
            reg = torch.zeros((), device=device)
            for param in params:
                reg = reg + param.square().mean()
            loss = loss + float(args.tpt_reg_lambda) * reg
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_logits, _emb, _gate, _raw, _modality_labels = encode_batch_with_modalities(
            model,
            x_price,
            evidence,
            events,
            gate_bias=gate_bias,
            logit_bias=logit_bias,
            prompt_vectors=prompt_vectors,
        )
        final_logits = apply_static_evidence_context_logits(final_logits, sample_ids, static_base_context)
    stats = {
        "selected_views": selected_total,
        "total_views": total_views,
        "mean_abs_gate_bias": float(gate_bias.detach().abs().mean().item()) if gate_bias is not None else 0.0,
        "mean_abs_logit_bias": float(logit_bias.detach().abs().mean().item()) if logit_bias is not None else 0.0,
        "mean_abs_prompt": float(prompt_vectors.detach().abs().mean().item()) if prompt_vectors is not None else 0.0,
    }
    return final_logits.detach().cpu(), labels.detach().cpu(), stats


def evaluate_tpt_config(
    model: MyStructuredModel,
    loader: DataLoader,
    device: torch.device,
    config: dict,
    args: argparse.Namespace,
    static_base_context: dict | None = None,
) -> dict:
    logits, labels = [], []
    selected_views = 0
    total_views = 0
    gate_bias_values = []
    logit_bias_values = []
    prompt_values = []
    model.eval()
    for batch_idx, batch in enumerate(loader):
        if args.max_batches is not None and batch_idx >= args.max_batches:
            break
        sample_ids = batch_sample_ids(loader, batch_idx, int(batch[3].shape[0]))
        batch_logits, batch_labels, stats = tpt_logits_for_batch(
            model,
            batch,
            device,
            config,
            args,
            static_base_context=static_base_context,
            sample_ids=sample_ids,
        )
        logits.append(batch_logits)
        labels.append(batch_labels)
        selected_views += int(stats.get("selected_views", 0))
        total_views += int(stats.get("total_views", 0))
        gate_bias_values.append(float(stats.get("mean_abs_gate_bias", 0.0)))
        logit_bias_values.append(float(stats.get("mean_abs_logit_bias", 0.0)))
        prompt_values.append(float(stats.get("mean_abs_prompt", 0.0)))
    if not logits:
        raise RuntimeError("No batches evaluated for TPT.")
    all_logits = torch.cat(logits, dim=0)
    all_labels = torch.cat(labels, dim=0)
    row = {
        "steps": int(config["steps"]),
        "lr": float(config["lr"]),
        "confident_fraction": float(config["confident_fraction"]),
        "num_views": int(config["num_views"]),
        "adapter": config.get("adapter", args.tpt_adapter),
        "selected_view_fraction": float(selected_views / max(total_views, 1)),
        "mean_abs_gate_bias": float(np.mean(gate_bias_values)) if gate_bias_values else 0.0,
        "mean_abs_logit_bias": float(np.mean(logit_bias_values)) if logit_bias_values else 0.0,
        "mean_abs_prompt": float(np.mean(prompt_values)) if prompt_values else 0.0,
        **metrics_for_logits(all_logits, all_labels),
    }
    return row


def select_tpt_row(rows: list[dict], selection_metric: str, min_delta: float = 0.0) -> dict:
    def has_tpt_effect(row: dict) -> bool:
        return (
            row_float(row, "steps") > 0.0
            and row_float(row, "lr") > 0.0
            and row_float(row, "selected_view_fraction") > 0.0
            and (
                row_float(row, "mean_abs_gate_bias") > 0.0
                or row_float(row, "mean_abs_logit_bias") > 0.0
                or row_float(row, "mean_abs_prompt") > 0.0
            )
        )

    return select_true_tta_row(
        rows,
        selection_metric,
        lambda row: not has_tpt_effect(row),
        has_tta_effect=has_tpt_effect,
        min_delta=min_delta,
        no_candidate_message=(
            "TPT grid contains no effective adaptation rows. Use positive steps/lr "
            "and an adapter that receives a non-zero entropy-minimization update."
        ),
    )


def evaluate_tpt_grid(
    model: MyStructuredModel,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    static_base_context: dict | None = None,
) -> tuple[list[dict], dict]:
    rows = []
    for steps in parse_ints(args.tpt_steps_values):
        for lr in parse_floats(args.tpt_lr_values):
            for confident_fraction in parse_floats(args.tpt_confident_fraction_values):
                for num_views in parse_ints(args.tpt_num_views_values):
                    config = {
                        "steps": int(steps),
                        "lr": float(lr),
                        "confident_fraction": float(confident_fraction),
                        "num_views": int(num_views),
                        "adapter": args.tpt_adapter,
                    }
                    rows.append(
                        evaluate_tpt_config(
                            model,
                            loader,
                            device,
                            config,
                            args,
                            static_base_context=static_base_context,
                        )
                    )
    best = select_tpt_row(rows, args.selection_metric, min_delta=args.selection_min_delta)
    return rows, best


def collect_cache(model, loaders: dict, splits: list[str], device: torch.device, args: argparse.Namespace) -> dict:
    cache_parts = []
    split_ranges = {}
    cursor = 0
    for split in splits:
        part = collect_outputs(model, loaders[split], device, args.max_batches)
        size = int(part["labels"].shape[0])
        split_ranges[split] = {"start": cursor, "end": cursor + size, "n": size}
        cursor += size
        cache_parts.append(part)
    cache = {
        "embeddings": torch.cat([part["embeddings"] for part in cache_parts], dim=0),
        "labels": torch.cat([part["labels"] for part in cache_parts], dim=0),
        "raw_segments": torch.cat([part["raw_segments"] for part in cache_parts], dim=0),
        "trend_signature": torch.cat([part["trend_signature"] for part in cache_parts], dim=0),
        "modality_labels": cache_parts[0].get("modality_labels"),
        "split_ranges": split_ranges,
        "sample_ids": [sample_id for part in cache_parts for sample_id in part["sample_ids"]],
        "tickers": [ticker for part in cache_parts for ticker in part["tickers"]],
    }
    if all("gate_weights" in part for part in cache_parts):
        cache["gate_weights"] = torch.cat([part["gate_weights"] for part in cache_parts], dim=0)
    return cache


def parse_splits(value: str, datasets: dict) -> list[str]:
    splits = [split.strip() for split in value.split(",") if split.strip()]
    invalid = [split for split in splits if split not in datasets]
    if invalid:
        raise ValueError(f"Unknown split(s): {invalid}")
    if not splits:
        raise ValueError("Expected at least one split.")
    return splits


def cache_max_batches(args: argparse.Namespace) -> int | None:
    return args.cache_max_batches if args.cache_max_batches is not None else args.max_batches


def tune_max_batches(args: argparse.Namespace) -> int | None:
    return args.tune_max_batches if args.tune_max_batches is not None else args.max_batches


def eval_max_batches(args: argparse.Namespace) -> int | None:
    return args.eval_max_batches if args.eval_max_batches is not None else args.max_batches


STATIC_BASE_OUTPUT_METHODS = {
    "tda",
    "tda_event",
    "tda_llm",
    "tda_llm_offline",
    "dpe_strict",
    "batclip",
    "vq_ttt",
    "sda",
    "incontext",
}

STATIC_BASE_BATCH_METHODS = {"lora_ttt", "noisy_tta", "ttrv", "tpt"}
STATIC_BASE_METHODS = STATIC_BASE_OUTPUT_METHODS | STATIC_BASE_BATCH_METHODS


def static_evidence_context_base_enabled(args: argparse.Namespace) -> bool:
    return str(getattr(args, "static_base_stage", "raw_model")) == "evidence_context_adapter"


def raw_static_base_stage() -> dict:
    return {
        "name": "raw_model",
        "enabled": False,
        "description": "fixed MyStructuredModel logits without post-hoc evidence-context adapter",
    }


def static_stage_adapter_summary(static_stage: dict) -> dict:
    adapter = static_stage.get("adapter") if isinstance(static_stage, dict) else None
    if isinstance(adapter, dict):
        return adapter
    return {
        "enabled": False,
        "reason": "static evidence-context adapter is disabled",
    }


def apply_static_evidence_context_base(
    model: MyStructuredModel,
    loaders: dict,
    dataset_name: str,
    tune_outputs: dict,
    eval_outputs: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict, dict, dict, dict | None]:
    if not static_evidence_context_base_enabled(args):
        return tune_outputs, eval_outputs, raw_static_base_stage(), None
    if args.method not in STATIC_BASE_METHODS:
        raise ValueError(f"Unsupported method for static evidence-context base: {args.method!r}")
    if bool(getattr(args, "disable_evidence_context_adapter", False)):
        raise ValueError("--static_base_stage evidence_context_adapter conflicts with --disable_evidence_context_adapter.")

    train_outputs = collect_outputs(model, loaders["train"], device, cache_max_batches(args))
    evidence_bank = load_unified_evidence_context_bank(args.evidence_context_feature_path, dataset_name)
    tune_before = metrics_for_logits(tune_outputs["logits"], tune_outputs["labels"].long())
    eval_before = metrics_for_logits(eval_outputs["logits"], eval_outputs["labels"].long())
    adjusted_tune, adjusted_eval, adapter, eval_after, context = fit_static_evidence_context_adapter(
        train_outputs,
        tune_outputs,
        eval_outputs,
        evidence_bank,
        parse_floats(args.evidence_context_c_values),
        parse_floats(args.evidence_context_gate_values),
        args.selection_metric,
    )
    tune_after = metrics_for_logits(adjusted_tune["logits"], adjusted_tune["labels"].long())
    static_stage = {
        "name": "evidence_context_adapter",
        "enabled": True,
        "is_static_base": True,
        "description": (
            "no-TTA base logits are MyStructuredModel probabilities mixed with a deterministic "
            "evidence-context expert fitted on train labels and gate-selected on the tune split"
        ),
        "fit_split": "train",
        "gate_selection_split": args.tune_split,
        "eval_split": args.eval_split,
        "feature_path": str(args.evidence_context_feature_path),
        "adapter": adapter,
        "base_metrics_before_static_adapter": eval_before,
        "base_metrics_after_static_adapter": eval_after,
        "tune_metrics_before_static_adapter": tune_before,
        "tune_metrics_after_static_adapter": tune_after,
    }
    return adjusted_tune, adjusted_eval, static_stage, context


def prepare_static_evidence_context_base_context(
    model: MyStructuredModel,
    loaders: dict,
    dataset_name: str,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict, dict | None]:
    if not static_evidence_context_base_enabled(args):
        return raw_static_base_stage(), None
    tune_outputs = collect_outputs(model, loaders[args.tune_split], device, tune_max_batches(args))
    eval_outputs = collect_outputs(model, loaders[args.eval_split], device, eval_max_batches(args))
    _adjusted_tune, _adjusted_eval, static_stage, context = apply_static_evidence_context_base(
        model,
        loaders,
        dataset_name,
        tune_outputs,
        eval_outputs,
        args,
        device,
    )
    return static_stage, context


def require_single_value(values: list, name: str):
    if len(values) != 1:
        raise ValueError(
            f"{name} must contain exactly one value in the main test-time in-context protocol. "
            "Use --offline_llm_protocol tune_calibrated_diagnostic for tune/eval LLM fusion grids."
        )
    return values[0]


def tda_config_matches(row: dict, config: dict) -> bool:
    keys = (
        "k",
        "alpha",
        "temperature",
        "confidence_threshold",
        "base_confidence_threshold",
        "adaptive_power",
        "cache_update_mode",
        "prior_tau",
    )
    for key in keys:
        if key not in config:
            continue
        left = row.get(key)
        right = config.get(key)
        if isinstance(right, float):
            if abs(float(left) - float(right)) > 1e-8:
                return False
        else:
            if left != right:
                return False
    return True


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    run_dir = Path(args.run_dir)
    summary = load_train_summary(run_dir)
    dataset_name = args.timecap_dataset or summary.get("dataset")
    if dataset_name not in TIMECAP_DATASETS:
        raise ValueError(f"Unsupported TimeCAP dataset for cache TTA: {dataset_name!r}")

    model_cfg = summary.get("model", {})
    dataset_meta = timecap_dataset_metadata(dataset_name)
    class_names = tuple(summary.get("class_names") or dataset_meta["class_names"])
    num_classes = len(class_names)
    price_features = parse_price_features(
        ",".join(model_cfg.get("price_features", [])) if model_cfg.get("price_features") else "all",
        valid_features=dataset_meta["price_features"],
    )
    records, _timecap_meta = load_timecap_records(dataset_name, args.timecap_data_root)
    summary_bank, summary_dim, summary_info = load_summary_text_embedding_bank(
        args.summary_text_embedding_path if summary.get("summary_text_mode", "none") != "none" else None
    )
    model_args = model_args_from_summary(summary)
    if summary_dim:
        model_args.summary_text_embedding_dim = summary_dim
    event_context_bank, event_context_dim, event_context_info = event_context_bank_for_dataset(
        args.event_context_adapter_path
        if model_args.event_context_mode != "none" or summary.get("event_context_mode", "none") != "none"
        else None
    )
    if event_context_dim:
        model_args.event_context_dim = event_context_dim
    top_k = len(records[0]["evidence_state"]["evidence"])
    datasets = build_datasets(
        records,
        top_k,
        price_features,
        summary_text_embeddings=summary_bank,
        summary_text_dim=summary_dim,
        event_context_features=event_context_bank,
        event_context_dim=event_context_dim,
        class_names=class_names,
    )

    device = choose_device()
    model, loaded_args, checkpoint_path = load_model(
        run_dir,
        args.checkpoint,
        summary | {
            "class_names": list(class_names),
            "model": {
                **summary.get("model", {}),
                "summary_text_embedding_dim": model_args.summary_text_embedding_dim,
                "event_context_mode": model_args.event_context_mode,
                "event_context_dim": model_args.event_context_dim,
                "num_classes": num_classes,
            },
        },
        top_k=top_k,
        num_price_features=len(price_features),
        device=device,
    )
    del loaded_args

    loaders = {split: make_loader(dataset, args) for split, dataset in datasets.items()}
    main_incontext_protocol = args.method in {"tda_llm", "tda_llm_offline"} and args.offline_llm_protocol == "test_time"
    if main_incontext_protocol and args.eval_split != "test":
        raise ValueError(
            "Main test-time in-context TTA is fixed to the test split. "
            "Remove --eval_split or set --eval_split test. "
            "Use --offline_llm_protocol tune_calibrated_diagnostic for legacy non-test LLM diagnostics."
        )

    if args.method == "batclip":
        train_outputs = collect_outputs(model, loaders["train"], device, cache_max_batches(args))
        tune_outputs = collect_outputs(model, loaders[args.tune_split], device, tune_max_batches(args))
        eval_outputs = collect_outputs(model, loaders[args.eval_split], device, eval_max_batches(args))
        tune_outputs, eval_outputs, static_base_stage, _static_base_context = apply_static_evidence_context_base(
            model,
            loaders,
            dataset_name,
            tune_outputs,
            eval_outputs,
            args,
            device,
        )
        init_state = initialize_batclip_state(train_outputs, num_classes, args.batclip_text_source)
        tune_grid, best_tune = evaluate_batclip_grid(tune_outputs, init_state, args)
        eval_base = evaluate_batclip_config(eval_outputs, init_state, {"base_row": True})
        eval_best = evaluate_batclip_config(eval_outputs, init_state, best_tune)
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "batclip_bimodal_online_tta_timecap_adapted",
            "baseline_name": "BATCLIP-paper-adapted TimeCAP baseline",
            "not_original_reproduction": True,
            "protocol_scope": "main",
            "uses_tda": False,
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "timecap_batclip_adapted_v1",
                "protocol_scope": "main",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and modality embeddings",
                "batclip_stage": "online pseudo-label time-series prototypes are aligned to train-label text-side class prototypes",
                "timecap_mapping": {
                    "paper_image_encoder": "MyStructuredModel time-series encoder",
                    "paper_image_feature": "time_series/frequency modality vectors",
                    "paper_text_feature": args.batclip_text_source,
                    "paper_bimodal_alignment": "cosine alignment between online time-series prototypes and train text-side class prototypes",
                },
                "frozen_components": [
                    "all MyStructuredModel base parameters",
                    "classification head",
                    "TDA cache/logits/confidence",
                    "DPE prototypes/logits",
                    "LoRA weights",
                    "released in-context predictions",
                ],
                "selection_policy": "true_tta_no_base_fallback",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_features": event_context_info,
            "model": summary.get("model", {}),
            "batclip": {
                "text_source": args.batclip_text_source,
                "train_label_counts": init_state["train_label_counts"],
                "text_prototypes": prototype_summary(init_state["text"]),
            },
            "search": {
                "batclip_adapter": args.batclip_adapter,
                "batclip_steps_values": parse_ints(args.batclip_steps_values),
                "batclip_lr_values": parse_floats(args.batclip_lr_values),
                "batclip_momentum_values": parse_floats(args.batclip_momentum_values),
                "batclip_confidence_threshold_values": parse_floats(args.batclip_confidence_threshold_values),
                "batclip_alignment_weight_values": parse_floats(args.batclip_alignment_weight_values),
                "batclip_entropy_weight_values": parse_floats(args.batclip_entropy_weight_values),
                "batclip_kl_weight_values": parse_floats(args.batclip_kl_weight_values),
                "batclip_queue_size_values": parse_ints(args.batclip_queue_size_values),
                "batclip_temperature_values": parse_floats(args.batclip_temperature_values),
                "selection_min_delta": args.selection_min_delta,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "batclip_bimodal_online_tta_static_evctx_base.json"
        write_json(output, payload)
        print(json.dumps({"saved": str(output), "best_tune": best_tune, "eval_base": eval_base, "eval_best": eval_best, "eval_delta": payload["eval_delta"]}, ensure_ascii=True, allow_nan=True, indent=2))
        return

    if args.method == "vq_ttt":
        train_outputs = collect_outputs(model, loaders["train"], device, cache_max_batches(args))
        tune_outputs = collect_outputs(model, loaders[args.tune_split], device, tune_max_batches(args))
        eval_outputs = collect_outputs(model, loaders[args.eval_split], device, eval_max_batches(args))
        tune_outputs, eval_outputs, static_base_stage, _static_base_context = apply_static_evidence_context_base(
            model,
            loaders,
            dataset_name,
            tune_outputs,
            eval_outputs,
            args,
            device,
        )
        init_state = {"time": class_prototypes_from_group(train_outputs, DPE_TIME_SERIES_MODALITIES, num_classes)}
        tune_grid, best_tune = evaluate_vq_ttt_grid(tune_outputs, init_state, args)
        eval_base = evaluate_vq_ttt_config(eval_outputs, init_state, {"base_row": True})
        eval_best = evaluate_vq_ttt_config(eval_outputs, init_state, best_tune)
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "vq_ttt_timecap_adapted",
            "baseline_name": "VQ-TTT-paper-adapted TimeCAP baseline",
            "not_original_reproduction": True,
            "protocol_scope": "main",
            "uses_tda": False,
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "timecap_vq_ttt_adapted_v1",
                "protocol_scope": "main",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and modality embeddings",
                "vq_ttt_stage": "identity-initialized low-rank FFT modulation of time-series features with entropy/consistency/prototype scoring",
                "timecap_mapping": {
                    "paper_visual_quality": "time-series frequency/volatility profile",
                    "paper_frequency_kernel": args.vq_ttt_filter,
                    "paper_shallow_lora": args.vq_ttt_lora_layers,
                    "paper_model_preference_alignment": "entropy, consistency, and filter-identity regularization diagnostics",
                },
                "frozen_components": [
                    "all MyStructuredModel base parameters",
                    "classification head",
                    "summary/evidence/event/event_context branches",
                    "TDA cache, DPE prototypes, LoRA-TTT adapters, and released in-context predictions",
                ],
                "selection_policy": "true_tta_no_base_fallback",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_features": event_context_info,
            "model": summary.get("model", {}),
            "vq_ttt": {
                "time_prototypes": prototype_summary(init_state["time"]),
                "lora_note": "minimal deliverable uses no persistent LoRA unless lora_rank_values are set above zero; reported as a TimeCAP-adapted proxy",
            },
            "search": {
                "vq_ttt_filter": args.vq_ttt_filter,
                "vq_ttt_rank_values": parse_ints(args.vq_ttt_rank_values),
                "vq_ttt_steps_values": parse_ints(args.vq_ttt_steps_values),
                "vq_ttt_lr_values": parse_floats(args.vq_ttt_lr_values),
                "vq_ttt_lora_rank_values": parse_ints(args.vq_ttt_lora_rank_values),
                "vq_ttt_lora_alpha_values": parse_floats(args.vq_ttt_lora_alpha_values),
                "vq_ttt_lora_layers": args.vq_ttt_lora_layers,
                "vq_ttt_entropy_weight_values": parse_floats(args.vq_ttt_entropy_weight_values),
                "vq_ttt_consistency_weight_values": parse_floats(args.vq_ttt_consistency_weight_values),
                "vq_ttt_reconstruction_weight_values": parse_floats(args.vq_ttt_reconstruction_weight_values),
                "vq_ttt_num_views_values": parse_ints(args.vq_ttt_num_views_values),
                "vq_ttt_max_filter_delta": float(args.vq_ttt_max_filter_delta),
                "selection_min_delta": args.selection_min_delta,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "vq_ttt_timecap_adapted_static_evctx_base.json"
        write_json(output, payload)
        print(json.dumps({"saved": str(output), "best_tune": best_tune, "eval_base": eval_base, "eval_best": eval_best, "eval_delta": payload["eval_delta"]}, ensure_ascii=True, allow_nan=True, indent=2))
        return

    if args.method == "sda":
        train_outputs = collect_outputs(model, loaders["train"], device, cache_max_batches(args))
        tune_outputs = collect_outputs(model, loaders[args.tune_split], device, tune_max_batches(args))
        eval_outputs = collect_outputs(model, loaders[args.eval_split], device, eval_max_batches(args))
        tune_outputs, eval_outputs, static_base_stage, _static_base_context = apply_static_evidence_context_base(
            model,
            loaders,
            dataset_name,
            tune_outputs,
            eval_outputs,
            args,
            device,
        )
        tune_grid, best_tune, best_state = evaluate_sda_grid(train_outputs, tune_outputs, num_classes, args)
        eval_base = evaluate_sda_config(eval_outputs, {}, {"base_row": True})
        eval_best = evaluate_sda_config(eval_outputs, best_state, best_tune)
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "sda_synthetic_domain_alignment_timecap_adapted",
            "baseline_name": "SDA-paper-adapted TimeCAP baseline",
            "not_original_reproduction": True,
            "protocol_scope": "main",
            "uses_tda": False,
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "timecap_sda_adapted_v1",
                "protocol_scope": "main",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and modality embeddings",
                "sda_stage": "train-label-only synthetic time-series bootstrap domain with target perturb-recover transform",
                "timecap_mapping": {
                    "paper_conditional_diffusion_samples": "class-conditional bootstrap synthetic time-series features",
                    "paper_unconditional_diffusion": "global prototype mix plus perturb-recover smoothing proxy",
                    "paper_synthetic_alignment": "synthetic-domain class prototype logits added to static-base logits",
                },
                "frozen_components": [
                    "all MyStructuredModel base parameters",
                    "classification head",
                    "text branches are not synthetically generated",
                    "TDA cache, DPE prototypes/logits, LoRA weights, and released in-context predictions",
                ],
                "selection_policy": "true_tta_no_base_fallback",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_features": event_context_info,
            "model": summary.get("model", {}),
            "sda": {
                "generator": args.sda_generator,
                "synthetic_prototypes": prototype_summary(best_state["synthetic"]),
                "train_label_counts": best_state["train_label_counts"],
                "diffusion_note": "No native time-series diffusion model is present; this is a non-diffusion SDA proxy and is marked as TimeCAP-adapted.",
            },
            "search": {
                "sda_generator": args.sda_generator,
                "sda_num_synthetic_per_class_values": parse_ints(args.sda_num_synthetic_per_class_values),
                "sda_noise_std_values": parse_floats(args.sda_noise_std_values),
                "sda_warp_strength_values": parse_floats(args.sda_warp_strength_values),
                "sda_alpha_values": parse_floats(args.sda_alpha_values),
                "sda_temperature_values": parse_floats(args.sda_temperature_values),
                "sda_transform_strength_values": parse_floats(args.sda_transform_strength_values),
                "sda_mix_diffusion_weight_values": parse_floats(args.sda_mix_diffusion_weight_values),
                "sda_synthetic_seed": int(args.sda_synthetic_seed),
                "selection_min_delta": args.selection_min_delta,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "sda_synthetic_domain_alignment_static_evctx_base.json"
        write_json(output, payload)
        print(json.dumps({"saved": str(output), "best_tune": best_tune, "eval_base": eval_base, "eval_best": eval_best, "eval_delta": payload["eval_delta"]}, ensure_ascii=True, allow_nan=True, indent=2))
        return

    if args.method == "noisy_tta":
        static_base_stage, static_base_context = prepare_static_evidence_context_base_context(
            model,
            loaders,
            dataset_name,
            args,
            device,
        )
        train_prior = torch.tensor(summary.get("train_class_freq") or [1 for _ in range(num_classes)], dtype=torch.float32)
        if int(train_prior.numel()) != int(num_classes):
            train_prior = torch.ones(num_classes, dtype=torch.float32)
        train_prior = train_prior / train_prior.sum().clamp_min(1.0)
        tune_grid, best_tune = evaluate_noisy_tta_grid(
            model,
            loaders[args.tune_split],
            device,
            args,
            train_prior,
            max_batches=tune_max_batches(args),
            static_base_context=static_base_context,
        )
        eval_base = evaluate_noisy_tta_config(
            model,
            loaders[args.eval_split],
            device,
            {"base_row": True},
            args,
            train_prior,
            max_batches=eval_max_batches(args),
            static_base_context=static_base_context,
        )
        eval_best = evaluate_noisy_tta_config(
            model,
            loaders[args.eval_split],
            device,
            best_tune,
            args,
            train_prior,
            max_batches=eval_max_batches(args),
            static_base_context=static_base_context,
        )
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "noisy_tta_timecap_adapted",
            "protocol_scope": "main",
            "uses_tda": False,
            "baseline_name": "NTTA-paper-adapted TimeCAP baseline",
            "not_original_reproduction": True,
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "timecap_noisy_tta_v1",
                "protocol_scope": "main",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and fused embeddings",
                "ntta_stage": "train a lightweight AdaND-style ID/OOD detector on base pseudo masks plus Gaussian noisy time-series views",
                "timecap_mapping": {
                    "paper_image_feature": "MyStructuredModel fused embedding",
                    "paper_clip_logits_confidence": "MyStructuredModel base logits softmax confidence",
                    "paper_adand_detector": "TimeCAPOODDetector = Linear(feature_dim, 2)",
                    "paper_gaussian_noisy_samples": "Gaussian noise applied to the time-series input only",
                    "detector_labels": "ID=1, OOD/noisy=0",
                },
                "frozen_components": [
                    "all MyStructuredModel base parameters",
                    "classification head",
                    "summary/evidence/event/event_context inputs and projections",
                    "TDA cache, DPE prototypes, LoRA adapters, and released in-context predictions",
                ],
                "output_stage": (
                    "fusion=none keeps final logits equal to base logits and reports detector diagnostics only; "
                    "fusion=confidence_smoothing is an explicit ablation that smooths detector-OOD samples toward the train class prior"
                ),
                "tda_stage": "none in this run; TDA is baseline-only and not used",
                "incontext_stage": "disabled",
                "ttt_stage": "only the detector is updated online; base model parameters stay frozen",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_features": event_context_info,
            "model": summary.get("model", {}),
            "train_class_prior": [float(value) for value in train_prior.tolist()],
            "search": {
                "ntta_feature_source": args.ntta_feature_source,
                "ntta_threshold_type": args.ntta_threshold_type,
                "ntta_fixed_threshold_values": parse_floats(args.ntta_fixed_threshold_values),
                "ntta_queue_length_values": parse_ints(args.ntta_queue_length_values),
                "ntta_warmup_queue_steps_values": parse_ints(args.ntta_warmup_queue_steps_values),
                "ntta_detector_lr_values": parse_floats(args.ntta_detector_lr_values),
                "ntta_detector_weight_decay": float(args.ntta_detector_weight_decay),
                "ntta_noise_std_values": parse_floats(args.ntta_noise_std_values),
                "ntta_num_noisy_views_values": parse_ints(args.ntta_num_noisy_views_values),
                "ntta_fusion_values": parse_strings(args.ntta_fusion_values, valid={"none", "confidence_smoothing"}),
                "ntta_smoothing_strength_values": parse_floats(args.ntta_smoothing_strength_values),
                "selection_min_delta": args.selection_min_delta,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "noisy_tta_timecap_adapted.json"
        write_json(output, payload)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "uses_tda": False,
                    "baseline_name": payload["baseline_name"],
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "ttrv":
        static_base_stage, static_base_context = prepare_static_evidence_context_base_context(
            model,
            loaders,
            dataset_name,
            args,
            device,
        )
        tune_grid, best_tune = evaluate_ttrv_grid(
            model,
            loaders[args.tune_split],
            device,
            args,
            max_batches=tune_max_batches(args),
            static_base_context=static_base_context,
        )
        eval_base = evaluate_ttrv_config(
            model,
            loaders[args.eval_split],
            device,
            {"base_row": True},
            args,
            max_batches=eval_max_batches(args),
            static_base_context=static_base_context,
        )
        eval_best = evaluate_ttrv_config(
            model,
            loaders[args.eval_split],
            device,
            best_tune,
            args,
            max_batches=eval_max_batches(args),
            static_base_context=static_base_context,
        )
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "ttrv_timecap_adapted",
            "protocol_scope": "main",
            "uses_tda": False,
            "baseline_name": "TTRV-paper-adapted TimeCAP baseline",
            "not_original_reproduction": True,
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "timecap_ttrv_v1",
                "protocol_scope": "main",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and fused embeddings",
                "ttrv_stage": (
                    "sample multiple class responses from a lightweight policy adapter, build rewards from "
                    "response frequency and low empirical entropy, then update the adapter with a GRPO/PPO-style objective"
                ),
                "timecap_mapping": {
                    "paper_vlm_policy": "MyStructuredModel base logits plus a lightweight class-policy adapter",
                    "paper_response": "sampled class action from the adapted class distribution",
                    "paper_multiple_inference": "multiple class rollouts sampled from each TimeCAP test sample",
                    "paper_frequency_reward": "empirical class frequency of each sampled action within the rollout group",
                    "paper_entropy_reward": "negative entropy of the empirical rollout class distribution",
                    "paper_grpo": "group/batch-normalized rollout rewards used as relative advantages in a clipped policy objective",
                },
                "frozen_components": [
                    "all MyStructuredModel base parameters",
                    "classification head",
                    "summary/evidence/event/event_context inputs and projections",
                    "TDA cache, DPE prototypes, LoRA adapters, NTTA detector, and released in-context predictions",
                ],
                "output_stage": "final logits are base logits plus the learned test-time policy-adapter delta",
                "tda_stage": "none in this run; TDA is baseline-only and not used",
                "incontext_stage": "disabled",
                "ttt_stage": "only the lightweight policy adapter is updated online; base model parameters stay frozen",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_features": event_context_info,
            "model": summary.get("model", {}),
            "search": {
                "ttrv_adapter": args.ttrv_adapter,
                "ttrv_steps_values": parse_ints(args.ttrv_steps_values),
                "ttrv_lr_values": parse_floats(args.ttrv_lr_values),
                "ttrv_num_rollouts_values": parse_ints(args.ttrv_num_rollouts_values),
                "ttrv_sample_temperature_values": parse_floats(args.ttrv_sample_temperature_values),
                "ttrv_reward_alpha_values": parse_floats(args.ttrv_reward_alpha_values),
                "ttrv_kl_beta_values": parse_floats(args.ttrv_kl_beta_values),
                "ttrv_clip_eps_values": parse_floats(args.ttrv_clip_eps_values),
                "ttrv_weight_decay": float(args.ttrv_weight_decay),
                "ttrv_grad_clip": float(args.ttrv_grad_clip),
                "ttrv_advantage_scope": args.ttrv_advantage_scope,
                "selection_min_delta": args.selection_min_delta,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "ttrv_timecap_adapted.json"
        write_json(output, payload)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "uses_tda": False,
                    "baseline_name": payload["baseline_name"],
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "lora_ttt":
        static_base_stage, static_base_context = prepare_static_evidence_context_base_context(
            model,
            loaders,
            dataset_name,
            args,
            device,
        )
        tune_grid, best_tune = evaluate_lora_ttt_grid(
            model,
            loaders[args.tune_split],
            device,
            args,
            max_batches=tune_max_batches(args),
            static_base_context=static_base_context,
        )
        eval_base = evaluate_lora_ttt_config(
            model,
            loaders[args.eval_split],
            device,
            {"base_row": True},
            args,
            max_batches=eval_max_batches(args),
            static_base_context=static_base_context,
        )
        eval_best = evaluate_lora_ttt_config(
            model,
            loaders[args.eval_split],
            device,
            best_tune,
            args,
            max_batches=eval_max_batches(args),
            static_base_context=static_base_context,
        )
        lora_scope = args.lora_ttt_scope
        lora_stage = (
            "episodic low-rank test-time training on the TimeCAP time-series encoder only"
            if lora_scope == "price_encoder"
            else "episodic low-rank test-time training on every active TimeCAP attention encoder"
        )
        lora_mapping = (
            "LoRA on q/k/v/o attention projections in the last price_encoder layers"
            if lora_scope == "price_encoder"
            else "LoRA on q/k/v/o attention projections in all active Transformer attention encoders"
        )
        frozen_components = [
            "summary_text projection and text-side inputs",
            "event/evidence/event_context branches",
            "classification head",
            "base time-series weights outside LoRA residuals",
        ]
        if lora_scope == "all_attention":
            frozen_components = [
                "base weights outside LoRA residuals",
                "classification head",
                "non-attention projection/MLP parameters",
                "TDA cache, DPE prototypes, and released in-context predictions",
            ]
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "lora_ttt_timecap_adapted",
            "protocol_scope": "main",
            "uses_tda": False,
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "timecap_lora_ttt_v1",
                "protocol_scope": "main",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and modality embeddings",
                "lora_ttt_stage": lora_stage,
                "timecap_mapping": {
                    "paper_image_encoder": "MyStructuredModel.price_encoder",
                    "paper_qkvo_lora": lora_mapping,
                    "paper_mem": "entropy minimization over augmented time-series views",
                    "paper_masked_reconstruction": "masked time-series token feature reconstruction without adding persistent decoder parameters",
                },
                "frozen_components": frozen_components,
                "tda_stage": "none in this run; TDA is baseline-only and not used",
                "incontext_stage": "disabled",
                "ttt_stage": "LoRA parameters are reset for each test episode and discarded after prediction",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_features": event_context_info,
            "model": summary.get("model", {}),
            "search": {
                "lora_ttt_steps_values": parse_ints(args.lora_ttt_steps_values),
                "lora_ttt_lr_values": parse_floats(args.lora_ttt_lr_values),
                "lora_ttt_rank_values": parse_ints(args.lora_ttt_rank_values),
                "lora_ttt_alpha_values": parse_floats(args.lora_ttt_alpha_values),
                "lora_ttt_last_layers_values": parse_ints(args.lora_ttt_last_layers_values),
                "lora_ttt_scope": args.lora_ttt_scope,
                "lora_ttt_loss_values": parse_strings(
                    args.lora_ttt_loss_values,
                    valid={"mem", "reconstruction", "combined"},
                ),
                "lora_ttt_target_modules": sorted(parse_lora_ttt_targets(args.lora_ttt_target_modules)),
                "lora_ttt_mem_weight_values": parse_floats(args.lora_ttt_mem_weight_values),
                "lora_ttt_reconstruction_weight_values": parse_floats(args.lora_ttt_reconstruction_weight_values),
                "lora_ttt_mask_ratio_values": parse_floats(args.lora_ttt_mask_ratio_values),
                "lora_ttt_num_views_values": parse_ints(args.lora_ttt_num_views_values),
                "lora_ttt_confident_fraction_values": parse_floats(args.lora_ttt_confident_fraction_values),
                "lora_ttt_reconstruction_target": args.lora_ttt_reconstruction_target,
                "lora_ttt_noise_std": float(args.lora_ttt_noise_std),
                "lora_ttt_scale_std": float(args.lora_ttt_scale_std),
                "lora_ttt_weight_decay": float(args.lora_ttt_weight_decay),
                "lora_ttt_grad_clip": float(args.lora_ttt_grad_clip),
                "lora_ttt_episode": args.lora_ttt_episode,
                "selection_min_delta": args.selection_min_delta,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "lora_ttt_timecap_adapted.json"
        write_json(output, payload)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "uses_tda": False,
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "tpt":
        static_base_stage, static_base_context = prepare_static_evidence_context_base_context(
            model,
            loaders,
            dataset_name,
            args,
            device,
        )
        tune_grid, best_tune = evaluate_tpt_grid(
            model,
            loaders[args.tune_split],
            device,
            args,
            static_base_context=static_base_context,
        )
        eval_base_outputs = collect_outputs(model, loaders[args.eval_split], device, args.max_batches)
        eval_base_outputs = apply_static_evidence_context_outputs(eval_base_outputs, static_base_context)
        eval_base = metrics_for_logits(eval_base_outputs["logits"], eval_base_outputs["labels"].long())
        eval_base = {
            "steps": 0,
            "lr": 0.0,
            "confident_fraction": 0.0,
            "num_views": 1,
            "adapter": args.tpt_adapter,
            "selected_view_fraction": 0.0,
            "mean_abs_gate_bias": 0.0,
            "mean_abs_logit_bias": 0.0,
            **eval_base,
        }
        eval_best = evaluate_tpt_config(
            model,
            loaders[args.eval_split],
            device,
            best_tune,
            args,
            static_base_context=static_base_context,
        )
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "tpt_entropy_minimization",
            "protocol_scope": "diagnostic",
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "self_supervised_ttt_tpt_v1",
                "protocol_scope": "diagnostic",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and embeddings",
                "tda_stage": "none in this run",
                "incontext_stage": "disabled",
                "ttt_stage": "test-time entropy minimization over a lightweight adapter",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "model": summary.get("model", {}),
            "search": {
                "tpt_steps_values": parse_ints(args.tpt_steps_values),
                "tpt_lr_values": parse_floats(args.tpt_lr_values),
                "tpt_confident_fraction_values": parse_floats(args.tpt_confident_fraction_values),
                "tpt_num_views_values": parse_ints(args.tpt_num_views_values),
                "tpt_adapter": args.tpt_adapter,
                "tpt_noise_std": args.tpt_noise_std,
                "tpt_scale_std": args.tpt_scale_std,
                "tpt_mask_ratio": args.tpt_mask_ratio,
                "tpt_reg_lambda": args.tpt_reg_lambda,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "tpt_entropy_minimization.json"
        write_json(output, payload)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "dpe":
        dpe_init_splits = parse_splits(args.dpe_init_splits, datasets)
        init_max_batches = args.dpe_init_max_batches if args.dpe_init_max_batches is not None else args.max_batches
        init_outputs = concat_collected_outputs(
            [collect_outputs(model, loaders[split], device, init_max_batches) for split in dpe_init_splits]
        )
        tune_outputs = collect_outputs(model, loaders[args.tune_split], device, tune_max_batches(args))
        eval_outputs = collect_outputs(model, loaders[args.eval_split], device, eval_max_batches(args))
        tune_outputs, eval_outputs, static_base_stage, _static_base_context = apply_static_evidence_context_base(
            model,
            loaders,
            dataset_name,
            tune_outputs,
            eval_outputs,
            args,
            device,
        )
        init_state = initialize_dpe_state(init_outputs, num_classes)

        dpe_alpha_values = parse_floats(args.dpe_alpha_values)
        dpe_temperature_values = parse_floats(args.dpe_temperature_values)
        dpe_momentum_values = parse_floats(args.dpe_momentum_values)
        dpe_confidence_threshold_values = parse_floats(args.dpe_confidence_threshold_values)
        dpe_time_series_weight_values = parse_floats(args.dpe_time_series_weight_values)
        dpe_evidence_weight_values = parse_floats(args.dpe_evidence_weight_values)

        tune_grid, best_tune = evaluate_dpe_grid(
            tune_outputs,
            init_state,
            dpe_alpha_values,
            dpe_temperature_values,
            dpe_momentum_values,
            dpe_confidence_threshold_values,
            dpe_time_series_weight_values,
            dpe_evidence_weight_values,
            args.selection_metric,
            args.selection_min_delta,
        )
        eval_base = evaluate_dpe_config(
            eval_outputs,
            init_state,
            {
                "alpha": 0.0,
                "temperature": 0.0,
                "momentum": 1.0,
                "confidence_threshold": 0.0,
                "time_series_weight": 1.0,
                "evidence_weight": 1.0,
            },
        )
        eval_best = evaluate_dpe_config(eval_outputs, init_state, best_tune)
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "dpe_dual_prototype_evolving",
            "protocol_scope": "main",
            "uses_tda": False,
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "timecap_dpe_ema_v1",
                "protocol_scope": "main",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and modality embeddings",
                "dpe_stage": "class-level online EMA prototypes for time-series and evidence branches",
                "tda_stage": "none in this run; TDA is baseline-only and not used",
                "incontext_stage": "disabled",
                "ttt_stage": "none in this run; no gradient update is applied at test time",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "dpe": {
                "prototype_groups": {
                    "time_series": list(DPE_REPORTED_TIME_SERIES_MODALITIES),
                    "evidence": sorted(DPE_EVIDENCE_MODALITIES),
                    "excluded_interaction_modalities": ["time_series_evidence"],
                },
                "init_splits": dpe_init_splits,
                "init_max_batches": init_max_batches,
                "init_n": int(init_outputs["labels"].shape[0]),
                "init_label_counts": label_counts(init_outputs["labels"], num_classes),
                "init_state": dpe_state_summary(init_state),
            },
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_features": event_context_info,
            "model": summary.get("model", {}),
            "search": {
                "dpe_alpha_values": dpe_alpha_values,
                "dpe_temperature_values": dpe_temperature_values,
                "dpe_momentum_values": dpe_momentum_values,
                "dpe_confidence_threshold_values": dpe_confidence_threshold_values,
                "dpe_time_series_weight_values": dpe_time_series_weight_values,
                "dpe_evidence_weight_values": dpe_evidence_weight_values,
                "selection_min_delta": args.selection_min_delta,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "dpe_dual_prototype_evolving.json"
        write_json(output, payload)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "uses_tda": False,
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "dpe_incontext":
        if args.eval_split != "test":
            raise ValueError("--method dpe_incontext is fixed to --eval_split test because released in-context predictions are test-time only.")
        unsupported_fusion = {
            "cache_agreement_gate",
            "tda_or_cache_agreement_gate",
            "minority_boost_agreement_gate",
        }
        if args.offline_llm_fusion_mode in unsupported_fusion:
            raise ValueError(
                f"--method dpe_incontext does not build a TDA/cache branch, so fusion mode "
                f"{args.offline_llm_fusion_mode!r} is unsupported."
            )

        dpe_init_splits = parse_splits(args.dpe_init_splits, datasets)
        init_max_batches = args.dpe_init_max_batches if args.dpe_init_max_batches is not None else args.max_batches
        init_outputs = concat_collected_outputs(
            [collect_outputs(model, loaders[split], device, init_max_batches) for split in dpe_init_splits]
        )
        tune_outputs = collect_outputs(model, loaders[args.tune_split], device, tune_max_batches(args))
        eval_outputs = collect_outputs(model, loaders["test"], device, eval_max_batches(args))
        tune_outputs, eval_outputs, static_base_stage, _static_base_context = apply_static_evidence_context_base(
            model,
            loaders,
            dataset_name,
            tune_outputs,
            eval_outputs,
            args,
            device,
        )
        init_state = initialize_dpe_state(init_outputs, num_classes)

        dpe_alpha_values = parse_floats(args.dpe_alpha_values)
        dpe_temperature_values = parse_floats(args.dpe_temperature_values)
        dpe_momentum_values = parse_floats(args.dpe_momentum_values)
        dpe_confidence_threshold_values = parse_floats(args.dpe_confidence_threshold_values)
        dpe_time_series_weight_values = parse_floats(args.dpe_time_series_weight_values)
        dpe_evidence_weight_values = parse_floats(args.dpe_evidence_weight_values)

        tune_grid, best_tune = evaluate_dpe_grid(
            tune_outputs,
            init_state,
            dpe_alpha_values,
            dpe_temperature_values,
            dpe_momentum_values,
            dpe_confidence_threshold_values,
            dpe_time_series_weight_values,
            dpe_evidence_weight_values,
            args.selection_metric,
            args.selection_min_delta,
        )
        eval_base = evaluate_dpe_config(
            eval_outputs,
            init_state,
            {
                "alpha": 0.0,
                "temperature": 0.0,
                "momentum": 1.0,
                "confidence_threshold": 0.0,
                "time_series_weight": 1.0,
                "evidence_weight": 1.0,
            },
        )
        dpe_logits, dpe_stats = dpe_run_online(eval_outputs, init_state, best_tune)
        eval_dpe = {
            "alpha": float(best_tune.get("alpha", 0.0)),
            "temperature": float(best_tune.get("temperature", 0.0)),
            "momentum": float(best_tune.get("momentum", 1.0)),
            "confidence_threshold": float(best_tune.get("confidence_threshold", 0.0)),
            "time_series_weight": float(best_tune.get("time_series_weight", 1.0)),
            "evidence_weight": float(best_tune.get("evidence_weight", 1.0)),
            "uses_tda": False,
            **dpe_stats,
            **metrics_for_logits(dpe_logits, eval_outputs["labels"].long()),
        }
        dpe_outputs = dict(eval_outputs)
        dpe_outputs["logits"] = dpe_logits

        incontext_bundle = load_released_incontext_bundle(args, dpe_outputs, num_classes)
        train_prior = torch.tensor(summary.get("train_class_freq") or [1 for _ in range(num_classes)], dtype=torch.float32)
        train_prior = train_prior / train_prior.sum().clamp_min(1.0)
        eval_fused = evaluate_incontext_fixed(
            dpe_outputs,
            incontext_bundle["llm_probs"],
            incontext_bundle["llm_confidence"],
            incontext_bundle["llm_coverage"],
            incontext_bundle["beta_vector"],
            incontext_bundle["confidence_threshold"],
            args.offline_llm_fusion_mode,
            class_prior=train_prior,
        )
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "dpe_dual_prototype_evolving_released_incontext_fusion",
            "protocol_scope": "main",
            "uses_tda": False,
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "timecap_dpe_ema_released_incontext_v1",
                "protocol_scope": "main",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and modality embeddings",
                "dpe_stage": "class-level online EMA prototypes for time-series and text-side branches",
                "tda_stage": "none in this run; TDA is baseline-only and not used",
                "incontext_stage": "released gpt_predict_in-context predictions are loaded and fused on the test split after DPE",
                "ttt_stage": "none in this run; no gradient update is applied at test time",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": "test",
            },
            "dpe": {
                "prototype_groups": {
                    "time_series": list(DPE_REPORTED_TIME_SERIES_MODALITIES),
                    "text_side": sorted(DPE_EVIDENCE_MODALITIES),
                    "excluded_interaction_modalities": ["time_series_evidence"],
                },
                "init_splits": dpe_init_splits,
                "init_max_batches": init_max_batches,
                "init_n": int(init_outputs["labels"].shape[0]),
                "init_label_counts": label_counts(init_outputs["labels"], num_classes),
                "init_state": dpe_state_summary(init_state),
            },
            "tune_split": args.tune_split,
            "eval_split": "test",
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_features": event_context_info,
            "model": summary.get("model", {}),
            "search": {
                "dpe_alpha_values": dpe_alpha_values,
                "dpe_temperature_values": dpe_temperature_values,
                "dpe_momentum_values": dpe_momentum_values,
                "dpe_confidence_threshold_values": dpe_confidence_threshold_values,
                "dpe_time_series_weight_values": dpe_time_series_weight_values,
                "dpe_evidence_weight_values": dpe_evidence_weight_values,
                "selection_min_delta": args.selection_min_delta,
            },
            "offline_llm": incontext_bundle["summary"],
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_dpe": eval_dpe,
            "eval_fused": eval_fused,
            "eval_best": eval_fused,
            "eval_delta_from_base": {
                key: float(eval_fused[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_fused and key in eval_base
            },
            "eval_delta_from_dpe": {
                key: float(eval_fused[key] - eval_dpe[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_fused and key in eval_dpe
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "dpe_released_incontext.json"
        write_json(output, payload)
        trace_path = output.parent / f"dpe_released_{args.offline_llm_source}_{dataset_name}_test.jsonl"
        write_jsonl(trace_path, incontext_bundle["rows"])
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "trace": str(trace_path),
                    "uses_tda": False,
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_dpe": eval_dpe,
                    "eval_fused": eval_fused,
                    "eval_delta_from_base": payload["eval_delta_from_base"],
                    "eval_delta_from_dpe": payload["eval_delta_from_dpe"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "dpe_strict":
        dpe_init_splits = parse_splits(args.dpe_init_splits, datasets)
        init_max_batches = args.dpe_init_max_batches if args.dpe_init_max_batches is not None else args.max_batches
        init_outputs = concat_collected_outputs(
            [collect_outputs(model, loaders[split], device, init_max_batches) for split in dpe_init_splits]
        )
        tune_outputs = collect_outputs(model, loaders[args.tune_split], device, tune_max_batches(args))
        eval_outputs = collect_outputs(model, loaders[args.eval_split], device, eval_max_batches(args))
        tune_outputs, eval_outputs, static_base_stage, _static_base_context = apply_static_evidence_context_base(
            model,
            loaders,
            dataset_name,
            tune_outputs,
            eval_outputs,
            args,
            device,
        )
        init_state = initialize_dpe_strict_state(init_outputs, num_classes)

        strict_temperature_values = parse_floats(args.dpe_strict_temperature_values)
        strict_queue_size_values = parse_ints(args.dpe_strict_queue_size_values)
        strict_text_entropy_threshold_values = parse_floats(args.dpe_strict_text_entropy_threshold_values)
        strict_affinity_alpha_values = parse_floats(args.dpe_strict_affinity_alpha_values)
        strict_affinity_beta_values = parse_floats(args.dpe_strict_affinity_beta_values)
        strict_residual_steps_values = parse_ints(args.dpe_strict_residual_steps_values)
        strict_residual_lr_values = parse_floats(args.dpe_strict_residual_lr_values)
        strict_alignment_lambda_values = parse_floats(args.dpe_strict_alignment_lambda_values)

        tune_grid, best_tune = evaluate_dpe_strict_grid(
            tune_outputs,
            init_state,
            strict_temperature_values,
            strict_queue_size_values,
            strict_text_entropy_threshold_values,
            strict_affinity_alpha_values,
            strict_affinity_beta_values,
            strict_residual_steps_values,
            strict_residual_lr_values,
            strict_alignment_lambda_values,
            args.selection_metric,
            args.selection_min_delta,
        )
        eval_base = evaluate_dpe_strict_config(eval_outputs, init_state, {"base_row": True})
        eval_strict = evaluate_dpe_strict_config(eval_outputs, init_state, best_tune)
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "dpe_strict_paper_adapted",
            "protocol_scope": "main",
            "uses_tda": False,
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "timecap_dpe_strict_paper_adapted_v1",
                "protocol_scope": "main",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and modality embeddings",
                "dpe_stage": "DPE-paper-adapted baseline: time-series feature matches text prototypes and time-side queue prototypes; text prototypes use cumulative average; time prototypes use per-class priority queues; optional residual optimization updates prototype residuals per sample",
                "tda_stage": "none in this run; TDA is baseline-only and not used",
                "incontext_stage": "disabled",
                "ttt_stage": "single-sample prototype residual optimization only; model parameters are frozen",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "dpe_strict": {
                "paper_alignment": {
                    "textual_prototype_evolution": "cumulative average, adapted from DPE Equation (3)",
                    "visual_prototype_evolution": "time-series-side per-class priority queue, adapted from DPE visual prototype queue",
                    "prototype_inference": "time-series feature dot text prototype plus DPE affinity over time-side prototype",
                    "prototype_residual_learning": "single-sample residual optimization over prototype tensors, adapted from DPE Equations (6)-(10)",
                    "not_reproduced_exactly": [
                        "CLIP class prompt template ensemble",
                        "image augmentations used by TPT/DPE",
                        "zero-shot CLIP image/text encoder setting",
                    ],
                    "timecap_substitution": "summary_text class means initialize the textual prototypes; time_series embeddings replace visual/image embeddings",
                },
                "prototype_groups": {
                    "query_side": list(DPE_REPORTED_TIME_SERIES_MODALITIES),
                    "text_prototype_source": sorted(DPE_EVIDENCE_MODALITIES),
                    "time_queue_source": list(DPE_REPORTED_TIME_SERIES_MODALITIES),
                    "excluded_interaction_modalities": ["time_series_evidence"],
                },
                "init_splits": dpe_init_splits,
                "init_max_batches": init_max_batches,
                "init_n": int(init_outputs["labels"].shape[0]),
                "init_label_counts": label_counts(init_outputs["labels"], num_classes),
                "init_state": dpe_strict_state_summary(init_state),
            },
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_features": event_context_info,
            "model": summary.get("model", {}),
            "search": {
                "dpe_strict_temperature_values": strict_temperature_values,
                "dpe_strict_queue_size_values": strict_queue_size_values,
                "dpe_strict_text_entropy_threshold_values": strict_text_entropy_threshold_values,
                "dpe_strict_affinity_alpha_values": strict_affinity_alpha_values,
                "dpe_strict_affinity_beta_values": strict_affinity_beta_values,
                "dpe_strict_residual_steps_values": strict_residual_steps_values,
                "dpe_strict_residual_lr_values": strict_residual_lr_values,
                "dpe_strict_alignment_lambda_values": strict_alignment_lambda_values,
                "selection_min_delta": args.selection_min_delta,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_strict": eval_strict,
            "eval_best": eval_strict,
            "eval_delta": {
                key: float(eval_strict[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_strict and key in eval_base
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "dpe_strict_paper_adapted.json"
        write_json(output, payload)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "uses_tda": False,
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_strict": eval_strict,
                    "eval_delta": payload["eval_delta"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "dpe_strict_incontext":
        if args.eval_split != "test":
            raise ValueError("--method dpe_strict_incontext is fixed to --eval_split test because released in-context predictions are test-time only.")
        unsupported_fusion = {
            "cache_agreement_gate",
            "tda_or_cache_agreement_gate",
            "minority_boost_agreement_gate",
        }
        if args.offline_llm_fusion_mode in unsupported_fusion:
            raise ValueError(
                f"--method dpe_strict_incontext does not build a TDA/cache branch, so fusion mode "
                f"{args.offline_llm_fusion_mode!r} is unsupported."
            )

        dpe_init_splits = parse_splits(args.dpe_init_splits, datasets)
        init_max_batches = args.dpe_init_max_batches if args.dpe_init_max_batches is not None else args.max_batches
        init_outputs = concat_collected_outputs(
            [collect_outputs(model, loaders[split], device, init_max_batches) for split in dpe_init_splits]
        )
        tune_outputs = collect_outputs(model, loaders[args.tune_split], device, tune_max_batches(args))
        eval_outputs = collect_outputs(model, loaders["test"], device, eval_max_batches(args))
        tune_outputs, eval_outputs, static_base_stage, _static_base_context = apply_static_evidence_context_base(
            model,
            loaders,
            dataset_name,
            tune_outputs,
            eval_outputs,
            args,
            device,
        )
        init_state = initialize_dpe_strict_state(init_outputs, num_classes)

        strict_temperature_values = parse_floats(args.dpe_strict_temperature_values)
        strict_queue_size_values = parse_ints(args.dpe_strict_queue_size_values)
        strict_text_entropy_threshold_values = parse_floats(args.dpe_strict_text_entropy_threshold_values)
        strict_affinity_alpha_values = parse_floats(args.dpe_strict_affinity_alpha_values)
        strict_affinity_beta_values = parse_floats(args.dpe_strict_affinity_beta_values)
        strict_residual_steps_values = parse_ints(args.dpe_strict_residual_steps_values)
        strict_residual_lr_values = parse_floats(args.dpe_strict_residual_lr_values)
        strict_alignment_lambda_values = parse_floats(args.dpe_strict_alignment_lambda_values)

        tune_grid, best_tune = evaluate_dpe_strict_grid(
            tune_outputs,
            init_state,
            strict_temperature_values,
            strict_queue_size_values,
            strict_text_entropy_threshold_values,
            strict_affinity_alpha_values,
            strict_affinity_beta_values,
            strict_residual_steps_values,
            strict_residual_lr_values,
            strict_alignment_lambda_values,
            args.selection_metric,
            args.selection_min_delta,
        )
        eval_base = evaluate_dpe_strict_config(eval_outputs, init_state, {"base_row": True})
        if bool(best_tune.get("base_row", False)):
            raise RuntimeError("DPE-strict in-context selected a base row; true TTA reproduction requires a non-base DPE-strict configuration.")
        strict_logits, run_stats = dpe_strict_run_online(eval_outputs, init_state, best_tune)
        strict_stats = {
            "base_row": False,
            "temperature": float(best_tune.get("temperature", 0.1)),
            "queue_size": int(best_tune.get("queue_size", 3)),
            "text_entropy_threshold": float(best_tune.get("text_entropy_threshold", 0.1)),
            "affinity_alpha": float(best_tune.get("affinity_alpha", 6.0)),
            "affinity_beta": float(best_tune.get("affinity_beta", 5.0)),
            "residual_steps": int(best_tune.get("residual_steps", 1)),
            "residual_lr": float(best_tune.get("residual_lr", 5e-4)),
            "alignment_lambda": float(best_tune.get("alignment_lambda", 0.5)),
            "uses_tda": False,
            **run_stats,
        }
        eval_strict = {
            **strict_stats,
            **metrics_for_logits(strict_logits, eval_outputs["labels"].long()),
        }
        strict_outputs = dict(eval_outputs)
        strict_outputs["logits"] = strict_logits

        incontext_bundle = load_released_incontext_bundle(args, strict_outputs, num_classes)
        train_prior = torch.tensor(summary.get("train_class_freq") or [1 for _ in range(num_classes)], dtype=torch.float32)
        train_prior = train_prior / train_prior.sum().clamp_min(1.0)
        eval_fused = evaluate_incontext_fixed(
            strict_outputs,
            incontext_bundle["llm_probs"],
            incontext_bundle["llm_confidence"],
            incontext_bundle["llm_coverage"],
            incontext_bundle["beta_vector"],
            incontext_bundle["confidence_threshold"],
            args.offline_llm_fusion_mode,
            class_prior=train_prior,
        )
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "dpe_strict_paper_adapted_released_incontext_fusion",
            "protocol_scope": "main",
            "uses_tda": False,
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "timecap_dpe_strict_paper_adapted_released_incontext_v1",
                "protocol_scope": "main",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and modality embeddings",
                "dpe_stage": "DPE-paper-adapted baseline before final released in-context fusion",
                "tda_stage": "none in this run; TDA is baseline-only and not used",
                "incontext_stage": "released gpt_predict_in-context predictions are loaded and fused on the test split after dpe_strict",
                "ttt_stage": "single-sample prototype residual optimization only; model parameters are frozen",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": "test",
            },
            "dpe_strict": {
                "paper_alignment": {
                    "textual_prototype_evolution": "cumulative average, adapted from DPE Equation (3)",
                    "visual_prototype_evolution": "time-series-side per-class priority queue, adapted from DPE visual prototype queue",
                    "prototype_inference": "time-series feature dot text prototype plus DPE affinity over time-side prototype",
                    "prototype_residual_learning": "single-sample residual optimization over prototype tensors, adapted from DPE Equations (6)-(10)",
                    "not_reproduced_exactly": [
                        "CLIP class prompt template ensemble",
                        "image augmentations used by TPT/DPE",
                        "zero-shot CLIP image/text encoder setting",
                    ],
                    "timecap_substitution": "summary_text class means initialize the textual prototypes; time_series embeddings replace visual/image embeddings",
                },
                "prototype_groups": {
                    "query_side": list(DPE_REPORTED_TIME_SERIES_MODALITIES),
                    "text_prototype_source": sorted(DPE_EVIDENCE_MODALITIES),
                    "time_queue_source": list(DPE_REPORTED_TIME_SERIES_MODALITIES),
                    "excluded_interaction_modalities": ["time_series_evidence"],
                },
                "init_splits": dpe_init_splits,
                "init_max_batches": init_max_batches,
                "init_n": int(init_outputs["labels"].shape[0]),
                "init_label_counts": label_counts(init_outputs["labels"], num_classes),
                "init_state": dpe_strict_state_summary(init_state),
            },
            "tune_split": args.tune_split,
            "eval_split": "test",
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_features": event_context_info,
            "model": summary.get("model", {}),
            "search": {
                "dpe_strict_temperature_values": strict_temperature_values,
                "dpe_strict_queue_size_values": strict_queue_size_values,
                "dpe_strict_text_entropy_threshold_values": strict_text_entropy_threshold_values,
                "dpe_strict_affinity_alpha_values": strict_affinity_alpha_values,
                "dpe_strict_affinity_beta_values": strict_affinity_beta_values,
                "dpe_strict_residual_steps_values": strict_residual_steps_values,
                "dpe_strict_residual_lr_values": strict_residual_lr_values,
                "dpe_strict_alignment_lambda_values": strict_alignment_lambda_values,
                "selection_min_delta": args.selection_min_delta,
            },
            "offline_llm": incontext_bundle["summary"],
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_strict": eval_strict,
            "eval_fused": eval_fused,
            "eval_best": eval_fused,
            "eval_delta_from_base": {
                key: float(eval_fused[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_fused and key in eval_base
            },
            "eval_delta_from_strict": {
                key: float(eval_fused[key] - eval_strict[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_fused and key in eval_strict
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "dpe_strict_released_incontext.json"
        write_json(output, payload)
        trace_path = output.parent / f"dpe_strict_released_{args.offline_llm_source}_{dataset_name}_test.jsonl"
        write_jsonl(trace_path, incontext_bundle["rows"])
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "trace": str(trace_path),
                    "uses_tda": False,
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_strict": eval_strict,
                    "eval_fused": eval_fused,
                    "eval_delta_from_base": payload["eval_delta_from_base"],
                    "eval_delta_from_strict": payload["eval_delta_from_strict"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "incontext":
        if args.eval_split != "test":
            raise ValueError("--method incontext uses released TimeCAP in-context predictions and is fixed to --eval_split test.")
        unsupported_fusion = {
            "cache_agreement_gate",
            "tda_or_cache_agreement_gate",
            "minority_boost_agreement_gate",
        }
        if args.offline_llm_fusion_mode in unsupported_fusion:
            raise ValueError(
                f"--method incontext does not build a TDA/cache branch, so fusion mode "
                f"{args.offline_llm_fusion_mode!r} is unsupported."
            )
        tune_outputs = collect_outputs(model, loaders[args.tune_split], device, tune_max_batches(args))
        eval_outputs = collect_outputs(model, loaders["test"], device, eval_max_batches(args))
        tune_outputs, eval_outputs, static_base_stage, _static_base_context = apply_static_evidence_context_base(
            model,
            loaders,
            dataset_name,
            tune_outputs,
            eval_outputs,
            args,
            device,
        )
        eval_base = metrics_for_logits(eval_outputs["logits"], eval_outputs["labels"].long())

        offline_banks = load_offline_llm_prediction_banks(
            args.timecap_data_root,
            source=args.offline_llm_source,
            incontext_k=args.offline_llm_incontext_k,
        )
        source_names, source_probs, source_available, source_confidence, source_rows = offline_llm_source_probs(
            eval_outputs,
            offline_banks,
            num_classes=num_classes,
        )
        if args.offline_llm_label_confidence < 1.0:
            source_probs = smooth_offline_llm_probs(source_probs, args.offline_llm_label_confidence)
            source_confidence = torch.where(
                source_available,
                torch.max(source_probs, dim=-1).values,
                torch.zeros_like(source_confidence),
            )
        source_beta_vectors = parse_source_beta_vectors(args.offline_llm_source_beta_values, len(source_names))
        if len(source_beta_vectors) > 1:
            raise ValueError("--method incontext accepts at most one --offline_llm_source_beta_values vector.")
        source_beta = (
            torch.tensor(source_beta_vectors[0], dtype=torch.float32)
            if source_beta_vectors
            else torch.ones(len(source_names), dtype=torch.float32)
        )
        llm_probs, llm_coverage, llm_confidence = aggregate_offline_llm_sources(
            source_probs,
            source_available,
            source_confidence,
            source_beta,
        )
        incontext_rows = []
        llm_pred = torch.argmax(llm_probs, dim=-1)
        for idx, row in enumerate(source_rows):
            incontext_rows.append(
                {
                    **row,
                    "vote_count": int(source_available[idx].sum().item()),
                    "vote_probs": [float(value) for value in llm_probs[idx].tolist()],
                    "vote_confidence": float(llm_confidence[idx].item()),
                    "llm_pred": int(llm_pred[idx].item()) if float(llm_coverage[idx].item()) > 0 else None,
                }
            )

        class_beta_vectors = parse_class_beta_vectors(args.offline_llm_class_beta_values, num_classes)
        if len(class_beta_vectors) > 1:
            raise ValueError("--method incontext accepts at most one --offline_llm_class_beta_values vector.")
        if class_beta_vectors:
            beta_vector = torch.tensor(class_beta_vectors[0], dtype=torch.float32)
            scalar_beta_values: list[float] = []
        else:
            scalar_beta_values = [float(require_single_value(parse_floats(args.llm_beta_values), "--llm_beta_values"))]
            beta_vector = torch.full((num_classes,), scalar_beta_values[0], dtype=torch.float32)
        confidence_threshold = float(
            require_single_value(
                parse_floats(args.offline_llm_confidence_threshold_values),
                "--offline_llm_confidence_threshold_values",
            )
        )
        train_prior = torch.tensor(summary.get("train_class_freq") or [1 for _ in range(num_classes)], dtype=torch.float32)
        train_prior = train_prior / train_prior.sum().clamp_min(1.0)

        eval_fused = evaluate_incontext_fixed(
            eval_outputs,
            llm_probs,
            llm_confidence,
            llm_coverage,
            beta_vector,
            confidence_threshold,
            args.offline_llm_fusion_mode,
            class_prior=train_prior,
        )
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "mystructured_released_incontext_fusion",
            "protocol_scope": "main",
            "uses_tda": False,
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "mystructured_released_incontext_v1",
                "protocol_scope": "main",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and modality embeddings",
                "tda_stage": "none in this run; TDA is baseline-only and not used",
                "incontext_stage": "released gpt_predict_in-context predictions are loaded and fused on the test split",
                "ttt_stage": "none in this run; no gradient update is applied at test time",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": "test",
            },
            "eval_split": "test",
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_features": event_context_info,
            "model": summary.get("model", {}),
            "offline_llm": {
                "source": args.offline_llm_source,
                "sources": list(offline_banks),
                "loaded_predictions": {source: int(len(bank)) for source, bank in offline_banks.items()},
                "incontext_k": int(args.offline_llm_incontext_k),
                "fusion_mode": args.offline_llm_fusion_mode,
                "label_confidence": float(args.offline_llm_label_confidence),
                "fixed_beta_values": scalar_beta_values,
                "fixed_class_beta_values": class_beta_vectors,
                "fixed_source_beta_values": source_beta_vectors,
                "fixed_confidence_threshold": confidence_threshold,
                "test_coverage": float(llm_coverage.float().mean().item()),
                "test_mean_confidence": float(llm_confidence[llm_coverage > 0].mean().item())
                if bool((llm_coverage > 0).any())
                else 0.0,
            },
            "eval_base": eval_base,
            "eval_fused": eval_fused,
            "eval_best": eval_fused,
            "eval_delta": {
                key: float(eval_fused[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_fused and key in eval_base
            },
        }
        output = Path(args.output) if args.output else run_dir / "mystructured_released_incontext.json"
        write_json(output, payload)
        trace_path = output.parent / f"mystructured_released_{args.offline_llm_source}_test.jsonl"
        write_jsonl(trace_path, incontext_rows)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "trace": str(trace_path),
                    "uses_tda": False,
                    "eval_base": eval_base,
                    "eval_fused": eval_fused,
                    "eval_delta": payload["eval_delta"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    cache_splits = parse_splits(args.cache_splits, datasets)
    eval_cache_splits = parse_splits(args.eval_cache_splits or args.cache_splits, datasets)
    original_max_batches = args.max_batches
    args.max_batches = cache_max_batches(args)
    tune_cache = collect_cache(model, loaders, cache_splits, device, args)
    eval_cache = tune_cache if eval_cache_splits == cache_splits else collect_cache(model, loaders, eval_cache_splits, device, args)
    args.max_batches = original_max_batches
    tune_outputs = collect_outputs(model, loaders[args.tune_split], device, tune_max_batches(args))
    eval_output_split = "test" if main_incontext_protocol else args.eval_split
    eval_outputs = collect_outputs(model, loaders[eval_output_split], device, eval_max_batches(args))
    base_eval_metrics_before_evidence_context = metrics_for_logits(
        eval_outputs["logits"],
        eval_outputs["labels"].long(),
    )
    tune_outputs, eval_outputs, static_base_stage, _static_base_context = apply_static_evidence_context_base(
        model,
        loaders,
        dataset_name,
        tune_outputs,
        eval_outputs,
        args,
        device,
    )
    evidence_context_adapter = static_stage_adapter_summary(static_base_stage)
    test_metrics_before_tda_cache = metrics_for_logits(
        eval_outputs["logits"],
        eval_outputs["labels"].long(),
    )

    k_values = parse_ints(args.k_values)
    alpha_values = parse_floats(args.alpha_values)
    temperature_values = parse_floats(args.temperature_values)
    confidence_threshold_values = parse_floats(args.confidence_threshold_values)
    prior_tau_values = parse_floats(args.prior_tau_values)
    base_confidence_threshold_values = parse_floats(args.base_confidence_threshold_values)
    adaptive_power_values = parse_floats(args.adaptive_power_values)
    tune_exclude_self_start = None
    if args.tune_split in tune_cache.get("split_ranges", {}):
        tune_exclude_self_start = int(tune_cache["split_ranges"][args.tune_split]["start"])

    if args.method == "tda_event":
        if not str(dataset_name).startswith("finance_"):
            raise ValueError("--method tda_event is currently defined only for original TimeCAP finance datasets.")
        event_bank = load_event_context_bank(args.event_context_adapter_path)
        event_beta_values = parse_floats(args.event_context_beta_values)
        event_confidence_threshold_values = parse_floats(args.event_context_confidence_threshold_values)
        support_cache_confidence_threshold_values = (
            parse_floats(args.reliable_gate_cache_confidence_threshold_values)
            if args.reliable_gate_cache_confidence_threshold_values
            else list(event_confidence_threshold_values)
        )
        tune_event_probs, tune_event_coverage, tune_event_confidence, tune_event_rows = event_context_probs(
            tune_outputs,
            event_bank,
            num_classes=int(tune_outputs["logits"].shape[-1]),
        )
        eval_event_probs, eval_event_coverage, eval_event_confidence, eval_event_rows = event_context_probs(
            eval_outputs,
            event_bank,
            num_classes=int(eval_outputs["logits"].shape[-1]),
        )
        tune_grid_raw, best_tune_raw = evaluate_offline_llm_tda_grid(
            tune_outputs,
            tune_cache,
            tune_event_probs,
            tune_event_confidence,
            k_values,
            alpha_values,
            temperature_values,
            confidence_threshold_values,
            base_confidence_threshold_values,
            adaptive_power_values,
            args.cache_update_mode,
            prior_tau_values,
            event_beta_values,
            [],
            event_confidence_threshold_values,
            support_cache_confidence_threshold_values,
            args.event_context_fusion_mode,
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
            args.selection_metric,
            reliable_gate_cache_mode=args.reliable_gate_cache_mode,
            offline_llm_fallback_source=args.event_context_fallback_source,
        )
        best_tune_raw = select_fusion_tta_row(
            tune_grid_raw,
            args.selection_metric,
            args.selection_min_delta,
            beta_key="llm_beta",
        )
        eval_grid_raw, eval_best_by_test_raw = evaluate_offline_llm_tda_grid(
            eval_outputs,
            eval_cache,
            eval_event_probs,
            eval_event_confidence,
            k_values,
            alpha_values,
            temperature_values,
            confidence_threshold_values,
            base_confidence_threshold_values,
            adaptive_power_values,
            args.cache_update_mode,
            prior_tau_values,
            event_beta_values,
            [],
            event_confidence_threshold_values,
            support_cache_confidence_threshold_values,
            args.event_context_fusion_mode,
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
            args.selection_metric,
            reliable_gate_cache_mode=args.reliable_gate_cache_mode,
            offline_llm_fallback_source=args.event_context_fallback_source,
        )
        eval_base = evaluate_fixed(
            eval_outputs,
            eval_cache,
            {"k": 0, "alpha": 0.0, "temperature": 0.0},
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
            args.cache_update_mode,
        )
        eval_best_raw = next(
            (
                row for row in eval_grid_raw
                if row.get("k") == best_tune_raw.get("k")
                and row.get("alpha") == best_tune_raw.get("alpha")
                and row.get("temperature") == best_tune_raw.get("temperature")
                and row.get("confidence_threshold") == best_tune_raw.get("confidence_threshold")
                and row.get("base_confidence_threshold") == best_tune_raw.get("base_confidence_threshold")
                and row.get("adaptive_power") == best_tune_raw.get("adaptive_power")
                and row.get("cache_update_mode") == best_tune_raw.get("cache_update_mode")
                and row.get("prior_tau") == best_tune_raw.get("prior_tau")
                and row.get("llm_class_beta") == best_tune_raw.get("llm_class_beta")
                and row.get("llm_confidence_threshold") == best_tune_raw.get("llm_confidence_threshold")
                and row.get("reliable_gate_cache_confidence_threshold")
                == best_tune_raw.get("reliable_gate_cache_confidence_threshold")
                and row.get("offline_llm_fallback_source") == best_tune_raw.get("offline_llm_fallback_source")
                and row.get("offline_llm_fusion_mode") == best_tune_raw.get("offline_llm_fusion_mode")
            ),
            eval_best_by_test_raw,
        )
        tune_grid = rename_event_context_rows(tune_grid_raw)
        eval_grid = rename_event_context_rows(eval_grid_raw)
        best_tune = rename_event_context_row(best_tune_raw)
        eval_best = rename_event_context_row(eval_best_raw)
        eval_best_by_test = rename_event_context_row(eval_best_by_test_raw)
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "tda_event_context_adapter",
            "protocol_scope": "diagnostic",
            "static_base_stage": static_base_stage,
            "unified_tta_ttt_protocol": {
                "version": "deterministic_event_context_tta_v1",
                "protocol_scope": "diagnostic",
                "base_stage": "fixed MyStructuredModel logits after configured static base stage and embeddings",
                "tda_stage": "validation/tune selects non-LLM historical cache configuration",
                "event_context_stage": "deterministic finance event-context evidence is fused without LLM calls",
                "incontext_stage": "disabled",
                "ttt_stage": "none in this run; no gradient update is applied at test time",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "cache_splits": cache_splits,
            "eval_cache_splits": eval_cache_splits,
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_adapter": {
                "path": str(Path(args.event_context_adapter_path)),
                "data_scope": "original_timecap_finance_only",
                "llm_usage": "none_at_tta_runtime",
                "loaded_tokens": int(len(event_bank["sample_ids"])),
                "feature_dim": int(len(event_bank["feature_names"])),
                "fusion_mode": args.event_context_fusion_mode,
                "fallback_source": args.event_context_fallback_source,
                "beta_values": event_beta_values,
                "confidence_threshold_values": event_confidence_threshold_values,
                "tune_coverage": float(tune_event_coverage.mean().item()),
                "eval_coverage": float(eval_event_coverage.mean().item()),
            },
            "model": summary.get("model", {}),
            "cache": {
                "tune_n": int(tune_cache["labels"].shape[0]),
                "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
                "eval_n": int(eval_cache["labels"].shape[0]),
                "eval_label_counts": label_counts(eval_cache["labels"], num_classes),
                "tune_split_ranges": tune_cache.get("split_ranges", {}),
                "eval_split_ranges": eval_cache.get("split_ranges", {}),
                "tune_exclude_self_start": tune_exclude_self_start,
            },
            "search": {
                "k_values": k_values,
                "alpha_values": alpha_values,
                "temperature_values": temperature_values,
                "confidence_threshold_values": confidence_threshold_values,
                "base_confidence_threshold_values": base_confidence_threshold_values,
                "adaptive_power_values": adaptive_power_values,
                "cache_update_mode": args.cache_update_mode,
                "prior_tau_values": prior_tau_values,
                "event_context_beta_values": event_beta_values,
                "event_context_confidence_threshold_values": event_confidence_threshold_values,
                "reliable_gate_cache_mode": args.reliable_gate_cache_mode,
                "reliable_gate_cache_confidence_threshold_values": support_cache_confidence_threshold_values,
                "cache_logit_mode": args.cache_logit_mode,
                "cache_similarity_mode": args.cache_similarity_mode,
                "trend_similarity_weight": args.trend_similarity_weight,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_best_by_test": eval_best_by_test,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
            "eval_grid": eval_grid,
        }
        output = Path(args.output) if args.output else run_dir / "cache_tta_event_context.json"
        write_json(output, payload)
        trace_root = output.parent
        write_jsonl(trace_root / f"event_context_{args.tune_split}.jsonl", tune_event_rows)
        write_jsonl(trace_root / f"event_context_{args.eval_split}.jsonl", eval_event_rows)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                    "event_context_files": [
                        str(trace_root / f"event_context_{args.tune_split}.jsonl"),
                        str(trace_root / f"event_context_{args.eval_split}.jsonl"),
                    ],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "tda_llm_offline":
        if args.offline_llm_protocol == "test_time":
            if args.offline_llm_fusion_mode == "meta_reliability_gate":
                raise ValueError(
                    "meta_reliability_gate trains a reliability gate on tune LLM predictions, "
                    "so it is available only with --offline_llm_protocol tune_calibrated_diagnostic."
                )
            test_outputs = eval_outputs if args.eval_split == "test" else collect_outputs(
                model,
                loaders["test"],
                device,
                eval_max_batches(args),
            )
            tune_grid, best_tda_tune = evaluate_grid(
                tune_outputs,
                tune_cache,
                k_values,
                alpha_values,
                temperature_values,
                confidence_threshold_values,
                prior_tau_values,
                base_confidence_threshold_values,
                adaptive_power_values,
                args.cache_update_mode,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.selection_metric,
                args.selection_min_delta,
                exclude_self_start=tune_exclude_self_start,
            )
            test_base_metrics = evaluate_fixed(
                test_outputs,
                eval_cache,
                {"k": 0, "alpha": 0.0, "temperature": 0.0, "prior_tau": 0.0},
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.cache_update_mode,
            )
            test_tda_metrics = evaluate_fixed(
                test_outputs,
                eval_cache,
                best_tda_tune,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                str(best_tda_tune.get("cache_update_mode", args.cache_update_mode)),
            )
            offline_banks = load_offline_llm_prediction_banks(
                args.timecap_data_root,
                source=args.offline_llm_source,
                incontext_k=args.offline_llm_incontext_k,
            )
            source_names = list(offline_banks)

            llm_beta_values = parse_floats(args.llm_beta_values)
            class_beta_vectors = parse_class_beta_vectors(args.offline_llm_class_beta_values, num_classes)
            if class_beta_vectors:
                if len(class_beta_vectors) != 1:
                    raise ValueError(
                        "--offline_llm_class_beta_values must contain exactly one vector in the main "
                        "test-time in-context protocol."
                    )
                scalar_beta_values: list[float] = []
            else:
                scalar_beta_values = [
                    float(require_single_value(llm_beta_values, "--llm_beta_values"))
                ]
            source_beta_vectors = parse_source_beta_vectors(
                args.offline_llm_source_beta_values,
                len(source_names),
            )
            if len(source_beta_vectors) > 1:
                raise ValueError(
                    "--offline_llm_source_beta_values must contain at most one vector in the main "
                    "test-time in-context protocol."
                )
            offline_confidence_threshold_values = [
                float(
                    require_single_value(
                        parse_floats(args.offline_llm_confidence_threshold_values),
                        "--offline_llm_confidence_threshold_values",
                    )
                )
            ]
            support_cache_confidence_threshold_values = (
                [
                    float(
                        require_single_value(
                            parse_floats(args.reliable_gate_cache_confidence_threshold_values),
                            "--reliable_gate_cache_confidence_threshold_values",
                        )
                    )
                ]
                if args.reliable_gate_cache_confidence_threshold_values
                else list(offline_confidence_threshold_values)
            )
            source_names, test_source_probs, test_source_available, test_source_confidence, _ = offline_llm_source_probs(
                test_outputs,
                offline_banks,
                num_classes=int(test_outputs["logits"].shape[-1]),
            )
            test_llm_probs, test_llm_coverage, test_llm_confidence, test_llm_rows = offline_llm_vote_probs(
                test_outputs,
                offline_banks,
                num_classes=int(test_outputs["logits"].shape[-1]),
            )
            test_llm_probs, test_llm_confidence = smooth_offline_llm_bundle(
                test_llm_probs,
                test_llm_confidence,
                args.offline_llm_label_confidence,
            )
            if args.offline_llm_label_confidence < 1.0:
                test_source_probs = smooth_offline_llm_probs(test_source_probs, args.offline_llm_label_confidence)
                test_source_confidence = torch.where(
                    test_source_available,
                    torch.max(test_source_probs, dim=-1).values,
                    torch.zeros_like(test_source_confidence),
                )

            test_grid, test_best = evaluate_offline_llm_tda_grid(
                test_outputs,
                eval_cache,
                test_llm_probs,
                test_llm_confidence,
                [int(best_tda_tune.get("k", 0))],
                [float(best_tda_tune.get("alpha", 0.0))],
                [float(best_tda_tune.get("temperature", 0.0))],
                [float(best_tda_tune.get("confidence_threshold", 0.0))],
                [float(best_tda_tune.get("base_confidence_threshold", 1.0))],
                [float(best_tda_tune.get("adaptive_power", 1.0))],
                str(best_tda_tune.get("cache_update_mode", args.cache_update_mode)),
                [float(best_tda_tune.get("prior_tau", 0.0))],
                scalar_beta_values,
                class_beta_vectors,
                offline_confidence_threshold_values,
                support_cache_confidence_threshold_values,
                args.offline_llm_fusion_mode,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.selection_metric,
                source_names=source_names,
                source_probs=test_source_probs,
                source_available=test_source_available,
                source_confidence=test_source_confidence,
                source_beta_vectors=source_beta_vectors,
                reliable_gate_cache_mode=args.reliable_gate_cache_mode,
                offline_llm_fallback_source=args.offline_llm_fallback_source,
            )
            test_time_incontext_tta = {
                "enabled": True,
                "protocol": "test_time",
                "protocol_scope": "main",
                "split": "test",
                "source": args.offline_llm_source,
                "sources": list(offline_banks),
                "fusion_mode": args.offline_llm_fusion_mode,
                "incontext_k": int(args.offline_llm_incontext_k),
                "loaded_predictions": {source: int(len(bank)) for source, bank in offline_banks.items()},
                "label_confidence": float(args.offline_llm_label_confidence),
                "fixed_beta_values": scalar_beta_values,
                "fixed_class_beta_values": class_beta_vectors,
                "fixed_source_beta_values": source_beta_vectors,
                "fixed_confidence_threshold": float(offline_confidence_threshold_values[0]),
                "fixed_support_cache_confidence_threshold": float(support_cache_confidence_threshold_values[0]),
                "fallback_source": args.offline_llm_fallback_source,
                "reliable_gate_cache_mode": args.reliable_gate_cache_mode,
                "test_coverage": float(test_llm_coverage.mean().item()),
                "test_mean_confidence": float(test_llm_confidence[test_llm_coverage > 0].mean().item())
                if bool((test_llm_coverage > 0).any())
                else 0.0,
                "llm_selection_usage": "none; LLM/in-context predictions are not loaded for tune/val",
            }
            payload = {
                "dataset": dataset_name,
                "run_dir": str(run_dir),
                "checkpoint": str(checkpoint_path),
                "method": "test_time_incontext_tta",
                "protocol_scope": "main",
                "static_base_stage": static_base_stage,
                "unified_tta_ttt_protocol": {
                    "version": "test_time_incontext_tta_v2",
                    "protocol_scope": "main",
                    "base_stage": "fixed MyStructuredModel logits after configured static base stage and embeddings",
                    "evidence_context_stage": (
                        "post-hoc deterministic evidence-context expert is trained on train labels "
                        "and mixed with base logits by validation selection before TDA/cache"
                    ),
                    "tda_stage": "validation/tune selects non-LLM historical cache configuration",
                    "incontext_stage": "offline in-context predictions are loaded and fused on the test split only",
                    "ttt_stage": "none in this run; no gradient update is applied at test time",
                    "llm_training_usage": "none",
                    "validation_llm_usage": "none",
                    "incontext_split": "test",
                },
                "cache_splits": cache_splits,
                "test_cache_splits": eval_cache_splits,
                "tune_split": args.tune_split,
                "test_split": "test",
                "selection_metric": args.selection_metric,
                "summary_text_embeddings": summary_info,
                "model": summary.get("model", {}),
                "cache": {
                    "tune_n": int(tune_cache["labels"].shape[0]),
                    "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
                    "test_cache_n": int(eval_cache["labels"].shape[0]),
                    "test_cache_label_counts": label_counts(eval_cache["labels"], num_classes),
                    "tune_split_ranges": tune_cache.get("split_ranges", {}),
                    "test_cache_split_ranges": eval_cache.get("split_ranges", {}),
                    "tune_exclude_self_start": tune_exclude_self_start,
                },
                "search": {
                    "k_values": k_values,
                    "alpha_values": alpha_values,
                    "temperature_values": temperature_values,
                    "confidence_threshold_values": confidence_threshold_values,
                    "base_confidence_threshold_values": base_confidence_threshold_values,
                    "adaptive_power_values": adaptive_power_values,
                    "cache_update_mode": args.cache_update_mode,
                    "prior_tau_values": prior_tau_values,
                    "selection_min_delta": args.selection_min_delta,
                    "offline_llm_protocol": args.offline_llm_protocol,
                    "offline_llm_fusion_mode": args.offline_llm_fusion_mode,
                    "offline_llm_label_confidence": float(args.offline_llm_label_confidence),
                    "offline_llm_confidence_threshold_values": offline_confidence_threshold_values,
                    "reliable_gate_cache_confidence_threshold_values": support_cache_confidence_threshold_values,
                    "offline_llm_fallback_source": args.offline_llm_fallback_source,
                    "reliable_gate_cache_mode": args.reliable_gate_cache_mode,
                    "cache_logit_mode": args.cache_logit_mode,
                    "cache_similarity_mode": args.cache_similarity_mode,
                    "trend_similarity_weight": args.trend_similarity_weight,
                },
                "offline_llm": test_time_incontext_tta,
                "test_time_incontext_tta": test_time_incontext_tta,
                "evidence_context_adapter": evidence_context_adapter,
                "best_tune": best_tda_tune,
                "best_tda_tune": best_tda_tune,
                "base_test_metrics_before_evidence_context": base_eval_metrics_before_evidence_context,
                "test_metrics_before_tda_cache": test_metrics_before_tda_cache,
                "base_test_metrics_before_incontext_tta": test_base_metrics,
                "test_tda_metrics_before_incontext_tta": test_tda_metrics,
                "test_metrics": test_best,
                "test_delta": {
                    key: float(test_best[key] - test_base_metrics[key])
                    for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                    if key in test_best and key in test_base_metrics
                },
                "test_tda_delta": {
                    key: float(test_tda_metrics[key] - test_base_metrics[key])
                    for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                    if key in test_tda_metrics and key in test_base_metrics
                },
                "tune_grid": tune_grid,
                "test_grid": test_grid,
            }
            output = Path(args.output) if args.output else run_dir / f"cache_tta_llm_offline_{args.offline_llm_source}.json"
            write_json(output, payload)
            trace_root = output.parent
            test_trace = trace_root / f"offline_llm_{args.offline_llm_source}_test.jsonl"
            write_jsonl(test_trace, test_llm_rows)
            print(
                json.dumps(
                    {
                        "saved": str(output),
                        "protocol_scope": "main",
                        "best_tda_tune": best_tda_tune,
                        "base_test_metrics_before_incontext_tta": test_base_metrics,
                        "test_tda_metrics_before_incontext_tta": test_tda_metrics,
                        "test_metrics": test_best,
                        "test_time_incontext_tta": test_time_incontext_tta,
                        "offline_llm_trace": str(test_trace),
                    },
                    ensure_ascii=True,
                    allow_nan=True,
                    indent=2,
                )
            )
            return

        llm_beta_values = parse_floats(args.llm_beta_values)
        offline_banks = load_offline_llm_prediction_banks(
            args.timecap_data_root,
            source=args.offline_llm_source,
            incontext_k=args.offline_llm_incontext_k,
        )
        source_names, tune_source_probs, tune_source_available, tune_source_confidence, _ = offline_llm_source_probs(
            tune_outputs,
            offline_banks,
            num_classes=int(tune_outputs["logits"].shape[-1]),
        )
        eval_source_names, eval_source_probs, eval_source_available, eval_source_confidence, _ = offline_llm_source_probs(
            eval_outputs,
            offline_banks,
            num_classes=int(eval_outputs["logits"].shape[-1]),
        )
        diagnostic_tune_incontext_probs, diagnostic_tune_incontext_coverage, diagnostic_tune_incontext_confidence, diagnostic_tune_incontext_rows = offline_llm_vote_probs(
            tune_outputs,
            offline_banks,
            num_classes=int(tune_outputs["logits"].shape[-1]),
        )
        eval_llm_probs, eval_llm_coverage, eval_llm_confidence, eval_llm_rows = offline_llm_vote_probs(
            eval_outputs,
            offline_banks,
            num_classes=int(eval_outputs["logits"].shape[-1]),
        )
        diagnostic_tune_incontext_probs, diagnostic_tune_incontext_confidence = smooth_offline_llm_bundle(
            diagnostic_tune_incontext_probs,
            diagnostic_tune_incontext_confidence,
            args.offline_llm_label_confidence,
        )
        eval_llm_probs, eval_llm_confidence = smooth_offline_llm_bundle(
            eval_llm_probs,
            eval_llm_confidence,
            args.offline_llm_label_confidence,
        )
        if args.offline_llm_label_confidence < 1.0 and tune_source_probs is not None:
            tune_source_probs = smooth_offline_llm_probs(tune_source_probs, args.offline_llm_label_confidence)
            eval_source_probs = smooth_offline_llm_probs(eval_source_probs, args.offline_llm_label_confidence)
            tune_source_confidence = torch.where(
                tune_source_available,
                torch.max(tune_source_probs, dim=-1).values,
                torch.zeros_like(tune_source_confidence),
            )
            eval_source_confidence = torch.where(
                eval_source_available,
                torch.max(eval_source_probs, dim=-1).values,
                torch.zeros_like(eval_source_confidence),
            )
        num_classes = int(tune_outputs["logits"].shape[-1])
        class_beta_vectors = parse_class_beta_vectors(args.offline_llm_class_beta_values, num_classes)
        source_beta_vectors = parse_source_beta_vectors(args.offline_llm_source_beta_values, len(source_names))
        offline_confidence_threshold_values = parse_floats(args.offline_llm_confidence_threshold_values)
        support_cache_confidence_threshold_values = (
            parse_floats(args.reliable_gate_cache_confidence_threshold_values)
            if args.reliable_gate_cache_confidence_threshold_values
            else list(offline_confidence_threshold_values)
        )
        if args.offline_llm_fusion_mode == "meta_reliability_gate":
            if args.offline_llm_source == "all":
                source_beta = (
                    torch.tensor(source_beta_vectors[0], dtype=torch.float32)
                    if source_beta_vectors
                    else torch.ones(len(source_names), dtype=torch.float32)
                )
                diagnostic_tune_incontext_probs, _diagnostic_tune_incontext_coverage, diagnostic_tune_incontext_confidence = aggregate_offline_llm_sources(
                    tune_source_probs,
                    tune_source_available,
                    tune_source_confidence,
                    source_beta,
                )
                eval_llm_probs, _eval_llm_coverage, eval_llm_confidence = aggregate_offline_llm_sources(
                    eval_source_probs,
                    eval_source_available,
                    eval_source_confidence,
                    source_beta,
                )
            if len(k_values) != 1 or len(alpha_values) != 1 or len(temperature_values) != 1 or len(confidence_threshold_values) != 1 or len(prior_tau_values) != 1:
                raise ValueError("meta_reliability_gate expects single fixed TDA/cache values.")
            if len(offline_confidence_threshold_values) != 1:
                raise ValueError("meta_reliability_gate expects a single offline LLM confidence threshold.")
            config = {
                "k": int(k_values[0]),
                "alpha": float(alpha_values[0]),
                "temperature": float(temperature_values[0]),
                "confidence_threshold": float(confidence_threshold_values[0]),
                "prior_tau": float(prior_tau_values[0]),
            }
            tune_grid, best_tune, eval_grid, eval_best_by_test = evaluate_meta_reliability_gate(
                tune_outputs,
                tune_cache,
                eval_outputs,
                eval_cache,
                diagnostic_tune_incontext_probs,
                torch.where(
                    diagnostic_tune_incontext_confidence >= float(offline_confidence_threshold_values[0]),
                    diagnostic_tune_incontext_confidence,
                    torch.zeros_like(diagnostic_tune_incontext_confidence),
                ),
                eval_llm_probs,
                torch.where(
                    eval_llm_confidence >= float(offline_confidence_threshold_values[0]),
                    eval_llm_confidence,
                    torch.zeros_like(eval_llm_confidence),
                ),
                config,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.reliable_gate_cache_mode,
                args.meta_gate_steps,
                args.meta_gate_lr,
                args.meta_gate_l2,
                args.meta_gate_init_bias,
                args.meta_gate_min_train_available,
            )
        else:
            tune_grid, best_tune = evaluate_offline_llm_tda_grid(
                tune_outputs,
                tune_cache,
                diagnostic_tune_incontext_probs,
                diagnostic_tune_incontext_confidence,
                k_values,
                alpha_values,
                temperature_values,
                confidence_threshold_values,
                base_confidence_threshold_values,
                adaptive_power_values,
                args.cache_update_mode,
                prior_tau_values,
                llm_beta_values,
                class_beta_vectors,
                offline_confidence_threshold_values,
                support_cache_confidence_threshold_values,
                args.offline_llm_fusion_mode,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.selection_metric,
                source_names=source_names,
                source_probs=tune_source_probs,
                source_available=tune_source_available,
                source_confidence=tune_source_confidence,
                source_beta_vectors=source_beta_vectors,
                reliable_gate_cache_mode=args.reliable_gate_cache_mode,
                offline_llm_fallback_source=args.offline_llm_fallback_source,
            )
            eval_grid, eval_best_by_test = evaluate_offline_llm_tda_grid(
                eval_outputs,
                eval_cache,
                eval_llm_probs,
                eval_llm_confidence,
                k_values,
                alpha_values,
                temperature_values,
                confidence_threshold_values,
                base_confidence_threshold_values,
                adaptive_power_values,
                args.cache_update_mode,
                prior_tau_values,
                llm_beta_values,
                class_beta_vectors,
                offline_confidence_threshold_values,
                support_cache_confidence_threshold_values,
                args.offline_llm_fusion_mode,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.selection_metric,
                source_names=eval_source_names,
                source_probs=eval_source_probs,
                source_available=eval_source_available,
                source_confidence=eval_source_confidence,
                source_beta_vectors=source_beta_vectors,
                reliable_gate_cache_mode=args.reliable_gate_cache_mode,
                offline_llm_fallback_source=args.offline_llm_fallback_source,
            )
        eval_base = evaluate_tda_llm_fixed(
            eval_outputs,
            eval_cache,
            torch.zeros_like(eval_llm_probs),
            {
                "k": k_values[0],
                "alpha": 0.0,
                "temperature": temperature_values[0],
                "confidence_threshold": 0.0,
                "prior_tau": 0.0,
                "llm_beta": 0.0,
            },
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
        )
        eval_best = next(
            (
                row for row in eval_grid
                if row.get("k") == best_tune.get("k")
                and row.get("alpha") == best_tune.get("alpha")
                and row.get("temperature") == best_tune.get("temperature")
                and row.get("confidence_threshold") == best_tune.get("confidence_threshold")
                and row.get("base_confidence_threshold") == best_tune.get("base_confidence_threshold")
                and row.get("adaptive_power") == best_tune.get("adaptive_power")
                and row.get("cache_update_mode") == best_tune.get("cache_update_mode")
                and row.get("prior_tau") == best_tune.get("prior_tau")
                and row.get("llm_class_beta") == best_tune.get("llm_class_beta")
                and row.get("llm_source_beta") == best_tune.get("llm_source_beta")
                and row.get("llm_confidence_threshold") == best_tune.get("llm_confidence_threshold")
                and row.get("reliable_gate_cache_confidence_threshold") == best_tune.get("reliable_gate_cache_confidence_threshold")
                and row.get("offline_llm_fallback_source") == best_tune.get("offline_llm_fallback_source")
            ),
            eval_best_by_test,
        )
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "tda_llm_offline_fusion",
            "protocol_scope": "diagnostic",
            "static_base_stage": static_base_stage,
            "cache_splits": cache_splits,
            "eval_cache_splits": eval_cache_splits,
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "offline_llm": {
                "protocol": "tune_calibrated_diagnostic",
                "protocol_scope": "diagnostic",
                "source": args.offline_llm_source,
                "sources": list(offline_banks),
                "fusion_mode": args.offline_llm_fusion_mode,
                "incontext_k": int(args.offline_llm_incontext_k),
                "loaded_predictions": {source: int(len(bank)) for source, bank in offline_banks.items()},
                "beta_values": llm_beta_values,
                "class_beta_values": class_beta_vectors,
                "source_beta_values": source_beta_vectors,
                "confidence_threshold_values": offline_confidence_threshold_values,
                "reliable_gate_cache_confidence_threshold_values": support_cache_confidence_threshold_values,
                "label_confidence": float(args.offline_llm_label_confidence),
                "reliable_gate_cache_mode": args.reliable_gate_cache_mode,
                "fallback_source": args.offline_llm_fallback_source,
            },
            "model": summary.get("model", {}),
            "cache": {
                "tune_n": int(tune_cache["labels"].shape[0]),
                "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
                "eval_n": int(eval_cache["labels"].shape[0]),
                "eval_label_counts": label_counts(eval_cache["labels"], num_classes),
                "tune_split_ranges": tune_cache.get("split_ranges", {}),
                "eval_split_ranges": eval_cache.get("split_ranges", {}),
                "tune_exclude_self_start": tune_exclude_self_start,
            },
            "search": {
                "k_values": k_values,
                "alpha_values": alpha_values,
                "temperature_values": temperature_values,
                "confidence_threshold_values": confidence_threshold_values,
                "base_confidence_threshold_values": base_confidence_threshold_values,
                "adaptive_power_values": adaptive_power_values,
                "cache_update_mode": args.cache_update_mode,
                "prior_tau_values": prior_tau_values,
                "offline_llm_protocol": args.offline_llm_protocol,
                "llm_beta_values": llm_beta_values,
                "offline_llm_fusion_mode": args.offline_llm_fusion_mode,
                "offline_llm_label_confidence": float(args.offline_llm_label_confidence),
                "reliable_gate_cache_mode": args.reliable_gate_cache_mode,
                "reliable_gate_cache_confidence_threshold_values": support_cache_confidence_threshold_values,
                "offline_llm_fallback_source": args.offline_llm_fallback_source,
                "meta_gate_steps": int(args.meta_gate_steps),
                "meta_gate_lr": float(args.meta_gate_lr),
                "meta_gate_l2": float(args.meta_gate_l2),
                "meta_gate_init_bias": float(args.meta_gate_init_bias),
                "meta_gate_min_train_available": int(args.meta_gate_min_train_available),
                "cache_logit_mode": args.cache_logit_mode,
                "cache_similarity_mode": args.cache_similarity_mode,
                "trend_similarity_weight": args.trend_similarity_weight,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_best_by_test": eval_best_by_test,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
            "eval_grid": eval_grid,
        }
        output = Path(args.output) if args.output else run_dir / f"cache_tta_llm_offline_{args.offline_llm_source}.json"
        write_json(output, payload)
        trace_root = output.parent
        diagnostic_tune_trace = trace_root / f"diagnostic_llm_{args.offline_llm_source}_{args.tune_split}.jsonl"
        diagnostic_eval_trace = trace_root / f"diagnostic_llm_{args.offline_llm_source}_{args.eval_split}.jsonl"
        write_jsonl(diagnostic_tune_trace, diagnostic_tune_incontext_rows)
        write_jsonl(diagnostic_eval_trace, eval_llm_rows)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "protocol_scope": "diagnostic",
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "tda_llm":
        env_candidates = []
        custom_env = os.getenv("TIMECAP_ENV_FILE")
        if custom_env:
            env_candidates.append(Path(custom_env))
        env_candidates.extend([Path.cwd() / ".env", REPO_ROOT / ".env"])
        load_env_files(env_candidates)

        llm_beta_values = parse_floats(args.llm_beta_values)
        raw_summary_bank = load_timecap_summary_text_bank(
            args.timecap_data_root,
            datasets=(dataset_name,),
            max_chars=args.llm_summary_chars,
        )
        records_by_id = {str(record["sample_id"]): record for record in records}
        llm_base_url = args.llm_base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        llm_model = args.llm_model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        llm_api_key = args.llm_api_key or os.getenv(args.llm_api_key_env, "")
        if not args.llm_dry_run and not llm_api_key:
            raise RuntimeError(f"Missing API key. Set {args.llm_api_key_env} or pass --llm-api-key.")

        if args.offline_llm_protocol == "test_time":
            test_outputs = eval_outputs if args.eval_split == "test" else collect_outputs(
                model,
                loaders["test"],
                device,
                eval_max_batches(args),
            )
            tune_grid, best_tda_tune = evaluate_grid(
                tune_outputs,
                tune_cache,
                k_values,
                alpha_values,
                temperature_values,
                confidence_threshold_values,
                prior_tau_values,
                base_confidence_threshold_values,
                adaptive_power_values,
                args.cache_update_mode,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.selection_metric,
                args.selection_min_delta,
                exclude_self_start=tune_exclude_self_start,
            )
            test_base_metrics = evaluate_fixed(
                test_outputs,
                eval_cache,
                {"k": 0, "alpha": 0.0, "temperature": 0.0, "prior_tau": 0.0},
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.cache_update_mode,
            )
            test_tda_metrics = evaluate_fixed(
                test_outputs,
                eval_cache,
                best_tda_tune,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                str(best_tda_tune.get("cache_update_mode", args.cache_update_mode)),
            )
            fixed_llm_beta = float(require_single_value(parse_floats(args.llm_beta_values), "--llm_beta_values"))
            test_llm_logits, test_llm_rows = llm_onehot_logits(
                test_outputs,
                eval_cache,
                {},
                records_by_id,
                raw_summary_bank,
                args,
                class_names,
                llm_base_url,
                llm_api_key,
                llm_model,
                dataset_name,
                exclude_self_start=None,
            )
            test_metrics = evaluate_tda_llm_fixed(
                test_outputs,
                eval_cache,
                test_llm_logits,
                {
                    **best_tda_tune,
                    "llm_beta": fixed_llm_beta,
                },
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
            )
            test_time_incontext_tta = {
                "enabled": True,
                "protocol": "test_time",
                "protocol_scope": "main",
                "split": "test",
                "source": "online_llm",
                "prompt_mode": args.llm_prompt_mode,
                "prompt_style": args.llm_prompt_style,
                "prompt_strategy": args.llm_prompt_strategy,
                "summary_chars": args.llm_summary_chars,
                "example_k": args.llm_example_k,
                "retrieval_pool_k": args.llm_retrieval_pool_k,
                "prompt_temperature": args.llm_prompt_temperature,
                "fixed_beta": fixed_llm_beta,
                "model": llm_model,
                "temperature": args.llm_temperature,
                "top_p": args.llm_top_p,
                "max_tokens": args.llm_max_tokens,
                "thinking_type": args.llm_thinking_type,
                "dry_run": bool(args.llm_dry_run),
                "test_coverage": float((test_llm_logits.sum(dim=-1) > 0).float().mean().item()),
                "llm_selection_usage": "none; online LLM in-context prompts are not run for tune/val",
            }
            payload = {
                "dataset": dataset_name,
                "run_dir": str(run_dir),
                "checkpoint": str(checkpoint_path),
                "method": "test_time_incontext_tta_online",
                "protocol_scope": "main",
                "static_base_stage": static_base_stage,
                "unified_tta_ttt_protocol": {
                    "version": "test_time_incontext_tta_v1",
                    "protocol_scope": "main",
                    "base_stage": "fixed MyStructuredModel logits after configured static base stage and embeddings",
                    "tda_stage": "validation/tune selects non-LLM historical cache configuration",
                    "incontext_stage": "online in-context predictions are generated and fused on the test split only",
                    "ttt_stage": "none in this run; no gradient update is applied at test time",
                    "llm_training_usage": "none",
                    "validation_llm_usage": "none",
                    "incontext_split": "test",
                },
                "cache_splits": cache_splits,
                "test_cache_splits": eval_cache_splits,
                "tune_split": args.tune_split,
                "test_split": "test",
                "selection_metric": args.selection_metric,
                "summary_text_embeddings": summary_info,
                "llm": test_time_incontext_tta,
                "model": summary.get("model", {}),
                "cache": {
                    "tune_n": int(tune_cache["labels"].shape[0]),
                    "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
                    "test_cache_n": int(eval_cache["labels"].shape[0]),
                    "test_cache_label_counts": label_counts(eval_cache["labels"], num_classes),
                    "tune_split_ranges": tune_cache.get("split_ranges", {}),
                    "test_cache_split_ranges": eval_cache.get("split_ranges", {}),
                    "tune_exclude_self_start": tune_exclude_self_start,
                },
                "search": {
                    "k_values": k_values,
                    "alpha_values": alpha_values,
                    "temperature_values": temperature_values,
                    "confidence_threshold_values": confidence_threshold_values,
                    "base_confidence_threshold_values": base_confidence_threshold_values,
                    "adaptive_power_values": adaptive_power_values,
                    "cache_update_mode": args.cache_update_mode,
                    "prior_tau_values": prior_tau_values,
                    "selection_min_delta": args.selection_min_delta,
                    "offline_llm_protocol": args.offline_llm_protocol,
                    "llm_beta_values": [fixed_llm_beta],
                    "cache_logit_mode": args.cache_logit_mode,
                    "cache_similarity_mode": args.cache_similarity_mode,
                    "trend_similarity_weight": args.trend_similarity_weight,
                },
                "test_time_incontext_tta": test_time_incontext_tta,
                "best_tune": best_tda_tune,
                "best_tda_tune": best_tda_tune,
                "base_test_metrics_before_incontext_tta": test_base_metrics,
                "test_tda_metrics_before_incontext_tta": test_tda_metrics,
                "test_metrics": test_metrics,
                "test_delta": {
                    key: float(test_metrics[key] - test_base_metrics[key])
                    for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                    if key in test_metrics and key in test_base_metrics
                },
                "test_tda_delta": {
                    key: float(test_tda_metrics[key] - test_base_metrics[key])
                    for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                    if key in test_tda_metrics and key in test_base_metrics
                },
                "tune_grid": tune_grid,
            }

            output = Path(args.output) if args.output else run_dir / "cache_tta_llm_summary.json"
            write_json(output, payload)
            llm_trace_root = output.parent
            test_trace = llm_trace_root / "llm_prompts_test.jsonl"
            write_jsonl(test_trace, test_llm_rows)
            print(
                json.dumps(
                    {
                        "saved": str(output),
                        "protocol_scope": "main",
                        "best_tda_tune": best_tda_tune,
                        "base_test_metrics_before_incontext_tta": test_base_metrics,
                        "test_tda_metrics_before_incontext_tta": test_tda_metrics,
                        "test_metrics": test_metrics,
                        "test_time_incontext_tta": test_time_incontext_tta,
                        "llm_prompt_file": str(test_trace),
                    },
                    ensure_ascii=True,
                    allow_nan=True,
                    indent=2,
                )
            )
            return

        diagnostic_tune_incontext_logits, diagnostic_tune_incontext_rows = llm_onehot_logits(
            tune_outputs,
            tune_cache,
            {},
            records_by_id,
            raw_summary_bank,
            args,
            class_names,
            llm_base_url,
            llm_api_key,
            llm_model,
            dataset_name,
            exclude_self_start=tune_exclude_self_start,
        )
        eval_llm_logits, eval_llm_rows = llm_onehot_logits(
            eval_outputs,
            eval_cache,
            {},
            records_by_id,
            raw_summary_bank,
            args,
            class_names,
            llm_base_url,
            llm_api_key,
            llm_model,
            dataset_name,
            exclude_self_start=None,
        )

        tune_grid, best_tune = evaluate_tda_llm_grid(
            tune_outputs,
            tune_cache,
            diagnostic_tune_incontext_logits,
            k_values,
            alpha_values,
            temperature_values,
            confidence_threshold_values,
            base_confidence_threshold_values,
            adaptive_power_values,
            args.cache_update_mode,
            prior_tau_values,
            llm_beta_values,
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
            args.selection_metric,
            exclude_self_start=tune_exclude_self_start,
        )
        eval_base = evaluate_tda_llm_fixed(
            eval_outputs,
            eval_cache,
            eval_llm_logits,
            {
                "k": 0,
                "alpha": 0.0,
                "temperature": 0.05,
                "confidence_threshold": 0.0,
                "prior_tau": 0.0,
                "llm_beta": 0.0,
            },
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
        )
        eval_best = evaluate_tda_llm_fixed(
            eval_outputs,
            eval_cache,
            eval_llm_logits,
            best_tune,
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
        )
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "tda_llm_incontext_fusion",
            "protocol_scope": "diagnostic",
            "static_base_stage": static_base_stage,
            "cache_splits": cache_splits,
            "eval_cache_splits": eval_cache_splits,
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "llm": {
                "protocol": "tune_calibrated_diagnostic",
                "protocol_scope": "diagnostic",
                "prompt_mode": args.llm_prompt_mode,
                "prompt_style": args.llm_prompt_style,
                "prompt_strategy": args.llm_prompt_strategy,
                "summary_chars": args.llm_summary_chars,
                "example_k": args.llm_example_k,
                "retrieval_pool_k": args.llm_retrieval_pool_k,
                "prompt_temperature": args.llm_prompt_temperature,
                "beta_values": llm_beta_values,
                "base_url": llm_base_url,
                "model": llm_model,
                "temperature": args.llm_temperature,
                "top_p": args.llm_top_p,
                "max_tokens": args.llm_max_tokens,
                "thinking_type": args.llm_thinking_type,
                "dry_run": bool(args.llm_dry_run),
            },
            "model": summary.get("model", {}),
            "cache": {
                "tune_n": int(tune_cache["labels"].shape[0]),
                "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
                "eval_n": int(eval_cache["labels"].shape[0]),
                "eval_label_counts": label_counts(eval_cache["labels"], num_classes),
                "tune_split_ranges": tune_cache.get("split_ranges", {}),
                "eval_split_ranges": eval_cache.get("split_ranges", {}),
                "tune_exclude_self_start": tune_exclude_self_start,
            },
            "search": {
                "k_values": k_values,
                "alpha_values": alpha_values,
                "temperature_values": temperature_values,
                "confidence_threshold_values": confidence_threshold_values,
                "prior_tau_values": prior_tau_values,
                "offline_llm_protocol": args.offline_llm_protocol,
                "llm_beta_values": llm_beta_values,
                "cache_logit_mode": args.cache_logit_mode,
                "cache_similarity_mode": args.cache_similarity_mode,
                "trend_similarity_weight": args.trend_similarity_weight,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
        }

        output = Path(args.output) if args.output else run_dir / "cache_tta_llm_summary.json"
        write_json(output, payload)
        llm_trace_root = output.parent
        diagnostic_tune_trace = llm_trace_root / f"diagnostic_llm_prompts_{args.tune_split}.jsonl"
        diagnostic_eval_trace = llm_trace_root / f"diagnostic_llm_prompts_{args.eval_split}.jsonl"
        write_jsonl(diagnostic_tune_trace, diagnostic_tune_incontext_rows)
        write_jsonl(diagnostic_eval_trace, eval_llm_rows)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "protocol_scope": "diagnostic",
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                    "llm_prompt_files": [
                        str(diagnostic_tune_trace),
                        str(diagnostic_eval_trace),
                    ],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    tune_grid, best_tune = evaluate_grid(
        tune_outputs,
        tune_cache,
        k_values,
        alpha_values,
        temperature_values,
        confidence_threshold_values,
        prior_tau_values,
        base_confidence_threshold_values,
        adaptive_power_values,
        args.cache_update_mode,
        args.cache_logit_mode,
        args.cache_similarity_mode,
        args.trend_similarity_weight,
        args.selection_metric,
        args.selection_min_delta,
        exclude_self_start=tune_exclude_self_start,
    )
    eval_base = evaluate_fixed(
        eval_outputs,
        eval_cache,
        {"k": 0, "alpha": 0.0, "temperature": 0.0},
        args.cache_logit_mode,
        args.cache_similarity_mode,
        args.trend_similarity_weight,
        args.cache_update_mode,
    )
    eval_best = evaluate_fixed(
        eval_outputs,
        eval_cache,
        best_tune,
        args.cache_logit_mode,
        args.cache_similarity_mode,
        args.trend_similarity_weight,
        args.cache_update_mode,
    )
    payload = {
        "dataset": dataset_name,
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "method": "tda_style_historical_cache_tta",
        "protocol_scope": "main",
        "static_base_stage": static_base_stage,
        "unified_tta_ttt_protocol": {
            "version": "historical_cache_tta_v1",
            "protocol_scope": "main",
            "base_stage": "fixed MyStructuredModel logits after configured static base stage and embeddings",
            "tda_stage": "validation/tune selects non-LLM historical cache configuration",
            "incontext_stage": "disabled",
            "ttt_stage": "none in this run; no gradient update is applied at test time",
            "llm_training_usage": "none",
            "validation_llm_usage": "none",
            "incontext_split": None,
        },
        "cache_splits": cache_splits,
        "eval_cache_splits": eval_cache_splits,
        "tune_split": args.tune_split,
        "eval_split": args.eval_split,
        "selection_metric": args.selection_metric,
        "summary_text_embeddings": summary_info,
        "model": summary.get("model", {}),
        "cache": {
            "tune_n": int(tune_cache["labels"].shape[0]),
            "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
            "eval_n": int(eval_cache["labels"].shape[0]),
            "eval_label_counts": label_counts(eval_cache["labels"], num_classes),
            "tune_split_ranges": tune_cache.get("split_ranges", {}),
            "eval_split_ranges": eval_cache.get("split_ranges", {}),
            "tune_exclude_self_start": tune_exclude_self_start,
        },
        "search": {
            "k_values": k_values,
            "alpha_values": alpha_values,
            "temperature_values": temperature_values,
            "confidence_threshold_values": confidence_threshold_values,
            "prior_tau_values": prior_tau_values,
            "base_confidence_threshold_values": base_confidence_threshold_values,
            "adaptive_power_values": adaptive_power_values,
            "cache_update_mode": args.cache_update_mode,
            "cache_logit_mode": args.cache_logit_mode,
            "cache_similarity_mode": args.cache_similarity_mode,
            "trend_similarity_weight": args.trend_similarity_weight,
            "selection_min_delta": args.selection_min_delta,
        },
        "best_tune": best_tune,
        "eval_base": eval_base,
        "eval_best": eval_best,
        "eval_delta": {
            key: float(eval_best[key] - eval_base[key])
            for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
            if key in eval_best and key in eval_base
        },
        "tune_grid": tune_grid,
    }

    output = Path(args.output) if args.output else run_dir / "cache_tta_summary.json"
    write_json(output, payload)
    print(json.dumps({"saved": str(output), "best_tune": best_tune, "eval_base": eval_base, "eval_best": eval_best, "eval_delta": payload["eval_delta"]}, ensure_ascii=True, allow_nan=True, indent=2))


if __name__ == "__main__":
    main()
