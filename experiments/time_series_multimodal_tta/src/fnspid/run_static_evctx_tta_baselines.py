from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_ROOT = EXPERIMENT_ROOT / "runs_fnspid_structured"
DEFAULT_EVAL_SCRIPT = Path(__file__).with_name("ttt_structured_only.py")
DEFAULT_PYTHON = Path("/disk/dengjiehui/conda/envs/TimeCAP38/bin/python")

DATASET_RUN_NAMES = {
    "finance_sp500": "expdoc_v1_finance_sp500_phase_summary_tokenxf_e30_seed2026",
    "finance_nikkei": "expdoc_v1_finance_nikkei_phase_summary_tokenxf_e30_seed2026",
    "weather_ny": "expdoc_v1_weather_ny_phase_summary_tokenxf_e30_seed2026",
    "weather_sf": "expdoc_v1_weather_sf_phase_summary_tokenxf_e30_seed2026",
    "weather_hs": "expdoc_v1_weather_hs_phase_summary_tokenxf_e30_seed2026",
    "healthcare_mortality": "expdoc_v1_healthcare_mortality_phase_summary_tokenxf_e30_seed2026",
    "healthcare_positive": "expdoc_v1_healthcare_positive_phase_summary_tokenxf_e30_seed2026",
}

FINANCE_DATASETS = {"finance_sp500", "finance_nikkei"}


@dataclass(frozen=True)
class BaselineSpec:
    key: str
    family: str
    output_name: str
    method: str
    extra_args: tuple[str, ...] = ()
    finance_only: bool = False


BASELINE_SPECS = (
    BaselineSpec(
        key="tda_cache",
        family="TDA cache",
        output_name="cache_tta_static_evctx_base.json",
        method="tda",
        extra_args=(
            "--k_values", "1,3,5,10,20",
            "--alpha_values", "0,0.25,0.5,1,2",
            "--temperature_values", "0.05,0.1,0.2",
            "--confidence_threshold_values", "0.0",
            "--cache_logit_mode", "prior_log_probs",
            "--cache_similarity_mode", "fused",
            "--selection_min_delta", "0.02",
        ),
    ),
    BaselineSpec(
        key="finance_event_context",
        family="finance event-context",
        output_name="cache_tta_event_context_static_evctx_base.json",
        method="tda_event",
        extra_args=(
            "--k_values", "5,10,20",
            "--alpha_values", "0,0.25,0.5,1",
            "--temperature_values", "0.1,0.2",
            "--confidence_threshold_values", "0.0,0.5",
            "--cache_logit_mode", "probs",
            "--cache_similarity_mode", "fused",
            "--event_context_beta_values", "0.0,0.25,0.5,0.75",
            "--event_context_confidence_threshold_values", "0.0,0.55",
            "--reliable_gate_cache_confidence_threshold_values", "0.0,0.5",
            "--event_context_fusion_mode", "support_routed_reliability_mixture",
            "--selection_min_delta", "0.01",
        ),
        finance_only=True,
    ),
    BaselineSpec(
        key="lora_ttt",
        family="LoRA-TTT",
        output_name="lora_ttt_timecap_adapted_static_evctx_base.json",
        method="lora_ttt",
        extra_args=(
            "--lora_ttt_episode", "sample",
            "--lora_ttt_steps_values", "1",
            "--lora_ttt_lr_values", "0.0005",
            "--lora_ttt_rank_values", "16",
            "--lora_ttt_alpha_values", "16",
            "--lora_ttt_last_layers_values", "2",
            "--lora_ttt_scope", "price_encoder",
            "--lora_ttt_loss_values", "mem,reconstruction,combined",
            "--lora_ttt_mem_weight_values", "1.0",
            "--lora_ttt_reconstruction_weight_values", "1.0",
            "--lora_ttt_mask_ratio_values", "0.3",
            "--lora_ttt_num_views_values", "1",
            "--lora_ttt_confident_fraction_values", "1.0",
            "--lora_ttt_reconstruction_target", "pooled",
            "--lora_ttt_weight_decay", "0.0",
            "--lora_ttt_grad_clip", "4.0",
            "--selection_min_delta", "0.0",
        ),
    ),
    BaselineSpec(
        key="ntta",
        family="NTTA classification",
        output_name="noisy_tta_timecap_adapted_classification_static_evctx_base.json",
        method="noisy_tta",
        extra_args=(
            "--ntta_fusion_values", "confidence_smoothing",
            "--selection_min_delta", "0.0",
        ),
    ),
    BaselineSpec(
        key="ttrv",
        family="TTRV",
        output_name="ttrv_timecap_adapted_static_evctx_base.json",
        method="ttrv",
        extra_args=("--selection_min_delta", "0.0"),
    ),
    BaselineSpec(
        key="tpt",
        family="TPT",
        output_name="tpt_entropy_minimization_static_evctx_base.json",
        method="tpt",
    ),
    BaselineSpec(
        key="dpe_strict",
        family="DPE-strict",
        output_name="dpe_strict_paper_adapted_static_evctx_base.json",
        method="dpe_strict",
        extra_args=("--selection_min_delta", "0.0"),
    ),
    BaselineSpec(
        key="batclip",
        family="BATCLIP adapted",
        output_name="batclip_bimodal_online_tta_static_evctx_base.json",
        method="batclip",
        extra_args=(
            "--batclip_adapter", "linear",
            "--batclip_steps_values", "1",
            "--batclip_lr_values", "0.0",
            "--batclip_momentum_values", "0.9,0.95",
            "--batclip_confidence_threshold_values", "0.0,0.6,0.75",
            "--batclip_alignment_weight_values", "0.25,0.5,1.0",
            "--batclip_entropy_weight_values", "0.0,0.25",
            "--batclip_kl_weight_values", "0.25,0.5",
            "--batclip_queue_size_values", "8",
            "--batclip_temperature_values", "0.1,0.2",
            "--batclip_text_source", "summary_text",
            "--selection_min_delta", "0.0",
        ),
    ),
    BaselineSpec(
        key="vq_ttt",
        family="VQ-TTT adapted",
        output_name="vq_ttt_timecap_adapted_static_evctx_base.json",
        method="vq_ttt",
        extra_args=(
            "--vq_ttt_filter", "fft_low_rank",
            "--vq_ttt_rank_values", "4",
            "--vq_ttt_steps_values", "1",
            "--vq_ttt_lr_values", "0.01",
            "--vq_ttt_lora_rank_values", "0",
            "--vq_ttt_lora_alpha_values", "0.0",
            "--vq_ttt_lora_layers", "none",
            "--vq_ttt_entropy_weight_values", "1.0",
            "--vq_ttt_consistency_weight_values", "0.25",
            "--vq_ttt_reconstruction_weight_values", "0.01",
            "--vq_ttt_num_views_values", "1",
            "--vq_ttt_max_filter_delta", "0.25",
            "--selection_min_delta", "0.0",
        ),
    ),
    BaselineSpec(
        key="sda",
        family="SDA adapted",
        output_name="sda_synthetic_domain_alignment_static_evctx_base.json",
        method="sda",
        extra_args=(
            "--sda_generator", "bootstrap",
            "--sda_num_synthetic_per_class_values", "16",
            "--sda_noise_std_values", "0.05,0.1",
            "--sda_warp_strength_values", "0.25",
            "--sda_alpha_values", "0.25,0.5,1.0",
            "--sda_temperature_values", "0.1,0.2",
            "--sda_transform_strength_values", "0.25,0.5",
            "--sda_mix_diffusion_weight_values", "0.0,0.25",
            "--selection_min_delta", "0.0",
        ),
    ),
    BaselineSpec(
        key="released_incontext",
        family="released in-context",
        output_name="mystructured_released_incontext_static_evctx_base.json",
        method="incontext",
    ),
    BaselineSpec(
        key="tda_released_incontext",
        family="TDA + released in-context",
        output_name="cache_tta_llm_offline_incontext_static_evctx_base.json",
        method="tda_llm_offline",
        extra_args=(
            "--k_values", "10",
            "--alpha_values", "0.1",
            "--temperature_values", "0.05",
            "--confidence_threshold_values", "0.67",
            "--cache_logit_mode", "prior_log_probs",
            "--cache_similarity_mode", "fused",
            "--offline_llm_protocol", "test_time",
            "--offline_llm_fusion_mode", "minority_boost_agreement_gate",
            "--offline_llm_label_confidence", "0.85",
            "--offline_llm_confidence_threshold_values", "0.67",
            "--reliable_gate_cache_confidence_threshold_values", "0.67",
            "--offline_llm_fallback_source", "tda",
            "--selection_min_delta", "0.0",
        ),
    ),
)


def parse_csv_filter(value: str | None, allowed: set[str]) -> set[str] | None:
    if not value:
        return None
    selected = {item.strip() for item in value.split(",") if item.strip()}
    unknown = selected - allowed
    if unknown:
        raise ValueError(f"Unknown values: {sorted(unknown)}")
    return selected or None


def selected_datasets(value: str | None) -> list[str]:
    selected = parse_csv_filter(value, set(DATASET_RUN_NAMES))
    return [name for name in DATASET_RUN_NAMES if selected is None or name in selected]


def selected_specs(value: str | None) -> list[BaselineSpec]:
    selected = parse_csv_filter(value, {spec.key for spec in BASELINE_SPECS})
    return [spec for spec in BASELINE_SPECS if selected is None or spec.key in selected]


def python_executable(value: str | None) -> str:
    if value:
        return value
    env_value = os.environ.get("TIMECAP_PYTHON")
    if env_value:
        return env_value
    if DEFAULT_PYTHON.exists():
        return str(DEFAULT_PYTHON)
    return sys.executable


def build_command(
    python: str,
    eval_script: Path,
    run_dir: Path,
    output_path: Path,
    spec: BaselineSpec,
) -> list[str]:
    return [
        python,
        str(eval_script),
        "--method",
        spec.method,
        "--run_dir",
        str(run_dir),
        "--static_base_stage",
        "evidence_context_adapter",
        "--output",
        str(output_path),
        *spec.extra_args,
    ]


def iter_jobs(args: argparse.Namespace):
    datasets = selected_datasets(args.datasets)
    specs = selected_specs(args.baselines)
    for dataset in datasets:
        run_name = DATASET_RUN_NAMES[dataset]
        run_dir = args.runs_root / run_name
        for spec in specs:
            if spec.finance_only and dataset not in FINANCE_DATASETS:
                continue
            yield dataset, spec, run_dir, run_dir / spec.output_name


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run all TTA baselines with BaseF1 fixed to MyStructuredModel + static evidence-context adapter."
    )
    parser.add_argument("--runs_root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--eval_script", type=Path, default=DEFAULT_EVAL_SCRIPT)
    parser.add_argument("--python", default=None)
    parser.add_argument("--datasets", default=None, help="Comma-separated dataset keys.")
    parser.add_argument("--baselines", default=None, help="Comma-separated baseline keys.")
    parser.add_argument("--rerun_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    args = parser.parse_args()

    python = python_executable(args.python)
    exit_code = 0
    for dataset, spec, run_dir, output_path in iter_jobs(args):
        cmd = build_command(python, args.eval_script, run_dir, output_path, spec)
        status = "missing"
        if output_path.exists() and not args.rerun_existing:
            status = "present"
        print(f"[{dataset}] {spec.family} -> {output_path.name} ({status})", flush=True)
        print(shlex.join(cmd), flush=True)
        if status == "present" or args.dry_run:
            continue
        if not run_dir.exists():
            print(f"missing run_dir: {run_dir}", file=sys.stderr, flush=True)
            exit_code = 1
            if args.stop_on_error:
                return exit_code
            continue
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(
                f"failed: dataset={dataset} baseline={spec.key} exit={result.returncode}",
                file=sys.stderr,
                flush=True,
            )
            exit_code = result.returncode
            if args.stop_on_error:
                return exit_code
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
