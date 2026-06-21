from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from .common import LABEL_NAMES, REPO_ROOT, read_jsonl, write_json
    from .train_structured_only import (
        MyStructuredModel,
        build_datasets,
        classification_metrics,
        collate_to_device,
        load_event_context_feature_bank,
        load_summary_text_embedding_bank,
        parse_price_features,
        refresh_retrieval_memory,
    )
except ImportError:
    from common import LABEL_NAMES, REPO_ROOT, read_jsonl, write_json
    from train_structured_only import (
        MyStructuredModel,
        build_datasets,
        classification_metrics,
        collate_to_device,
        load_event_context_feature_bank,
        load_summary_text_embedding_bank,
        parse_price_features,
        refresh_retrieval_memory,
    )


DEFAULT_INPUT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "fnspid"
    / "fnspid_strict_v3_react_cleanbody_all_prevday_notools_compact.jsonl"
)
DEFAULT_RUN_ROOT = REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_fnspid_structured"
DEFAULT_OUTPUT = DEFAULT_RUN_ROOT / "fnspid_strict_v3_cleanbody_subset_eval.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained FNSPID structured models on article-body subsets.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--run_root", default=str(DEFAULT_RUN_ROOT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--runs",
        nargs="+",
        default=[
            "fnspid_strict_v3_cleanbody_price_only_e50_seed2020",
            "fnspid_strict_v3_cleanbody_event_timeline_e50_seed2020",
            "fnspid_strict_v3_cleanbody_structured_gate_e50_seed2020",
        ],
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    return parser.parse_args()


class ModelArgs:
    pass


def choose_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment; refusing to fall back to CPU.")
    return torch.device("cuda")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_checkpoint(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def model_args_from_summary(summary: dict[str, Any]) -> ModelArgs:
    model_cfg = summary.get("model", {}) if isinstance(summary.get("model"), dict) else {}
    cfg = ModelArgs()
    cfg.evidence_mode = model_cfg.get("evidence_mode", summary.get("evidence_mode", "none"))
    cfg.event_mode = model_cfg.get("event_mode", summary.get("event_mode", "none"))
    cfg.frequency_mode = model_cfg.get("frequency_mode", summary.get("frequency_mode", "none"))
    cfg.fusion_mode = model_cfg.get("fusion_mode", summary.get("fusion_mode", "append"))
    cfg.timeseries_tokenizer = model_cfg.get(
        "timeseries_tokenizer",
        summary.get("timeseries_tokenizer", model_cfg.get("patch_encoder", summary.get("patch_encoder", "daily"))),
    )
    cfg.patch_encoder = cfg.timeseries_tokenizer
    cfg.patch_len = int(model_cfg.get("patch_len", summary.get("patch_len", 16)) or 16)
    cfg.patch_stride = int(model_cfg.get("patch_stride", summary.get("patch_stride", 8)) or 8)
    cfg.phase_period = int(model_cfg.get("phase_period", summary.get("phase_period", 5)) or 5)
    cfg.d_model = int(model_cfg.get("d_model", summary.get("d_model", 64)) or 64)
    cfg.n_heads = int(model_cfg.get("n_heads", summary.get("n_heads", 4)) or 4)
    cfg.layers = int(model_cfg.get("layers", summary.get("layers", 1)) or 1)
    cfg.dropout = float(model_cfg.get("dropout", summary.get("dropout", 0.1)) or 0.1)
    cfg.event_text_embedding_dim = int(model_cfg.get("event_text_embedding_dim", 0) or 0)
    cfg.summary_text_mode = model_cfg.get("summary_text_mode", summary.get("summary_text_mode", "none"))
    cfg.summary_text_embedding_dim = int(model_cfg.get("summary_text_embedding_dim", 0) or 0)
    cfg.event_context_mode = model_cfg.get("event_context_mode", summary.get("event_context_mode", "none"))
    cfg.event_context_dim = int(model_cfg.get("event_context_dim", 0) or 0)
    cfg.gate_context = model_cfg.get("gate_context", "self")
    cfg.gate_floor = float(model_cfg.get("gate_floor", 0.0) or 0.0)
    cfg.gate_init_bias = float(model_cfg.get("gate_init_bias", 0.0) or 0.0)
    return cfg


def sample_has_any_usable_body(record: dict[str, Any]) -> bool:
    for news in record.get("news_texts", []) or []:
        body = news.get("article_body")
        if isinstance(body, dict) and body.get("usable"):
            return True
    return False


def sample_selected_has_article_body(record: dict[str, Any]) -> bool:
    for news in record.get("enriched_news_texts", []) or []:
        if news.get("enriched_text_source") == "article_body_pool":
            return True
    return False


def sample_selected_all_title(record: dict[str, Any]) -> bool:
    selected = record.get("enriched_news_texts", []) or []
    return bool(selected) and all(news.get("enriched_text_source") != "article_body_pool" for news in selected)


def evaluate_indices(
    model: MyStructuredModel,
    dataset,
    indices: list[int],
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    if not indices:
        return {"n": 0, "accuracy": math.nan, "f1_macro": math.nan, "f1_micro": math.nan, "auroc": math.nan}
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, drop_last=False)
    model.eval()
    trues, preds, probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            x_price, evidence, events, labels = collate_to_device(batch, device)
            logits = model(x_price, evidence, events)
            prob = F.softmax(logits, dim=-1)
            trues.append(labels.detach().cpu())
            preds.append(torch.argmax(prob, dim=-1).detach().cpu())
            probs.append(prob.detach().cpu())
    return classification_metrics(
        torch.cat(trues).numpy(),
        torch.cat(preds).numpy(),
        torch.cat(probs).numpy(),
    )


def main() -> None:
    args = parse_args()
    device = choose_device()
    records = list(read_jsonl(Path(args.input)))
    if not records:
        raise RuntimeError(f"No records in {args.input}")
    top_k = len(records[0]["evidence_state"]["evidence"])

    run_root = Path(args.run_root)
    output: dict[str, Any] = {
        "input": str(Path(args.input)),
        "run_root": str(run_root),
        "subsets": {},
        "runs": {},
    }

    # Build dataset statistics from the same records as training. Price feature
    # selection is currently identical across the target runs, but we keep the
    # lookup inside the loop in case future ablations differ.
    for run_name in args.runs:
        run_dir = run_root / run_name
        summary_path = run_dir / "summary.json"
        checkpoint_path = run_dir / "best_model.pth"
        if not summary_path.exists() or not checkpoint_path.exists():
            output["runs"][run_name] = {"error": "missing summary.json or best_model.pth"}
            continue
        summary = load_json(summary_path)
        price_features = tuple(summary.get("price_features") or parse_price_features("all"))
        cfg = model_args_from_summary(summary)
        summary_info = summary.get("summary_text_embeddings", {}) if isinstance(summary.get("summary_text_embeddings"), dict) else {}
        summary_bank, summary_dim, _loaded_summary_info = load_summary_text_embedding_bank(
            summary_info.get("path") if cfg.summary_text_mode != "none" else None
        )
        if summary_dim:
            cfg.summary_text_embedding_dim = summary_dim
        event_context_info = (
            summary.get("event_context_features", {}) if isinstance(summary.get("event_context_features"), dict) else {}
        )
        event_context_bank, event_context_dim, _loaded_event_context_info = load_event_context_feature_bank(
            event_context_info.get("path") if cfg.event_context_mode != "none" else None
        )
        if event_context_dim:
            cfg.event_context_dim = event_context_dim
        class_names = tuple(summary.get("class_names") or LABEL_NAMES)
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
        train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=False, drop_last=False)
        test_dataset = datasets["test"]

        model = MyStructuredModel(cfg, top_k=top_k, num_price_features=len(price_features)).float().to(device)
        model.load_state_dict(load_checkpoint(checkpoint_path, device), strict=True)
        refresh_retrieval_memory(model, train_loader, device)

        subset_indices = {
            "full_test": list(range(len(test_dataset.records))),
            "any_usable_body": [
                idx for idx, record in enumerate(test_dataset.records) if sample_has_any_usable_body(record)
            ],
            "selected_article_body": [
                idx for idx, record in enumerate(test_dataset.records) if sample_selected_has_article_body(record)
            ],
            "selected_title_only": [
                idx for idx, record in enumerate(test_dataset.records) if sample_selected_all_title(record)
            ],
        }
        if not output["subsets"]:
            output["subsets"] = {
                name: {
                    "n": len(indices),
                    "sample_ids": [test_dataset.records[idx]["sample_id"] for idx in indices],
                }
                for name, indices in subset_indices.items()
            }
        output["runs"][run_name] = {
            "summary_test_metrics": summary.get("test_metrics", {}),
            "config": {
                "evidence_mode": cfg.evidence_mode,
                "event_mode": cfg.event_mode,
                "fusion_mode": cfg.fusion_mode,
                "price_features": list(price_features),
            },
            "subset_metrics": {
                name: evaluate_indices(model, test_dataset, indices, device, args.batch_size)
                for name, indices in subset_indices.items()
            },
        }

    write_json(Path(args.output), output)
    print(json.dumps(output, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
