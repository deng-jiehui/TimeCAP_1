from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from model_structured_evidence import TimeCAPStructuredEvidenceModel
from structured_evidence_dataset import (
    REPO_ROOT,
    StructuredEvidenceTimeCAPDataset,
    evidence_config_kwargs,
)
from train_structured_evidence import random_patch_mask, reconstruction_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate structured evidence TimeCAP with test-time training.")
    parser.add_argument("--source_summary", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output_root", default=str(REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_weather_encoder"))
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--split", choices=["VAL", "TEST"], default="TEST")

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=2026)

    parser.add_argument("--ttt_steps", type=int, default=1)
    parser.add_argument("--ttt_lr", type=float, default=1e-4)
    parser.add_argument("--ttt_weight_decay", type=float, default=0.0)
    parser.add_argument("--ttt_mask_ratio", type=float, default=0.3)
    parser.add_argument("--update_scope", choices=["layernorm", "gate", "layernorm_gate", "reconstruction_head"], default="layernorm")
    parser.add_argument("--online", action="store_true", default=False)
    parser.add_argument("--max_batches", type=int, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for TTT; refusing to fall back to CPU.")
    return torch.device("cuda")


def load_source(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing source summary: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def source_checkpoint(summary_path: Path, args) -> Path:
    if args.checkpoint:
        return Path(args.checkpoint)
    return summary_path.parent / "best_model.pth"


def dataset_from_summary(summary: dict, split: str) -> StructuredEvidenceTimeCAPDataset:
    data = summary["data"]
    return StructuredEvidenceTimeCAPDataset(
        dataset=summary["dataset"],
        flag=split,
        data_root=Path(data["data_root"]),
        evidence_root=Path(data["evidence_root"]),
        evidence_variant=data["evidence_variant"],
        top_k=int(data["top_k"]),
    )


def build_model(summary: dict, dataset, device: torch.device):
    model_cfg = summary["model"]
    configs = SimpleNamespace(
        task_name="classification",
        seq_len=dataset.seq_len,
        pred_len=0,
        enc_in=dataset.num_feature,
        num_class=len(dataset.class_names),
        d_model=int(model_cfg["d_model"]),
        n_heads=int(model_cfg["n_heads"]),
        e_layers=int(model_cfg["e_layers"]),
        d_ff=int(model_cfg["d_ff"]),
        dropout=float(model_cfg["dropout"]),
        factor=1,
        output_attention=False,
        activation="gelu",
        evidence_layers=int(model_cfg.get("evidence_layers", 1)),
        patch_encoder=model_cfg.get("patch_encoder", "patch"),
        phase_period=model_cfg.get("phase_period"),
        evidence_mode=model_cfg.get("evidence_mode", "structured"),
        fusion_mode=model_cfg.get("fusion_mode", "append"),
        freq_mode=model_cfg.get("freq_mode", "none"),
        **evidence_config_kwargs(summary["dataset"], int(summary["data"]["top_k"])),
    )
    model = TimeCAPStructuredEvidenceModel(configs, device=device).float().to(device)
    return model, configs


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    metrics = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro")),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "auroc": float("nan"),
    }
    try:
        if y_prob.ndim == 2 and y_prob.shape[1] == 2:
            metrics["auroc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        elif y_prob.ndim == 2 and y_prob.shape[1] > 2:
            metrics["auroc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        metrics["auroc"] = float("nan")
    return metrics


def collect_prediction(model, batch_x_time, batch_evidence):
    with torch.no_grad():
        logits, _ = model(batch_x_time, batch_evidence)
        prob = F.softmax(logits, dim=1)
    return torch.argmax(prob, dim=1).detach().cpu(), prob.detach().cpu()


def evaluate_no_ttt(model, loader, device: torch.device, max_batches: int | None = None) -> dict:
    model.eval()
    trues, preds, probs = [], [], []
    with torch.no_grad():
        for batch_idx, (batch_x_time, batch_evidence, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch_x_time = batch_x_time.float().to(device)
            batch_evidence = {key: value.to(device) for key, value in batch_evidence.items()}
            logits, _ = model(batch_x_time, batch_evidence)
            prob = F.softmax(logits, dim=1)
            trues.append(labels.long().cpu())
            preds.append(torch.argmax(prob, dim=1).cpu())
            probs.append(prob.cpu())
    return classification_metrics(torch.cat(trues).numpy(), torch.cat(preds).numpy(), torch.cat(probs).numpy())


def trainable_names(scope: str) -> tuple[str, ...]:
    if scope == "layernorm":
        return ("norm",)
    if scope == "gate":
        return ("fusion_gate",)
    if scope == "layernorm_gate":
        return ("norm", "fusion_gate")
    if scope == "reconstruction_head":
        return ("reconstruction_head",)
    raise ValueError(f"Unsupported update_scope: {scope}")


def configure_trainable(model, scope: str):
    allowed = trainable_names(scope)
    selected = []
    for name, param in model.named_parameters():
        trainable = any(key in name for key in allowed)
        param.requires_grad_(trainable)
        if trainable:
            selected.append(name)
    if not selected:
        raise RuntimeError(f"No trainable parameters selected by scope={scope}")
    return selected


def adapt_batch(model, batch_x_time, batch_evidence, args, device: torch.device) -> list[float]:
    selected = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(selected, lr=args.ttt_lr, weight_decay=args.ttt_weight_decay)
    losses = []
    model.eval()
    for _ in range(args.ttt_steps):
        optimizer.zero_grad(set_to_none=True)
        patch_num = model._patch_targets(model._normalize_time(batch_x_time)).shape[1]
        patch_mask = random_patch_mask(batch_x_time.shape[0], model.enc_in, patch_num, args.ttt_mask_ratio, device)
        _, _, recon = model(batch_x_time, batch_evidence, patch_mask=patch_mask, return_reconstruction=True)
        loss = reconstruction_loss(recon)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def evaluate_with_ttt(model, source_state, loader, args, device: torch.device) -> tuple[dict, dict]:
    trues, preds, probs = [], [], []
    losses = []
    selected_names = configure_trainable(model, args.update_scope)
    if not args.online:
        model.load_state_dict(source_state, strict=False)
        configure_trainable(model, args.update_scope)

    for batch_idx, (batch_x_time, batch_evidence, labels) in enumerate(loader):
        if args.max_batches is not None and batch_idx >= args.max_batches:
            break
        if not args.online:
            model.load_state_dict(source_state, strict=False)
            configure_trainable(model, args.update_scope)
        batch_x_time = batch_x_time.float().to(device)
        batch_evidence = {key: value.to(device) for key, value in batch_evidence.items()}
        losses.extend(adapt_batch(model, batch_x_time, batch_evidence, args, device))
        pred, prob = collect_prediction(model, batch_x_time, batch_evidence)
        trues.append(labels.long().cpu())
        preds.append(pred)
        probs.append(prob)

    metrics = classification_metrics(torch.cat(trues).numpy(), torch.cat(preds).numpy(), torch.cat(probs).numpy())
    info = {
        "selected_parameter_count": int(sum(param.numel() for param in model.parameters() if param.requires_grad)),
        "selected_parameter_names": selected_names[:40],
        "mean_ttt_loss": float(np.mean(losses)) if losses else float("nan"),
        "num_ttt_updates": len(losses),
    }
    return metrics, info


def run_dir_for(args, source_summary: Path) -> Path:
    if args.run_name:
        return Path(args.output_root) / args.run_name
    return Path(args.output_root) / (
        f"{source_summary.parent.name}_ttt_{args.update_scope}"
        f"_steps{args.ttt_steps}_lr{args.ttt_lr:g}_mr{args.ttt_mask_ratio:g}"
    )


def metric_delta(current: dict, baseline: dict) -> dict:
    out = {}
    for key in ("accuracy", "f1_micro", "f1_macro", "auroc"):
        if key in current and key in baseline:
            out[key] = float(current[key] - baseline[key])
    return out


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device()
    source_summary_path = Path(args.source_summary)
    summary = load_source(source_summary_path)
    checkpoint = source_checkpoint(source_summary_path, args)

    dataset = dataset_from_summary(summary, args.split)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    model, configs = build_model(summary, dataset, device)
    state = torch.load(checkpoint, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    source_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    no_ttt_metrics = evaluate_no_ttt(model, loader, device, max_batches=args.max_batches)
    ttt_metrics, ttt_info = evaluate_with_ttt(model, source_state, loader, args, device)
    baseline_metrics = summary.get("test_metrics") if args.split == "TEST" else summary.get("best_val_metrics")

    run_dir = run_dir_for(args, source_summary_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": summary["dataset"],
        "method": "structured_evidence_ttt",
        "source_summary": str(source_summary_path),
        "checkpoint": str(checkpoint),
        "split": args.split,
        "device": str(device),
        "ttt": {
            "steps": args.ttt_steps,
            "lr": args.ttt_lr,
            "weight_decay": args.ttt_weight_decay,
            "mask_ratio": args.ttt_mask_ratio,
            "update_scope": args.update_scope,
            "online": args.online,
            **ttt_info,
        },
        "load_state": {
            "missing_keys": missing,
            "unexpected_keys": unexpected,
        },
        "source_no_ttt_metrics": no_ttt_metrics,
        "ttt_metrics": ttt_metrics,
        "source_summary_metrics": baseline_metrics,
        "delta_vs_source_summary": metric_delta(ttt_metrics, baseline_metrics) if baseline_metrics else None,
        "delta_vs_no_ttt": metric_delta(ttt_metrics, no_ttt_metrics),
    }
    (run_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=True), encoding="utf-8")
    print(json.dumps({"saved": str(run_dir / "summary.json"), "ttt_metrics": ttt_metrics, "delta_vs_no_ttt": report["delta_vs_no_ttt"]}, ensure_ascii=True, allow_nan=True))


if __name__ == "__main__":
    main()
