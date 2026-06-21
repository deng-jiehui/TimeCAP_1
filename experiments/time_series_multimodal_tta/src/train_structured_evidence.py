from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from model_retrieval_evidence import TimeCAPRetrievalEvidenceModel
from model_structured_evidence import TimeCAPStructuredEvidenceModel
from structured_evidence_dataset import (
    REPO_ROOT,
    StructuredEvidenceTimeCAPDataset,
    evidence_config_kwargs,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train TimeCAP with structured evidence embeddings.")
    parser.add_argument("--dataset", default="weather_ny")
    parser.add_argument("--data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--evidence_root", default=str(REPO_ROOT / "artifacts" / "evidence_states"))
    parser.add_argument("--evidence_variant", default="heuristic_v1")
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--output_root", default=str(REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_weather_encoder"))
    parser.add_argument(
        "--baseline_summary",
        default=None,
        help="Existing TimeCAP summary.json to cite instead of rerunning the baseline.",
    )
    parser.add_argument(
        "--baseline_target",
        choices=["encoder", "time", "text", "in_context"],
        default="in_context",
        help="Which TimeCAP reproduction row to use as the primary comparison target.",
    )

    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--loss_type", choices=["weighted", "naive"], default="weighted")
    parser.add_argument("--grad_clip", type=float, default=4.0)
    parser.add_argument("--recon_weight", type=float, default=0.0)
    parser.add_argument("--mask_ratio", type=float, default=0.3)

    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--e_layers", type=int, default=1)
    parser.add_argument("--d_ff", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--evidence_layers", type=int, default=1)
    parser.add_argument("--patch_encoder", choices=["patch", "phase"], default="patch")
    parser.add_argument("--phase_period", type=int, default=None)
    parser.add_argument("--evidence_mode", choices=["structured", "none"], default="structured")
    parser.add_argument("--fusion_mode", choices=["append", "gate_append"], default="append")
    parser.add_argument("--freq_mode", choices=["none", "token"], default="none")
    parser.add_argument("--retrieval_mode", choices=["none", "memory"], default="none")
    parser.add_argument("--retrieval_top_k", type=int, default=4)
    parser.add_argument("--retrieval_temperature", type=float, default=0.2)
    parser.add_argument("--refresh_memory_each_epoch", action="store_true", default=False)

    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda"], default="cuda")
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment; refusing to fall back to CPU.")
    return torch.device("cuda")


def default_baseline_summary(dataset: str) -> Path | None:
    reproduction_root = REPO_ROOT / "artifacts" / "reproduction"
    if (reproduction_root / "encoder_metrics.csv").exists() or (reproduction_root / "combined_metrics.csv").exists():
        return reproduction_root
    return None


def _relative_path(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path)


def _float_or_nan(value: str | None) -> float:
    if value is None or value == "":
        return float("nan")
    return float(value)


def _metrics_from_csv_row(row: dict[str, str]) -> dict:
    return {
        "n": int(float(row["n"])),
        "accuracy": _float_or_nan(row.get("accuracy")),
        "f1_micro": _float_or_nan(row.get("f1_micro")),
        "f1_macro": _float_or_nan(row.get("f1_macro")),
        "auroc": _float_or_nan(row.get("auroc")),
    }


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _row_for(rows: list[dict[str, str]], dataset: str, method: str) -> dict[str, str] | None:
    for row in rows:
        if row.get("dataset") == dataset and row.get("method") == method:
            return row
    return None


def load_timecap_reproduction_reference(dataset: str, root: Path, target: str = "in_context") -> dict | None:
    encoder_rows = _read_csv_rows(root / "encoder_metrics.csv")
    combined_rows = _read_csv_rows(root / "combined_metrics.csv")

    encoder_row = _row_for(encoder_rows, dataset, "encoder")
    if encoder_row is None:
        return None

    references = {"encoder": _metrics_from_csv_row(encoder_row)}
    for method in ("time", "text", "in_context"):
        row = _row_for(combined_rows, dataset, method)
        if row is not None:
            references[method] = _metrics_from_csv_row(row)

    comparison_target = target if target in references else "encoder"

    return {
        "path": _relative_path(root),
        "dataset": dataset,
        "source": "timecap_reproduction_records",
        "comparison_target": comparison_target,
        "test_metrics": references[comparison_target],
        "references": references,
        "notes": (
            "Default delta uses the released TimeCAP in-context prediction row. "
            "The encoder row is kept as a diagnostic retrieval-encoder reference, not as the final TimeCAP baseline."
        ),
    }


def load_baseline_summary(args) -> dict | None:
    path = Path(args.baseline_summary) if args.baseline_summary else default_baseline_summary(args.dataset)
    if path is None or not path.exists():
        return None

    if path.is_dir():
        return load_timecap_reproduction_reference(args.dataset, path, target=args.baseline_target)

    if path.suffix.lower() == ".csv":
        root = path.parent
        if path.name in {"encoder_metrics.csv", "combined_metrics.csv"}:
            return load_timecap_reproduction_reference(args.dataset, root, target=args.baseline_target)

    payload = json.loads(path.read_text(encoding="utf-8"))
    rel_path = _relative_path(path)

    if "encoder" in payload:
        encoder = payload["encoder"]
        return {
            "path": rel_path,
            "dataset": payload.get("dataset"),
            "source": "timecap_encoder_baseline",
            "seed": encoder.get("seed"),
            "best_val_metrics": encoder.get("best_val_metrics"),
            "test_metrics": encoder.get("test_metrics"),
        }

    if "metrics" in payload:
        return {
            "path": rel_path,
            "source": "recorded_baseline",
            "status": payload.get("status"),
            "metrics": payload.get("metrics"),
        }

    return {
        "path": rel_path,
        "source": "unknown_summary_format",
        "keys": sorted(payload.keys()),
    }


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, loss: float | None = None) -> dict:
    metrics = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro")),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "auroc": float("nan"),
    }
    if loss is not None:
        metrics["loss"] = float(loss)

    try:
        if y_prob.ndim == 2 and y_prob.shape[1] == 2:
            metrics["auroc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        elif y_prob.ndim == 2 and y_prob.shape[1] > 2:
            metrics["auroc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        metrics["auroc"] = float("nan")
    return metrics


def collate_to_device(batch, device: torch.device):
    batch_x_time, batch_evidence, labels = batch
    batch_x_time = batch_x_time.float().to(device)
    batch_evidence = {key: value.to(device) for key, value in batch_evidence.items()}
    labels = labels.long().to(device)
    return batch_x_time, batch_evidence, labels


def evaluate(model, loader, criterion, device: torch.device, max_batches: int | None = None) -> dict:
    model.eval()
    losses, trues, preds, probs = [], [], [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch_x_time, batch_evidence, labels = collate_to_device(batch, device)
            logits, _ = model(batch_x_time, batch_evidence)
            loss = criterion(logits, labels)
            prob = F.softmax(logits, dim=1)

            losses.append(float(loss.item()))
            trues.append(labels.detach().cpu())
            preds.append(torch.argmax(prob, dim=1).detach().cpu())
            probs.append(prob.detach().cpu())

    y_true = torch.cat(trues).numpy()
    y_pred = torch.cat(preds).numpy()
    y_prob = torch.cat(probs).numpy()
    return classification_metrics(y_true, y_pred, y_prob, float(np.mean(losses)) if losses else math.nan)


def random_patch_mask(batch_size: int, n_vars: int, patch_num: int, mask_ratio: float, device: torch.device) -> torch.Tensor:
    total = batch_size * n_vars
    mask = torch.rand(total, patch_num, device=device) < mask_ratio
    empty = ~mask.any(dim=1)
    if empty.any():
        idx = torch.randint(0, patch_num, (int(empty.sum()),), device=device)
        mask[empty, idx] = True
    return mask


def reconstruction_loss(reconstruction: dict[str, torch.Tensor]) -> torch.Tensor:
    pred = reconstruction["prediction"]
    target = reconstruction["target"].to(pred.device)
    mask = reconstruction["mask"]
    if mask is None or not mask.any():
        return pred.new_tensor(0.0)
    return F.mse_loss(pred[mask], target[mask])


def train_epoch(model, loader, criterion, optimizer, device: torch.device, grad_clip: float, max_batches: int | None = None):
    model.train()
    losses = []
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        batch_x_time, batch_evidence, labels = collate_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        if getattr(model, "training_recon_weight", 0.0) > 0:
            patch_num = model._patch_targets(model._normalize_time(batch_x_time)).shape[1]
            patch_mask = random_patch_mask(
                batch_x_time.shape[0],
                model.enc_in,
                patch_num,
                model.training_mask_ratio,
                device,
            )
            logits, _, recon = model(batch_x_time, batch_evidence, patch_mask=patch_mask, return_reconstruction=True)
            loss = criterion(logits, labels) + model.training_recon_weight * reconstruction_loss(recon)
        else:
            logits, _ = model(batch_x_time, batch_evidence)
            loss = criterion(logits, labels)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else math.nan


def refresh_retrieval_memory(model, loader, device: torch.device, max_batches: int | None = None) -> dict | None:
    if not hasattr(model, "set_retrieval_memory") or getattr(model, "retrieval_mode", "none") != "memory":
        return None

    previous_mode = model.retrieval_mode
    model.retrieval_mode = "none"
    model.eval()
    keys, labels = [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch_x_time, batch_evidence, batch_labels = collate_to_device(batch, device)
            _, emb = model(batch_x_time, batch_evidence)
            key = model.retrieval_query(emb)
            keys.append(key.detach().cpu())
            labels.append(batch_labels.detach().cpu())
    model.retrieval_mode = previous_mode

    if not keys:
        raise RuntimeError("Cannot enable retrieval memory: no train embeddings were collected.")

    memory_keys = torch.cat(keys, dim=0)
    memory_labels = torch.cat(labels, dim=0)
    model.set_retrieval_memory(memory_keys, memory_labels)
    return {
        "memory_size": int(memory_keys.shape[0]),
        "key_dim": int(memory_keys.shape[1]),
        "label_histogram": np.bincount(memory_labels.numpy()).astype(int).tolist(),
    }


def build_loaders(args):
    common = {
        "dataset": args.dataset,
        "data_root": Path(args.data_root),
        "evidence_root": Path(args.evidence_root),
        "evidence_variant": args.evidence_variant,
        "top_k": args.top_k,
    }
    train_data = StructuredEvidenceTimeCAPDataset(flag="TRAIN", **common)
    val_data = StructuredEvidenceTimeCAPDataset(flag="VAL", **common)
    test_data = StructuredEvidenceTimeCAPDataset(flag="TEST", **common)

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    return train_data, val_data, test_data, train_loader, val_loader, test_loader


def build_model(args, dataset, device: torch.device):
    configs = SimpleNamespace(
        task_name="classification",
        seq_len=dataset.seq_len,
        pred_len=0,
        enc_in=dataset.num_feature,
        num_class=len(dataset.class_names),
        d_model=args.d_model,
        n_heads=args.n_heads,
        e_layers=args.e_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        factor=1,
        output_attention=False,
        activation="gelu",
        evidence_layers=args.evidence_layers,
        patch_encoder=args.patch_encoder,
        phase_period=args.phase_period,
        evidence_mode=args.evidence_mode,
        fusion_mode=args.fusion_mode,
        freq_mode=args.freq_mode,
        retrieval_mode=args.retrieval_mode,
        retrieval_top_k=args.retrieval_top_k,
        retrieval_temperature=args.retrieval_temperature,
        **evidence_config_kwargs(args.dataset, args.top_k),
    )
    model_cls = TimeCAPRetrievalEvidenceModel if args.retrieval_mode == "memory" else TimeCAPStructuredEvidenceModel
    return model_cls(configs, device=device).float().to(device), configs


def class_weight_tensor(train_data, device: torch.device):
    freq = np.asarray(train_data.class_freq, dtype=np.float32)
    freq = np.maximum(freq, 1.0)
    weights = freq.sum() / (len(freq) * freq)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_dir_for(args) -> Path:
    name = args.run_name
    if not name:
        recon_suffix = f"_rw{args.recon_weight:g}_mr{args.mask_ratio:g}" if args.recon_weight > 0 else ""
        name = (
            f"{args.dataset}_structured_{args.evidence_variant}"
            f"_pe{args.patch_encoder}"
            f"_ev{args.evidence_mode}_{args.fusion_mode}_freq{args.freq_mode}"
            f"_ret{args.retrieval_mode}"
            f"{'' if args.phase_period is None else f'_pp{args.phase_period}'}"
            f"{recon_suffix}_seed{args.seed}_dm{args.d_model}_lr{args.learning_rate:g}"
        )
    return Path(args.output_root) / name


def save_summary(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=True, indent=2, allow_nan=True), encoding="utf-8")


def metric_delta(current: dict | None, baseline: dict | None) -> dict | None:
    if not current or not baseline:
        return None
    keys = ("accuracy", "f1_micro", "f1_macro", "auroc", "loss")
    delta = {}
    for key in keys:
        if key in current and key in baseline and isinstance(current[key], (int, float)) and isinstance(baseline[key], (int, float)):
            delta[key] = float(current[key] - baseline[key])
    return delta or None


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)

    run_dir = run_dir_for(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_data, val_data, test_data, train_loader, val_loader, test_loader = build_loaders(args)
    model, configs = build_model(args, train_data, device)
    model.training_recon_weight = args.recon_weight
    model.training_mask_ratio = args.mask_ratio

    if args.loss_type == "weighted":
        criterion = nn.CrossEntropyLoss(weight=class_weight_tensor(train_data, device))
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    baseline = load_baseline_summary(args)
    retrieval_memory_info = refresh_retrieval_memory(model, train_loader, device) if args.retrieval_mode == "memory" else None
    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    history = []
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        if args.retrieval_mode == "memory" and args.refresh_memory_each_epoch:
            retrieval_memory_info = refresh_retrieval_memory(model, train_loader, device)
        t0 = time.time()
        train_loss = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            args.grad_clip,
            max_batches=args.max_train_batches,
        )
        val_metrics = evaluate(model, val_loader, criterion, device, max_batches=args.max_eval_batches)
        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "time_sec": float(time.time() - t0),
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record, ensure_ascii=True, allow_nan=True))

        score = val_metrics["f1_macro"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            stale_epochs = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(best_state, run_dir / "best_model.pth")
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    if args.retrieval_mode == "memory":
        retrieval_memory_info = refresh_retrieval_memory(model, train_loader, device)

    val_metrics = evaluate(model, val_loader, criterion, device, max_batches=args.max_eval_batches)
    test_metrics = evaluate(model, test_loader, criterion, device, max_batches=args.max_eval_batches)
    summary = {
        "dataset": args.dataset,
        "method": "timecap_structured_evidence_embedding",
        "run_dir": str(run_dir.relative_to(REPO_ROOT) if run_dir.is_relative_to(REPO_ROOT) else run_dir),
        "seed": args.seed,
        "device": str(device),
        "data": {
            "data_root": str(Path(args.data_root)),
            "evidence_root": str(Path(args.evidence_root)),
            "evidence_variant": args.evidence_variant,
            "top_k": args.top_k,
            "train_size": len(train_data),
            "val_size": len(val_data),
            "test_size": len(test_data),
            "class_names": train_data.class_names,
            "train_class_freq": train_data.class_freq.tolist(),
        },
        "model": {
            "d_model": configs.d_model,
            "n_heads": configs.n_heads,
            "e_layers": configs.e_layers,
            "d_ff": configs.d_ff,
            "dropout": configs.dropout,
            "evidence_layers": args.evidence_layers,
            "patch_encoder": args.patch_encoder,
            "phase_period": args.phase_period,
            "evidence_mode": args.evidence_mode,
            "fusion_mode": args.fusion_mode,
            "freq_mode": args.freq_mode,
            "retrieval_mode": args.retrieval_mode,
            "retrieval_top_k": args.retrieval_top_k,
            "retrieval_temperature": args.retrieval_temperature,
            "retrieval_memory": retrieval_memory_info,
        },
        "optimization": {
            "epochs_requested": args.epochs,
            "epochs_ran": len(history),
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "loss_type": args.loss_type,
            "recon_weight": args.recon_weight,
            "mask_ratio": args.mask_ratio,
            "patience": args.patience,
            "max_train_batches": args.max_train_batches,
            "max_eval_batches": args.max_eval_batches,
        },
        "best_epoch": best_epoch,
        "best_val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "baseline_reference": baseline,
        "baseline_delta": {
            "best_val_metrics": metric_delta(
                val_metrics,
                (baseline or {}).get("best_val_metrics") if baseline else None,
            ),
            "test_metrics": metric_delta(
                test_metrics,
                (baseline or {}).get("test_metrics") if baseline else None,
            ),
        },
    }
    save_summary(run_dir / "summary.json", summary)
    print(json.dumps({"saved": str(run_dir / "summary.json"), "test_metrics": test_metrics}, ensure_ascii=True, allow_nan=True))


if __name__ == "__main__":
    main()
