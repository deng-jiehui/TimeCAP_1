from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from model_structured_evidence import TimeCAPStructuredEvidenceModel
from structured_evidence_dataset import (
    REPO_ROOT,
    StructuredEvidenceTimeCAPDataset,
    evidence_config_kwargs,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Smoke test for structured-evidence TimeCAP.")
    parser.add_argument("--dataset", default="weather_ny")
    parser.add_argument("--data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--evidence_root", default=str(REPO_ROOT / "artifacts" / "evidence_states"))
    parser.add_argument("--evidence_variant", default="heuristic_v1")
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--e_layers", type=int, default=1)
    parser.add_argument("--d_ff", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patch_encoder", choices=["patch", "phase"], default="patch")
    parser.add_argument("--phase_period", type=int, default=None)
    parser.add_argument("--evidence_mode", choices=["structured", "none"], default="structured")
    parser.add_argument("--fusion_mode", choices=["append", "gate_append", "late_gate"], default="append")
    parser.add_argument("--freq_mode", choices=["none", "token", "branch"], default="none")
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--device", choices=["auto", "cuda"], default="cuda")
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


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    dataset = StructuredEvidenceTimeCAPDataset(
        dataset=args.dataset,
        flag="TRAIN",
        data_root=Path(args.data_root),
        evidence_root=Path(args.evidence_root),
        evidence_variant=args.evidence_variant,
        top_k=args.top_k,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)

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
        patch_encoder=args.patch_encoder,
        phase_period=args.phase_period,
        evidence_mode=args.evidence_mode,
        fusion_mode=args.fusion_mode,
        freq_mode=args.freq_mode,
        **evidence_config_kwargs(args.dataset, args.top_k),
    )

    device = choose_device(args.device)
    model = TimeCAPStructuredEvidenceModel(configs, device=device).float().to(device)
    batch_x_time, batch_evidence, labels = next(iter(loader))
    batch_x_time = batch_x_time.float().to(device)

    model.eval()
    with torch.no_grad():
        logits, emb = model(batch_x_time, batch_evidence)

    if logits.shape != (batch_x_time.shape[0], len(dataset.class_names)):
        raise RuntimeError(f"Unexpected logits shape: {tuple(logits.shape)}")
    if not torch.isfinite(logits).all():
        raise RuntimeError("Model produced non-finite logits")

    report = {
        "dataset": args.dataset,
        "split": "TRAIN",
        "device": str(device),
        "num_examples": len(dataset),
        "batch_time_shape": list(batch_x_time.shape),
        "evidence_feature_shape": list(batch_evidence["feature"].shape),
        "evidence_numeric_shape": list(batch_evidence["numeric"].shape),
        "label_shape": list(labels.shape),
        "logits_shape": list(logits.shape),
        "embedding_shape": list(emb.shape),
        "class_names": dataset.class_names,
        "evidence_mode": args.evidence_mode,
        "patch_encoder": args.patch_encoder,
        "phase_period": args.phase_period,
        "fusion_mode": args.fusion_mode,
        "freq_mode": args.freq_mode,
    }
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
