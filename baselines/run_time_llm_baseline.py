from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from baselines.common import DATASET_CHOICES, ensure_dir, get_task_spec, load_timecap_split, maybe_slice_split, save_json, set_seed
from baselines.time_llm_adapted import TimeLLMClassificationAdapter
from baselines.train_utils import evaluate_classifier, fit_classifier, make_loader


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the Time-LLM baseline on TimeCAP.")
    parser.add_argument("--dataset", choices=DATASET_CHOICES, required=True)
    parser.add_argument("--llm-model", choices=["LLAMA", "GPT2", "BERT"], default="GPT2")
    parser.add_argument("--llm-source", type=str, default="")
    parser.add_argument("--llm-layers", type=int, default=6)
    parser.add_argument("--llm-dim", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--patch-len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=16)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--results-dir", type=str, default="baselines/results")
    args = parser.parse_args()
    if not args.llm_source:
        if args.llm_model == "GPT2":
            args.llm_source = "/disk/dengjiehui/Projects/TimeCAP/gpt2_model"
        elif args.llm_model == "BERT":
            args.llm_source = "/disk/dengjiehui/Projects/TimeCAP/encoder/bert-base-cased"

    set_seed(args.seed)
    spec = get_task_spec(args.dataset)
    train_split = maybe_slice_split(load_timecap_split(args.dataset, "train"), args.max_train_samples)
    val_split = maybe_slice_split(load_timecap_split(args.dataset, "val"), args.max_eval_samples)
    test_split = maybe_slice_split(load_timecap_split(args.dataset, "test"), args.max_eval_samples)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TimeLLMClassificationAdapter(
        seq_len=train_split.x_time.shape[1],
        num_features=train_split.x_time.shape[2],
        num_classes=spec.num_classes,
        class_names=spec.class_names,
        dataset_description=spec.task_summary,
        llm_model=args.llm_model,
        llm_source=args.llm_source or None,
        llm_layers=args.llm_layers,
        llm_dim=args.llm_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        patch_len=args.patch_len,
        stride=args.stride,
        dropout=args.dropout,
    ).to(device)

    train_loader = make_loader(train_split.x_time, train_split.y, args.batch_size, shuffle=True)
    val_loader = make_loader(val_split.x_time, val_split.y, args.batch_size, shuffle=False)
    test_loader = make_loader(test_split.x_time, test_split.y, args.batch_size, shuffle=False)

    train_result = fit_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
    )
    model.load_state_dict(train_result.best_state)
    test_metrics, y_true, y_pred, y_prob = evaluate_classifier(model, test_loader, device)

    run_dir = ensure_dir(Path(args.results_dir) / "time-llm" / args.dataset / f"seed{args.seed}")
    save_json(
        run_dir / "config.json",
        {
            "dataset": args.dataset,
            "llm_model": args.llm_model,
            "llm_source": args.llm_source,
            "llm_layers": args.llm_layers,
            "llm_dim": args.llm_dim,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "patch_len": args.patch_len,
            "stride": args.stride,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "d_ff": args.d_ff,
            "dropout": args.dropout,
            "seed": args.seed,
            "best_val_metrics": train_result.best_val_metrics,
            "history": train_result.history,
            "official_reference": "external/Time-LLM/models/TimeLLM.py",
            "note": "This is a TimeCAP discrete-label adaptation because the public Time-LLM implementation only exposes forecasting directly.",
        },
    )
    save_json(run_dir / "metrics.json", test_metrics)
    np.savez(
        run_dir / "predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        sample_ids=np.asarray(test_split.sample_ids),
    )
    torch.save(model.state_dict(), run_dir / "model.pt")
    print(json.dumps({"run_dir": str(run_dir), "test_metrics": test_metrics}, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
