from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from baselines.common import DATASET_CHOICES, ensure_dir, get_task_spec, load_timecap_split, maybe_slice_split, save_json, set_seed
from baselines.run_timexl_baseline import (
    LOCAL_BERT_PATH,
    TIMEXL_CONFIGS,
    build_masks,
    build_text_embeddings,
    ensure_hidden_size,
    load_timexl_model_class,
    move_batch_to_device,
    normalize_timeseries,
    selection_score,
    train_timexl,
)
from baselines.timexl_agent_pipeline import resolve_api_settings, run_agent_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full TimeXL encoder + agent pipeline on TimeCAP.")
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--timexl-root", type=str, default="/disk/dengjiehui/Projects/TimeXL")
    parser.add_argument("--tokenizer", type=str, default="")
    parser.add_argument("--lm-model", type=str, default="")
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--cache-dir", type=str, default="artifacts/baselines/cache/timexl")
    parser.add_argument("--results-dir", type=str, default="artifacts/baselines/timexl_full")
    parser.add_argument("--overwrite-encoder", action="store_true")
    parser.add_argument("--overwrite-agent", action="store_true")
    parser.add_argument("--dotenv-path", type=str, default=".env")
    parser.add_argument("--api-url", type=str, default="")
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--temperature-predict", type=float, default=0.3)
    parser.add_argument("--temperature-reflect", type=float, default=0.7)
    parser.add_argument("--temperature-refine", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=20)
    parser.add_argument("--retry-base-delay-sec", type=float, default=5.0)
    parser.add_argument("--retry-max-delay-sec", type=float, default=300.0)
    parser.add_argument("--rate-limit-cooldown-sec", type=float, default=60.0)
    parser.add_argument("--max-concurrent-requests", type=int, default=1)
    parser.add_argument("--reflection-batch-size", type=int, default=20)
    parser.add_argument("--prototype-top-k", type=int, default=5)
    parser.add_argument("--prompt-style", choices=("generic", "weather_original"), default="generic")
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def expand_datasets(dataset_args: list[str]) -> list[str]:
    if dataset_args == ["all"]:
        return list(DATASET_CHOICES)
    invalid = [item for item in dataset_args if item not in DATASET_CHOICES]
    if invalid:
        raise ValueError(f"Unsupported dataset keys: {invalid}")
    return dataset_args


def sanitize_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug.strip("_") or "default"


def find_k_min_values_and_indices(array: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    flat_array = array.flatten()
    top_k = min(k, flat_array.size)
    flat_indices = np.argpartition(flat_array, top_k - 1)[:top_k]
    min_values = flat_array[flat_indices]
    sorted_order = np.argsort(min_values)
    sorted_flat_indices = flat_indices[sorted_order]
    sorted_min_values = min_values[sorted_order]
    min_indices = np.array(np.unravel_index(sorted_flat_indices, array.shape))
    return sorted_min_values, min_indices


@torch.no_grad()
def export_explanations(
    model: torch.nn.Module,
    split_name: str,
    x_ts: np.ndarray,
    x_text: np.ndarray,
    input_ids: np.ndarray,
    y: np.ndarray,
    x_len_ts: np.ndarray,
    x_len_text: np.ndarray,
    config,
    tokenizer,
    device: torch.device,
    output_dir: Path,
    top_k: int = 20,
) -> None:
    max_len_ts = x_ts.shape[1]
    max_len_text = x_text.shape[1]
    batch_x_ts = torch.tensor(x_ts, dtype=torch.float32)
    batch_x_text = torch.tensor(x_text, dtype=torch.float32)
    batch_x_token = torch.tensor(input_ids, dtype=torch.int64)
    batch_y = torch.tensor(y, dtype=torch.int64)
    batch_msk_ts = build_masks(x_len_ts, max_len_ts, config.kernel_sizes_ts)
    batch_msk_text = build_masks(x_len_text, max_len_text, config.kernel_sizes_text)
    batch_x_ts, batch_x_text, batch_x_token, batch_y, batch_msk_ts, batch_msk_text = move_batch_to_device(
        [batch_x_ts, batch_x_text, batch_x_token, batch_y, batch_msk_ts, batch_msk_text],
        device,
    )

    model.eval()
    logits, _, dists_text_all = model(batch_x_ts, batch_x_text, batch_msk_ts, batch_msk_text)
    _, p_subseq_idx_text, p_seq_token = model.projection_text(batch_x_text, batch_y, batch_msk_text, batch_x_token)

    pred_all = torch.max(logits, 1)[1].detach().cpu().numpy()
    gt_all = batch_y.detach().cpu().numpy()
    explanations: dict[str, list[dict[str, object]]] = {}

    for instance_idx in range(len(gt_all)):
        input_text_token = batch_x_token[instance_idx]
        explanations[str(instance_idx)] = []
        for kernel_idx in range(len(dists_text_all)):
            array = dists_text_all[kernel_idx].detach().cpu().numpy()[instance_idx]
            min_vals, min_indices = find_k_min_values_and_indices(array, top_k)
            seg_idx, ptp_class_idx, ptp_k_idx = min_indices
            selected_id, ori_id = np.unique(np.vstack((ptp_class_idx, ptp_k_idx)).T, axis=0, return_index=True)
            selected_id = selected_id[np.argsort(ori_id)]
            ori_id = sorted(ori_id)

            for pos, selected in enumerate(selected_id):
                prototype_tokens = p_seq_token[kernel_idx][selected[0] * config.k_text + selected[1]]
                subseq = p_subseq_idx_text[kernel_idx][selected[0] * config.k_text + selected[1]]
                start = int(subseq[0].item())
                stop = start + config.kernel_sizes_text[kernel_idx]
                input_start = int(seg_idx[ori_id[pos]])
                input_stop = input_start + config.kernel_sizes_text[kernel_idx]
                explanations[str(instance_idx)].append(
                    {
                        "Class": int(selected[0]),
                        "Similarity": float(np.exp(-min_vals[ori_id[pos]])),
                        "Prototype": tokenizer.decode(prototype_tokens[start:stop]),
                        "Input Segment": tokenizer.decode(input_text_token[input_start:input_stop]),
                    }
                )

    save_json(output_dir / f"{split_name}_expl.json", explanations)
    np.save(output_dir / f"gt_{split_name}.npy", gt_all)
    np.save(output_dir / f"pred_{split_name}.npy", pred_all)
    np.save(output_dir / f"logit_{split_name}.npy", logits.detach().cpu().numpy())


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    x_ts: np.ndarray,
    x_text: np.ndarray,
    y: np.ndarray,
    x_len_ts: np.ndarray,
    x_len_text: np.ndarray,
    config,
    batch_size: int,
    device: torch.device,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    preds = []
    targets = []
    probs = []
    loss_total = 0.0
    count = 0
    max_len_ts = x_ts.shape[1]
    max_len_text = x_text.shape[1]

    for start in range(0, len(y), batch_size):
        stop = min(start + batch_size, len(y))
        batch_x_ts = torch.tensor(x_ts[start:stop], dtype=torch.float32)
        batch_x_text = torch.tensor(x_text[start:stop], dtype=torch.float32)
        batch_y = torch.tensor(y[start:stop], dtype=torch.int64)
        batch_msk_ts = build_masks(x_len_ts[start:stop], max_len_ts, config.kernel_sizes_ts)
        batch_msk_text = build_masks(x_len_text[start:stop], max_len_text, config.kernel_sizes_text)
        batch_y_one_hot = torch.zeros(len(batch_y), config.num_classes, dtype=torch.float32)
        batch_y_one_hot[torch.arange(len(batch_y)), batch_y] = 1.0
        batch_x_ts, batch_x_text, batch_y, batch_y_one_hot, batch_msk_ts, batch_msk_text = move_batch_to_device(
            [batch_x_ts, batch_x_text, batch_y, batch_y_one_hot, batch_msk_ts, batch_msk_text],
            device,
        )
        prob, _, _ = model(batch_x_ts, batch_x_text, batch_msk_ts, batch_msk_text)
        loss = torch.nn.functional.binary_cross_entropy(prob, batch_y_one_hot, reduction="mean")
        loss_total += float(loss.detach().cpu())
        count += 1
        probs.append(prob.detach().cpu())
        preds.append(torch.argmax(prob, dim=1).detach().cpu())
        targets.append(batch_y.detach().cpu())

    prob = torch.cat(probs, dim=0).numpy()
    pred = torch.cat(preds, dim=0).numpy()
    y_true = torch.cat(targets, dim=0).numpy()
    from baselines.common import classification_metrics

    metrics = classification_metrics(y_true, pred, prob)
    metrics["loss"] = loss_total / max(count, 1)
    return metrics, y_true, pred, prob


def resolve_text_encoder_paths(dataset: str, args: argparse.Namespace, config) -> tuple[str, str]:
    if args.tokenizer and args.lm_model:
        return args.tokenizer, args.lm_model
    if args.tokenizer:
        return args.tokenizer, args.tokenizer
    if args.lm_model:
        return args.lm_model, args.lm_model

    local_mpnet = Path("all-mpnet-base-v2").resolve()
    if dataset.startswith("finance") and local_mpnet.exists():
        local_path = str(local_mpnet)
        return local_path, local_path

    tokenizer_name = config.tokenizer_name
    lm_model_name = config.lm_model_name
    if dataset.startswith("weather") or dataset.startswith("healthcare"):
        if LOCAL_BERT_PATH.exists():
            local_bert = str(LOCAL_BERT_PATH)
            return local_bert, local_bert
    return tokenizer_name, lm_model_name


def encoder_outputs_exist(encoder_dir: Path) -> bool:
    required = [
        encoder_dir / "model.pt",
        encoder_dir / "metrics.json",
        encoder_dir / "train_expl.json",
        encoder_dir / "val_expl.json",
        encoder_dir / "test_expl.json",
    ]
    return all(path.exists() for path in required)


def run_encoder_stage(args: argparse.Namespace, dataset: str, encoder_dir: Path) -> dict:
    ensure_dir(encoder_dir)
    if encoder_outputs_exist(encoder_dir) and not args.overwrite_encoder:
        with (encoder_dir / "metrics.json").open("r", encoding="utf-8") as handle:
            return json.load(handle)

    config = TIMEXL_CONFIGS[dataset]
    timexl_root = Path(args.timexl_root)
    spec = get_task_spec(dataset)
    if config.num_classes != spec.num_classes:
        raise ValueError(
            f"TimeXL config for '{dataset}' expects {config.num_classes} classes but the task spec exposes {spec.num_classes}."
        )

    train_split = maybe_slice_split(load_timecap_split(dataset, "train"), args.max_train_samples)
    val_split = maybe_slice_split(load_timecap_split(dataset, "val"), args.max_eval_samples)
    test_split = maybe_slice_split(load_timecap_split(dataset, "test"), args.max_eval_samples)
    train_x, val_x, test_x = normalize_timeseries(train_split.x_time, val_split.x_time, test_split.x_time)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    tokenizer_name, lm_model_name = resolve_text_encoder_paths(dataset, args, config)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    text_model = AutoModel.from_pretrained(lm_model_name).to(device)

    cache_tag = sanitize_slug(f"{tokenizer_name}__{lm_model_name}__len{args.max_length}")
    cache_dir = Path(args.cache_dir)

    train_text, train_input_ids, train_attention = build_text_embeddings(
        dataset=dataset,
        split_name="train",
        sample_keys=train_split.sample_keys,
        tokenizer=tokenizer,
        text_model=text_model,
        device=device,
        batch_size=args.embedding_batch_size,
        max_length=args.max_length,
        cache_dir=cache_dir,
        cache_tag=cache_tag,
    )
    val_text, val_input_ids, val_attention = build_text_embeddings(
        dataset=dataset,
        split_name="val",
        sample_keys=val_split.sample_keys,
        tokenizer=tokenizer,
        text_model=text_model,
        device=device,
        batch_size=args.embedding_batch_size,
        max_length=args.max_length,
        cache_dir=cache_dir,
        cache_tag=cache_tag,
    )
    test_text, test_input_ids, test_attention = build_text_embeddings(
        dataset=dataset,
        split_name="test",
        sample_keys=test_split.sample_keys,
        tokenizer=tokenizer,
        text_model=text_model,
        device=device,
        batch_size=args.embedding_batch_size,
        max_length=args.max_length,
        cache_dir=cache_dir,
        cache_tag=cache_tag,
    )
    ensure_hidden_size(train_text, lm_model_name)
    ensure_hidden_size(val_text, lm_model_name)
    ensure_hidden_size(test_text, lm_model_name)

    del text_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    batch_size = args.batch_size or config.batch_size
    epochs = args.epochs or config.epochs
    learning_rate = args.learning_rate or config.learning_rate
    dropout = args.dropout if args.dropout is not None else config.dropout_rate

    x_len_tr_ts = np.full(len(train_x), train_x.shape[1], dtype=np.int64)
    x_len_va_ts = np.full(len(val_x), val_x.shape[1], dtype=np.int64)
    x_len_te_ts = np.full(len(test_x), test_x.shape[1], dtype=np.int64)
    x_len_tr_text = train_attention.sum(axis=1).astype(np.int64)
    x_len_va_text = val_attention.sum(axis=1).astype(np.int64)
    x_len_te_text = test_attention.sum(axis=1).astype(np.int64)

    train_inputs = {
        "x_ts": train_x,
        "x_text": train_text.astype(np.float32),
        "y": train_split.y.astype(np.int64),
        "x_len_ts": x_len_tr_ts,
        "x_len_text": x_len_tr_text,
    }
    val_inputs = {
        "x_ts": val_x,
        "x_text": val_text.astype(np.float32),
        "y": val_split.y.astype(np.int64),
        "x_len_ts": x_len_va_ts,
        "x_len_text": x_len_va_text,
    }
    test_inputs = {
        "x_ts": test_x,
        "x_text": test_text.astype(np.float32),
        "y": test_split.y.astype(np.int64),
        "x_len_ts": x_len_te_ts,
        "x_len_text": x_len_te_text,
    }

    cnn_pro_mm = load_timexl_model_class(timexl_root)
    model = cnn_pro_mm(
        dim_ts=config.dim_ts,
        dim_text=config.dim_text,
        num_class=config.num_classes,
        cin=1,
        cout_ts=config.cout_ts,
        cout_text=config.cout_text,
        kernel_sizes_ts=list(config.kernel_sizes_ts),
        kernel_sizes_text=list(config.kernel_sizes_text),
        dropout_rate=dropout,
        k_ts=config.k_ts,
        k_text=config.k_text,
        device=device,
    ).to(device)

    best_state, best_val_metrics, history = train_timexl(
        model=model,
        train_inputs=train_inputs,
        val_inputs=val_inputs,
        config=config,
        batch_size=batch_size,
        learning_rate=learning_rate,
        epochs=epochs,
        seed=args.seed,
        device=device,
    )
    model.load_state_dict(best_state)
    test_metrics, y_true, y_pred, y_prob = evaluate_model(
        model=model,
        x_ts=test_inputs["x_ts"],
        x_text=test_inputs["x_text"],
        y=test_inputs["y"],
        x_len_ts=test_inputs["x_len_ts"],
        x_len_text=test_inputs["x_len_text"],
        config=config,
        batch_size=batch_size,
        device=device,
    )

    export_explanations(
        model=model,
        split_name="train",
        x_ts=train_inputs["x_ts"],
        x_text=train_inputs["x_text"],
        input_ids=train_input_ids,
        y=train_inputs["y"],
        x_len_ts=train_inputs["x_len_ts"],
        x_len_text=train_inputs["x_len_text"],
        config=config,
        tokenizer=tokenizer,
        device=device,
        output_dir=encoder_dir,
    )
    export_explanations(
        model=model,
        split_name="val",
        x_ts=val_inputs["x_ts"],
        x_text=val_inputs["x_text"],
        input_ids=val_input_ids,
        y=val_inputs["y"],
        x_len_ts=val_inputs["x_len_ts"],
        x_len_text=val_inputs["x_len_text"],
        config=config,
        tokenizer=tokenizer,
        device=device,
        output_dir=encoder_dir,
    )
    export_explanations(
        model=model,
        split_name="test",
        x_ts=test_inputs["x_ts"],
        x_text=test_inputs["x_text"],
        input_ids=test_input_ids,
        y=test_inputs["y"],
        x_len_ts=test_inputs["x_len_ts"],
        x_len_text=test_inputs["x_len_text"],
        config=config,
        tokenizer=tokenizer,
        device=device,
        output_dir=encoder_dir,
    )

    encoder_summary = {
        "dataset": dataset,
        "display_name": config.display_name,
        "seed": args.seed,
        "tokenizer": tokenizer_name,
        "lm_model": lm_model_name,
        "embedding_batch_size": args.embedding_batch_size,
        "max_length": args.max_length,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "dropout": dropout,
        "max_train_samples": args.max_train_samples,
        "max_eval_samples": args.max_eval_samples,
        "device": str(device),
        "selection_score": selection_score(best_val_metrics),
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "n_test": int(len(y_true)),
        "artifacts": {
            "train_expl": str(encoder_dir / "train_expl.json"),
            "val_expl": str(encoder_dir / "val_expl.json"),
            "test_expl": str(encoder_dir / "test_expl.json"),
            "model": str(encoder_dir / "model.pt"),
            "predictions": str(encoder_dir / "predictions.npz"),
        },
    }
    save_json(encoder_dir / "metrics.json", encoder_summary)
    torch.save(model.state_dict(), encoder_dir / "model.pt")
    np.savez(
        encoder_dir / "predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        sample_ids=np.asarray(test_split.sample_ids),
    )
    return encoder_summary


def run_single_dataset(args: argparse.Namespace, dataset: str, api_settings) -> dict:
    run_dir = ensure_dir(Path(args.results_dir) / dataset / f"seed{args.seed}")
    encoder_dir = ensure_dir(run_dir / "encoder")
    agent_dir = ensure_dir(run_dir / "agent")

    print(f"[TimeXL full] encoder start: dataset={dataset}")
    encoder_summary = run_encoder_stage(args, dataset, encoder_dir)
    print(f"[TimeXL full] agent start: dataset={dataset}")
    agent_summary = run_agent_pipeline(
        dataset=dataset,
        expl_dir=encoder_dir,
        results_dir=agent_dir,
        api_settings=api_settings,
        temperature_predict=args.temperature_predict,
        temperature_reflect=args.temperature_reflect,
        temperature_refine=args.temperature_refine,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
        reflection_batch_size=args.reflection_batch_size,
        prototype_top_k=args.prototype_top_k,
        prompt_style=args.prompt_style,
        num_workers=args.num_workers,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        overwrite=args.overwrite_agent,
    )
    summary = {
        "dataset": dataset,
        "run_dir": str(run_dir),
        "encoder": encoder_summary,
        "agent": agent_summary,
    }
    save_json(run_dir / "summary.json", summary)
    print(json.dumps({
        "dataset": dataset,
        "run_dir": str(run_dir),
        "encoder_test_metrics": encoder_summary["test_metrics"],
        "agent_test_refined_metrics": agent_summary["test_refined_metrics"],
    }, ensure_ascii=True, indent=2))
    return summary


def main() -> int:
    args = parse_args()
    datasets = expand_datasets(args.datasets)
    set_seed(args.seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    api_settings = resolve_api_settings(args)

    all_summaries = []
    for dataset in datasets:
        all_summaries.append(run_single_dataset(args, dataset, api_settings))

    save_json(Path(args.results_dir) / f"summary_seed{args.seed}.json", {"runs": all_summaries})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
