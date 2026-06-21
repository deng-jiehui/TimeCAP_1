from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import time

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from baselines.common import (
    DATASET_CHOICES,
    classification_metrics,
    ensure_dir,
    get_task_spec,
    load_timecap_split,
    maybe_slice_split,
    repo_root,
    save_json,
    set_seed,
)


LOCAL_BERT_PATH = repo_root() / "encoder" / "bert-base-cased"


@dataclass(frozen=True)
class TimeXLConfig:
    dataset: str
    display_name: str
    num_classes: int
    dim_ts: int
    dim_text: int
    kernel_sizes_ts: tuple[int, ...]
    kernel_sizes_text: tuple[int, ...]
    cout_ts: int
    cout_text: int
    k_ts: int
    k_text: int
    batch_size: int
    dropout_rate: float
    learning_rate: float
    epochs: int
    lmd0: float
    lmd1_ts: float
    lmd2_ts: float
    lmd3_ts: float
    lmd4_ts: float
    dmin_ts: float
    lmd1_text: float
    lmd2_text: float
    lmd3_text: float
    lmd4_text: float
    dmin_text: float
    tokenizer_name: str
    lm_model_name: str
    note: str


def _make_weather_config(dataset: str, display_name: str) -> TimeXLConfig:
    bert_name = str(LOCAL_BERT_PATH) if LOCAL_BERT_PATH.exists() else "google-bert/bert-base-cased"
    return TimeXLConfig(
        dataset=dataset,
        display_name=display_name,
        num_classes=2,
        dim_ts=5,
        dim_text=256,
        kernel_sizes_ts=(4, 8),
        kernel_sizes_text=(12,),
        cout_ts=32,
        cout_text=64,
        k_ts=20,
        k_text=10,
        batch_size=256,
        dropout_rate=0.05,
        learning_rate=3e-4,
        epochs=40,
        lmd0=1.0,
        lmd1_ts=0.25,
        lmd2_ts=0.1,
        lmd3_ts=0.05,
        lmd4_ts=0.0,
        dmin_ts=3.0,
        lmd1_text=0.15,
        lmd2_text=0.15,
        lmd3_text=0.05,
        lmd4_text=0.0,
        dmin_text=4.0,
        tokenizer_name=bert_name,
        lm_model_name=bert_name,
        note="Uses the public TimeXL weather hyperparameters with TimeCAP weather summaries.",
    )


TIMEXL_CONFIGS: dict[str, TimeXLConfig] = {
    "weather_hs": _make_weather_config("weather_hs", "Weather (Houston)"),
    "weather_ny": _make_weather_config("weather_ny", "Weather (New York)"),
    "weather_sf": _make_weather_config("weather_sf", "Weather (San Francisco)"),
    "finance_sp500": TimeXLConfig(
        dataset="finance_sp500",
        display_name="Finance (S&P 500)",
        num_classes=3,
        dim_ts=9,
        dim_text=256,
        kernel_sizes_ts=(3, 4),
        kernel_sizes_text=(1, 2),
        cout_ts=32,
        cout_text=64,
        k_ts=20,
        k_text=10,
        batch_size=128,
        dropout_rate=0.05,
        learning_rate=3e-4,
        epochs=40,
        lmd0=1.0,
        lmd1_ts=0.25,
        lmd2_ts=0.1,
        lmd3_ts=0.05,
        lmd4_ts=0.0,
        dmin_ts=3.0,
        lmd1_text=0.15,
        lmd2_text=0.15,
        lmd3_text=0.05,
        lmd4_text=0.0,
        dmin_text=4.0,
        tokenizer_name="sentence-transformers/all-mpnet-base-v2",
        lm_model_name="sentence-transformers/all-mpnet-base-v2",
        note="Matches the public TimeXL finance configuration. Override --lm-model/--tokenizer if you want a local encoder path.",
    ),
    "finance_nikkei": TimeXLConfig(
        dataset="finance_nikkei",
        display_name="Finance (Nikkei 225)",
        num_classes=3,
        dim_ts=9,
        dim_text=256,
        kernel_sizes_ts=(3, 4),
        kernel_sizes_text=(1, 2),
        cout_ts=32,
        cout_text=64,
        k_ts=20,
        k_text=10,
        batch_size=128,
        dropout_rate=0.05,
        learning_rate=3e-4,
        epochs=40,
        lmd0=1.0,
        lmd1_ts=0.25,
        lmd2_ts=0.1,
        lmd3_ts=0.05,
        lmd4_ts=0.0,
        dmin_ts=3.0,
        lmd1_text=0.15,
        lmd2_text=0.15,
        lmd3_text=0.05,
        lmd4_text=0.0,
        dmin_text=4.0,
        tokenizer_name="sentence-transformers/all-mpnet-base-v2",
        lm_model_name="sentence-transformers/all-mpnet-base-v2",
        note="Matches the public TimeXL finance configuration. Override --lm-model/--tokenizer if you want a local encoder path.",
    ),
    "healthcare_positive": TimeXLConfig(
        dataset="healthcare_positive",
        display_name="Healthcare (Test-Positive)",
        num_classes=2,
        dim_ts=6,
        dim_text=256,
        kernel_sizes_ts=(4, 8),
        kernel_sizes_text=(12,),
        cout_ts=32,
        cout_text=64,
        k_ts=20,
        k_text=10,
        batch_size=128,
        dropout_rate=0.05,
        learning_rate=3e-4,
        epochs=40,
        lmd0=1.0,
        lmd1_ts=0.25,
        lmd2_ts=0.1,
        lmd3_ts=0.05,
        lmd4_ts=0.0,
        dmin_ts=3.0,
        lmd1_text=0.15,
        lmd2_text=0.15,
        lmd3_text=0.05,
        lmd4_text=0.0,
        dmin_text=4.0,
        tokenizer_name=str(LOCAL_BERT_PATH) if LOCAL_BERT_PATH.exists() else "google-bert/bert-base-cased",
        lm_model_name=str(LOCAL_BERT_PATH) if LOCAL_BERT_PATH.exists() else "google-bert/bert-base-cased",
        note="Uses the public TimeXL healthcare test-positive hyperparameters.",
    ),
    "healthcare_mortality": TimeXLConfig(
        dataset="healthcare_mortality",
        display_name="Healthcare (Mortality)",
        num_classes=2,
        dim_ts=4,
        dim_text=256,
        kernel_sizes_ts=(4, 8),
        kernel_sizes_text=(12,),
        cout_ts=32,
        cout_text=64,
        k_ts=20,
        k_text=10,
        batch_size=128,
        dropout_rate=0.05,
        learning_rate=3e-4,
        epochs=40,
        lmd0=1.0,
        lmd1_ts=0.25,
        lmd2_ts=0.1,
        lmd3_ts=0.05,
        lmd4_ts=0.0,
        dmin_ts=3.0,
        lmd1_text=0.15,
        lmd2_text=0.15,
        lmd3_text=0.05,
        lmd4_text=0.0,
        dmin_text=4.0,
        tokenizer_name=str(LOCAL_BERT_PATH) if LOCAL_BERT_PATH.exists() else "google-bert/bert-base-cased",
        lm_model_name=str(LOCAL_BERT_PATH) if LOCAL_BERT_PATH.exists() else "google-bert/bert-base-cased",
        note="Uses the public TimeXL healthcare mortality hyperparameters.",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the TimeXL baseline on TimeCAP.")
    parser.add_argument("--dataset", choices=DATASET_CHOICES, required=True)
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
    parser.add_argument("--results-dir", type=str, default="baselines/results")
    return parser.parse_args()


def load_timexl_model_class(timexl_root: Path):
    model_path = timexl_root / "model_weather_mm.py"
    if not model_path.exists():
        raise FileNotFoundError(f"Could not find TimeXL model file: {model_path}")
    spec = importlib.util.spec_from_file_location("timecap_timexl_model_weather_mm", model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cnn_pro_mm


def sanitize_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug.strip("_") or "default"


def load_texts(dataset: str, sample_keys: np.ndarray) -> list[str]:
    root = repo_root()
    domain, subset = dataset.split("_", 1)
    texts = []
    if domain == "weather":
        for key in sample_keys:
            path = root / "dataset" / "weather" / "gpt_summary" / f"{subset}_{int(key)}.txt"
            texts.append(path.read_text(encoding="utf-8"))
        return texts
    if domain == "finance":
        for key in sample_keys:
            path = root / "dataset" / "finance" / "gpt_summary" / f"{int(key)}.txt"
            texts.append(path.read_text(encoding="utf-8"))
        return texts
    suffix = "positive" if subset == "positive" else "mortality"
    for key in sample_keys:
        path = root / "dataset" / "healthcare" / "gpt_summary" / f"{int(key)}_{suffix}.txt"
        texts.append(path.read_text(encoding="utf-8"))
    return texts


def maybe_load_embedding_cache(
    cache_path: Path,
    sample_keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if not cache_path.exists():
        return None
    payload = np.load(cache_path, allow_pickle=False)
    if not np.array_equal(payload["sample_keys"], np.asarray(sample_keys, dtype=np.int64)):
        return None
    return payload["embeddings"], payload["input_ids"], payload["attention_mask"]


def save_embedding_cache(
    cache_path: Path,
    sample_keys: np.ndarray,
    embeddings: np.ndarray,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
) -> None:
    ensure_dir(cache_path.parent)
    np.savez_compressed(
        cache_path,
        sample_keys=np.asarray(sample_keys, dtype=np.int64),
        embeddings=embeddings.astype(np.float32),
        input_ids=input_ids.astype(np.int64),
        attention_mask=attention_mask.astype(np.int64),
    )


def ensure_hidden_size(embeddings: np.ndarray, model_name: str) -> None:
    if embeddings.shape[-1] != 768:
        raise ValueError(
            f"TimeXL expects 768-dimensional text hidden states, but '{model_name}' produced "
            f"{embeddings.shape[-1]}. Choose a 768-dim encoder or adapt the projection layer."
        )


@torch.no_grad()
def build_text_embeddings(
    dataset: str,
    split_name: str,
    sample_keys: np.ndarray,
    tokenizer,
    text_model,
    device: torch.device,
    batch_size: int,
    max_length: int,
    cache_dir: Path,
    cache_tag: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cache_path = cache_dir / dataset / f"{split_name}_{cache_tag}.npz"
    cached = maybe_load_embedding_cache(cache_path, sample_keys)
    if cached is not None:
        return cached

    texts = load_texts(dataset, sample_keys)
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    text_model.eval()
    outputs = []
    for start in range(0, input_ids.size(0), batch_size):
        stop = min(start + batch_size, input_ids.size(0))
        batch_input_ids = input_ids[start:stop].to(device)
        batch_attention_mask = attention_mask[start:stop].to(device)
        hidden = text_model(
            input_ids=batch_input_ids,
            attention_mask=batch_attention_mask,
            output_hidden_states=True,
        )["hidden_states"][-1].detach().cpu()
        outputs.append(hidden)

    embeddings = torch.cat(outputs, dim=0).numpy()
    input_ids_np = input_ids.numpy()
    attention_mask_np = attention_mask.numpy()
    save_embedding_cache(cache_path, sample_keys, embeddings, input_ids_np, attention_mask_np)
    return embeddings, input_ids_np, attention_mask_np


def normalize_timeseries(train_x: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    scaler = StandardScaler()
    scaler.fit(train_x.reshape(-1, train_x.shape[-1]))

    def _transform(x: np.ndarray) -> np.ndarray:
        flat = scaler.transform(x.reshape(-1, x.shape[-1]))
        return flat.reshape(x.shape).astype(np.float32)

    return (_transform(train_x),) + tuple(_transform(x) for x in others)


def build_masks(lengths: np.ndarray, max_len: int, kernel_sizes: tuple[int, ...]) -> list[torch.Tensor]:
    return [
        torch.tensor(
            [
                [0.0 for _ in range(int(length) - kernel_size + 1)] + [float("inf")] * (max_len - int(length))
                for length in lengths
            ],
            dtype=torch.float32,
        )
        for kernel_size in kernel_sizes
    ]


def one_hot(labels: torch.Tensor, num_class: int) -> torch.Tensor:
    target = torch.zeros(len(labels), num_class, dtype=torch.float32)
    target[torch.arange(len(labels)), labels] = 1.0
    return target


def move_batch_to_device(batch: list, device: torch.device) -> list:
    moved = []
    for item in batch:
        if isinstance(item, list):
            moved.append([x.to(device) for x in item])
        else:
            moved.append(item.to(device))
    return moved


def shuffle_arrays(*arrays, seed: int | None = None):
    if not arrays:
        return ()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(arrays[0]))
    return tuple(array[order] for array in arrays)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    x_ts: np.ndarray,
    x_text: np.ndarray,
    y: np.ndarray,
    x_len_ts: np.ndarray,
    x_len_text: np.ndarray,
    config: TimeXLConfig,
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
        batch_y_one_hot = one_hot(batch_y, config.num_classes)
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
    metrics = classification_metrics(y_true, pred, prob)
    metrics["loss"] = loss_total / max(count, 1)
    return metrics, y_true, pred, prob


def selection_score(metrics: dict) -> tuple[int, float, float]:
    auroc = metrics.get("auroc", float("nan"))
    if np.isfinite(auroc):
        return (1, float(auroc), float(metrics.get("f1_macro", float("-inf"))))
    return (0, float(metrics.get("f1_macro", float("-inf"))), float(metrics.get("accuracy", float("-inf"))))


def train_timexl(
    model: torch.nn.Module,
    train_inputs: dict[str, np.ndarray],
    val_inputs: dict[str, np.ndarray],
    config: TimeXLConfig,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict, list[dict]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_state = copy.deepcopy(model.state_dict())
    best_val_metrics = {"auroc": float("-inf"), "f1_macro": float("-inf")}
    best_score = selection_score(best_val_metrics)
    history = []

    train_arrays = (
        train_inputs["x_ts"],
        train_inputs["x_text"],
        train_inputs["y"],
        train_inputs["x_len_ts"],
        train_inputs["x_len_text"],
    )
    x_tr_ts, x_tr_text, y_tr, x_len_tr_ts, x_len_tr_text = shuffle_arrays(*train_arrays, seed=seed)

    init_count = min(batch_size, len(y_tr))
    batch_x_ts = torch.tensor(x_tr_ts[:init_count], dtype=torch.float32)
    batch_x_text = torch.tensor(x_tr_text[:init_count], dtype=torch.float32)
    batch_y = torch.tensor(y_tr[:init_count], dtype=torch.int64)
    batch_msk_ts = build_masks(x_len_tr_ts[:init_count], x_tr_ts.shape[1], config.kernel_sizes_ts)
    batch_msk_text = build_masks(x_len_tr_text[:init_count], x_tr_text.shape[1], config.kernel_sizes_text)
    batch_x_ts, batch_x_text, batch_y, batch_msk_ts, batch_msk_text = move_batch_to_device(
        [batch_x_ts, batch_x_text, batch_y, batch_msk_ts, batch_msk_text],
        device,
    )
    model.init_prottp_ts(batch_x_ts, batch_y, batch_msk_ts, device)
    model.init_prottp_text(batch_x_text, batch_y, batch_msk_text, device)

    for epoch in range(1, epochs + 1):
        epoch_start = time()
        x_tr_ts, x_tr_text, y_tr, x_len_tr_ts, x_len_tr_text = shuffle_arrays(
            x_tr_ts,
            x_tr_text,
            y_tr,
            x_len_tr_ts,
            x_len_tr_text,
            seed=None,
        )

        model.train()
        train_losses = []

        for start in range(0, len(y_tr), batch_size):
            stop = min(start + batch_size, len(y_tr))
            batch_x_ts = torch.tensor(x_tr_ts[start:stop], dtype=torch.float32)
            batch_x_text = torch.tensor(x_tr_text[start:stop], dtype=torch.float32)
            batch_y = torch.tensor(y_tr[start:stop], dtype=torch.int64)
            batch_msk_ts = build_masks(x_len_tr_ts[start:stop], x_tr_ts.shape[1], config.kernel_sizes_ts)
            batch_msk_text = build_masks(x_len_tr_text[start:stop], x_tr_text.shape[1], config.kernel_sizes_text)
            batch_y_one_hot = one_hot(batch_y, config.num_classes)
            batch_x_ts, batch_x_text, batch_y, batch_y_one_hot, batch_msk_ts, batch_msk_text = move_batch_to_device(
                [batch_x_ts, batch_x_text, batch_y, batch_y_one_hot, batch_msk_ts, batch_msk_text],
                device,
            )

            optimizer.zero_grad()
            prob, dists_ts, dists_text = model(batch_x_ts, batch_x_text, batch_msk_ts, batch_msk_text)
            loss_ts, _, _, _, _, _ = model.loss_ts(
                prob,
                batch_y_one_hot,
                dists_ts,
                config.lmd0,
                config.lmd1_ts,
                config.lmd2_ts,
                config.lmd3_ts,
                config.lmd4_ts,
                config.dmin_ts,
            )
            loss_text, _, _, _, _, _ = model.loss_text(
                prob,
                batch_y_one_hot,
                dists_text,
                config.lmd0,
                config.lmd1_text,
                config.lmd2_text,
                config.lmd3_text,
                config.lmd4_text,
                config.dmin_text,
            )
            loss = loss_ts + loss_text
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)
            optimizer.step()
            model.fc.weight.data = model.fc.weight.clamp(0)
            train_losses.append(float(loss.detach().cpu()))

        val_metrics, _, _, _ = evaluate_model(
            model=model,
            x_ts=val_inputs["x_ts"],
            x_text=val_inputs["x_text"],
            y=val_inputs["y"],
            x_len_ts=val_inputs["x_len_ts"],
            x_len_text=val_inputs["x_len_text"],
            config=config,
            batch_size=batch_size,
            device=device,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_micro": val_metrics["f1_micro"],
                "val_f1_macro": val_metrics["f1_macro"],
                "val_auroc": val_metrics["auroc"],
                "time_sec": float(time() - epoch_start),
            }
        )

        current_score = selection_score(val_metrics)
        if current_score > best_score:
            best_score = current_score
            best_val_metrics = val_metrics
            best_state = copy.deepcopy(model.state_dict())

    return best_state, best_val_metrics, history


def make_model(
    timexl_root: Path,
    config: TimeXLConfig,
    num_classes: int,
    dropout: float,
    device: torch.device,
) -> torch.nn.Module:
    cnn_pro_mm = load_timexl_model_class(timexl_root)
    model = cnn_pro_mm(
        dim_ts=config.dim_ts,
        dim_text=config.dim_text,
        num_class=num_classes,
        cin=1,
        cout_ts=config.cout_ts,
        cout_text=config.cout_text,
        kernel_sizes_ts=list(config.kernel_sizes_ts),
        kernel_sizes_text=list(config.kernel_sizes_text),
        dropout_rate=dropout,
        k_ts=config.k_ts,
        k_text=config.k_text,
        device=device,
    )
    return model.to(device)


def main() -> int:
    args = parse_args()
    config = TIMEXL_CONFIGS[args.dataset]
    timexl_root = Path(args.timexl_root)

    spec = get_task_spec(args.dataset)
    if config.num_classes != spec.num_classes:
        raise ValueError(
            f"TimeXL config for '{args.dataset}' expects {config.num_classes} classes, "
            f"but the TimeCAP task spec exposes {spec.num_classes}."
        )
    set_seed(args.seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    train_split = maybe_slice_split(load_timecap_split(args.dataset, "train"), args.max_train_samples)
    val_split = maybe_slice_split(load_timecap_split(args.dataset, "val"), args.max_eval_samples)
    test_split = maybe_slice_split(load_timecap_split(args.dataset, "test"), args.max_eval_samples)

    train_x, val_x, test_x = normalize_timeseries(train_split.x_time, val_split.x_time, test_split.x_time)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    tokenizer_name = args.tokenizer or args.lm_model or config.tokenizer_name
    lm_model_name = args.lm_model or config.lm_model_name
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    text_model = AutoModel.from_pretrained(lm_model_name).to(device)

    cache_tag = sanitize_slug(f"{tokenizer_name}__{lm_model_name}__len{args.max_length}")
    cache_dir = Path(args.cache_dir)

    train_text, _, train_attention = build_text_embeddings(
        dataset=args.dataset,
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
    val_text, _, val_attention = build_text_embeddings(
        dataset=args.dataset,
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
    test_text, _, test_attention = build_text_embeddings(
        dataset=args.dataset,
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

    model = make_model(
        timexl_root=timexl_root,
        config=config,
        num_classes=config.num_classes,
        dropout=dropout,
        device=device,
    )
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

    run_dir = ensure_dir(Path(args.results_dir) / "timexl" / args.dataset / f"seed{args.seed}")
    save_json(
        run_dir / "config.json",
        {
            "dataset": args.dataset,
            "display_name": config.display_name,
            "timexl_root": str(timexl_root),
            "tokenizer": tokenizer_name,
            "lm_model": lm_model_name,
            "embedding_batch_size": args.embedding_batch_size,
            "max_length": args.max_length,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "dropout": dropout,
            "seed": args.seed,
            "max_train_samples": args.max_train_samples,
            "max_eval_samples": args.max_eval_samples,
            "best_val_metrics": best_val_metrics,
            "history": history,
            "time_xl_config": asdict(config),
            "official_references": [
                str(timexl_root / "README.md"),
                str(timexl_root / "get_text_embedding.py"),
                str(timexl_root / "train_encoder.py"),
                str(timexl_root / "model_weather_mm.py"),
            ],
            "note": config.note,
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
