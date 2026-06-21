from __future__ import annotations

import argparse
import json
import math
import os
import pickle as pkl
import random
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

SRC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
ENCODER_ROOT = REPO_ROOT / "encoder"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(ENCODER_ROOT) not in sys.path:
    sys.path.insert(0, str(ENCODER_ROOT))

from llm_evidence_client import load_env_files
from model import Model as TimeCAPModel

try:
    from .common import LABEL_NAMES, RAW_JSONL, read_jsonl, write_json, write_jsonl
    from .run_incontext import chat_completion_text, parse_label_text
except ImportError:
    from common import LABEL_NAMES, RAW_JSONL, read_jsonl, write_json, write_jsonl
    from run_incontext import chat_completion_text, parse_label_text


PRICE_FEATURES = (
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "return_1d",
    "volatility_5d",
    "volume_zscore_20d",
)

TRANSFORMER_LM_MODELS = {"deberta", "bert", "roberta", "distilbert"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "FNSPID TimeCAP-style adaptation: original TimeCAP encoder architecture "
            "plus train-only embedding retrieval and in-context prompting. "
            "Use materialized gpt_summary-like text for paper-faithful text inputs."
        )
    )
    parser.add_argument("--input", default=str(RAW_JSONL))
    parser.add_argument(
        "--output_root",
        default=str(REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_fnspid_timecap_encoder"),
    )
    parser.add_argument("--run_name", default=None)
    parser.add_argument(
        "--text_mode",
        choices=["price", "news", "price_plus_news", "timecap_summary"],
        default="price_plus_news",
    )
    parser.add_argument(
        "--news_cutoff",
        choices=["previous_day", "include_same_day"],
        default="previous_day",
        help="previous_day excludes same-date news to avoid ambiguous date-only leakage.",
    )
    parser.add_argument("--news_chars", type=int, default=500)
    parser.add_argument("--max_text_length", type=int, default=512)
    parser.add_argument("--lm_model", choices=["bert", "deberta", "roberta", "distilbert"], default="bert")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--e_layers", type=int, default=1)
    parser.add_argument("--d_ff", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--factor", type=int, default=1)
    parser.add_argument("--activation", default="gelu")
    parser.add_argument("--loss_type", choices=["balance", "naive"], default="balance")
    parser.add_argument("--grad_clip", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--skip_train", action="store_true", default=False)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--skip_incontext", action="store_true", default=False)
    parser.add_argument("--dry_run", action="store_true", default=False)
    parser.add_argument("--split", choices=["val", "test", "all"], default="test")
    parser.add_argument("--example_k", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=24)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry_backoff", type=float, default=2.0)
    parser.add_argument("--thinking_type", choices=["enabled", "disabled"], default="disabled")
    parser.add_argument("--sleep", type=float, default=0.0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment; refusing to fall back to CPU.")
    return torch.device("cuda")


def load_tokenizer(model_name: str):
    from data_provider.data_loader import _load_auto_tokenizer

    return _load_auto_tokenizer(model_name)


def date_to_int(text: str) -> int:
    return int(text.replace("-", ""))


def filtered_news(sample: dict, cutoff: str) -> list[dict]:
    pred = date_to_int(sample["prediction_date"])
    rows = []
    for item in sample.get("news_texts", []):
        pub = date_to_int(item.get("publish_date", "9999-99-99"))
        if cutoff == "previous_day" and pub >= pred:
            continue
        if cutoff == "include_same_day" and pub > pred:
            continue
        rows.append(item)
    return rows


def record_to_price(record: dict) -> np.ndarray:
    return np.asarray(
        [[float(row.get(feature, 0.0) or 0.0) for feature in PRICE_FEATURES] for row in record["x_price"]],
        dtype=np.float32,
    )


def price_summary(sample: dict) -> str:
    rows = sample["x_price"]
    first = float(rows[0].get("adj_close", rows[0].get("close", 0.0)) or 0.0)
    last = float(rows[-1].get("adj_close", rows[-1].get("close", 0.0)) or 0.0)
    total_return = (last / first - 1.0) if first else 0.0
    recent_returns = [float(row.get("return_1d", 0.0) or 0.0) for row in rows[-5:]]
    recent_return = float(np.sum(recent_returns))
    volatility = float(rows[-1].get("volatility_5d", 0.0) or 0.0)
    volume_z = float(rows[-1].get("volume_zscore_20d", 0.0) or 0.0)
    compact_rows = []
    for row in rows:
        compact_rows.append(
            "date={date} adj_close={adj:.4f} return_1d={ret:.5f} volatility_5d={vol:.5f} volume_z={vz:.3f}".format(
                date=row.get("date", ""),
                adj=float(row.get("adj_close", row.get("close", 0.0)) or 0.0),
                ret=float(row.get("return_1d", 0.0) or 0.0),
                vol=float(row.get("volatility_5d", 0.0) or 0.0),
                vz=float(row.get("volume_zscore_20d", 0.0) or 0.0),
            )
        )
    return "\n".join(
        [
            f"Ticker: {sample['ticker']}",
            f"Prediction date: {sample['prediction_date']}",
            f"History window: {sample['history_window_start']} to {sample['history_window_end']}",
            (
                "Price signals: "
                f"20-day_return={total_return:.5f}, "
                f"5-day_return={recent_return:.5f}, "
                f"latest_volatility_5d={volatility:.5f}, "
                f"latest_volume_zscore_20d={volume_z:.3f}."
            ),
            "Daily price rows:",
            "\n".join(compact_rows),
        ]
    )


def news_summary(sample: dict, cutoff: str, max_chars: int) -> str:
    rows = filtered_news(sample, cutoff)
    if not rows:
        return "No eligible pre-prediction news in the lookback window."
    chunks = []
    for idx, item in enumerate(rows, start=1):
        title = " ".join(str(item.get("title", "")).split())
        body = " ".join(str(item.get("text", "")).split())[:max_chars]
        chunk = f"News #{idx} date={item.get('publish_date', '')} source={item.get('source', '')}\nTitle: {title}"
        if body:
            chunk += f"\nBody: {body}"
        chunks.append(chunk)
    return "\n\n".join(chunks)


def render_text(sample: dict, text_mode: str, cutoff: str, news_chars: int) -> str:
    if text_mode == "timecap_summary":
        summary = " ".join(str(sample.get("timecap_summary", "")).split())
        if summary:
            return summary
        return price_summary(sample)
    if text_mode == "price":
        return price_summary(sample)
    if text_mode == "news":
        return "\n".join(
            [
                f"Ticker: {sample['ticker']}",
                f"Prediction date: {sample['prediction_date']}",
                news_summary(sample, cutoff, news_chars),
            ]
        )
    return "\n\n".join([price_summary(sample), "Recent news:", news_summary(sample, cutoff, news_chars)])


class StrictFNSPIDTimeCAPDataset(Dataset):
    def __init__(self, records: list[dict], split: str, args):
        self.records = [row for row in records if split == "all" or row["split"] == split]
        self.split = split
        self.seq_len = 20
        self.max_seq_len = self.seq_len
        self.num_feature = len(PRICE_FEATURES)
        self.class_names = list(LABEL_NAMES)
        self.class_freq = np.asarray(
            [Counter(int(row["label_id"]) for row in self.records).get(i, 0) for i in range(len(LABEL_NAMES))],
            dtype=np.int64,
        )
        self.texts_raw = [render_text(row, args.text_mode, args.news_cutoff, args.news_chars) for row in self.records]
        self.lm_model_name = args.lm_model
        if self.lm_model_name in TRANSFORMER_LM_MODELS:
            os.environ["TOKENIZERS_PARALLELISM"] = "true"
            tokenizer = load_tokenizer(args.lm_model)
            self.texts = tokenizer(
                self.texts_raw,
                padding=True,
                truncation=True,
                max_length=args.max_text_length,
            )
        else:
            self.texts = np.asarray(self.texts_raw)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        record = self.records[idx]
        x_time = torch.from_numpy(record_to_price(record)).float()
        if self.lm_model_name in TRANSFORMER_LM_MODELS:
            x_text = {key: torch.tensor(value[idx]) for key, value in self.texts.items()}
        else:
            x_text = self.texts[idx]
        y = torch.tensor(int(record["label_id"]), dtype=torch.long)
        return x_time, x_text, y


def build_model_args(args) -> SimpleNamespace:
    return SimpleNamespace(
        task_name="classification",
        seq_len=20,
        pred_len=0,
        enc_in=len(PRICE_FEATURES),
        num_class=len(LABEL_NAMES),
        d_model=args.d_model,
        n_heads=args.n_heads,
        e_layers=args.e_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        factor=args.factor,
        output_attention=False,
        activation=args.activation,
        lm_model=args.lm_model,
    )


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, prob: np.ndarray | None = None, loss: float | None = None) -> dict:
    metrics = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0,
        "f1_micro": float(f1_score(y_true, y_pred, average="micro")) if len(y_true) else 0.0,
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")) if len(y_true) else 0.0,
        "auroc": float("nan"),
    }
    if loss is not None:
        metrics["loss"] = float(loss)
    if prob is not None and len(y_true):
        try:
            metrics["auroc"] = float(roc_auc_score(y_true, prob, multi_class="ovr", average="macro"))
        except ValueError:
            metrics["auroc"] = float("nan")
    return metrics


def collate_to_device(batch, device: torch.device):
    x_time, x_text, labels = batch
    x_time = x_time.float().to(device)
    if isinstance(x_text, dict):
        x_text = {key: value.to(device) for key, value in x_text.items()}
    labels = labels.long().to(device)
    return x_time, x_text, labels


def balanced_loss(logits: torch.Tensor, labels: torch.Tensor, criterion) -> torch.Tensor:
    parts = []
    for class_id in range(len(LABEL_NAMES)):
        mask = labels == class_id
        if torch.any(mask):
            parts.append(criterion(logits[mask], labels[mask]))
    if not parts:
        return criterion(logits, labels)
    return sum(parts) / len(parts)


def train_epoch(model, loader, criterion, optimizer, device: torch.device, loss_type: str, grad_clip: float) -> float:
    model.train()
    losses = []
    for batch in loader:
        x_time, x_text, labels = collate_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits, _emb = model(x_time, x_text)
        loss = balanced_loss(logits, labels, criterion) if loss_type == "balance" else criterion(logits, labels)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else math.nan


def evaluate(model, loader, criterion, device: torch.device) -> dict:
    model.eval()
    losses, trues, preds, probs = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x_time, x_text, labels = collate_to_device(batch, device)
            logits, _emb = model(x_time, x_text)
            losses.append(float(criterion(logits, labels).item()))
            prob = F.softmax(logits, dim=-1)
            trues.append(labels.detach().cpu())
            preds.append(torch.argmax(prob, dim=-1).detach().cpu())
            probs.append(prob.detach().cpu())
    if not trues:
        return {"n": 0, "accuracy": 0.0, "f1_micro": 0.0, "f1_macro": 0.0, "auroc": float("nan"), "loss": math.nan}
    return classification_metrics(
        torch.cat(trues).numpy(),
        torch.cat(preds).numpy(),
        torch.cat(probs).numpy(),
        loss=float(np.mean(losses)) if losses else math.nan,
    )


def collect_outputs(model, loader, device: torch.device):
    model.eval()
    trues, preds, probs, embs = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x_time, x_text, labels = collate_to_device(batch, device)
            logits, emb = model(x_time, x_text)
            prob = F.softmax(logits, dim=-1)
            trues.append(labels.detach().cpu())
            preds.append(torch.argmax(prob, dim=-1).detach().cpu())
            probs.append(prob.detach().cpu())
            embs.append(emb.detach().cpu())
    return (
        torch.cat(trues).numpy(),
        torch.cat(preds).numpy(),
        torch.cat(probs).numpy(),
        torch.cat(embs).numpy().astype(np.float32),
    )


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(denom, 1e-12)


def system_prompt(text_mode: str) -> str:
    if text_mode == "timecap_summary":
        return (
            "Your job is to act as a professional financial forecaster. "
            "You will be given a summary of the financial situation of the past 20 market days. "
            "Based on this information, predict whether the stock adjusted-close price will go down, "
            "remain stable, or go up in the next trading day. "
            "Respond with exactly one label: down, stable, or up."
        )
    return (
        "Your job is to act as a professional financial forecaster. "
        "You will be given a 20-market-day price window and eligible recent news. "
        "Predict the next trading day's adjusted-close direction. "
        "Respond with exactly one label: down, stable, or up."
    )


def label_phrase(label_id: int) -> str:
    return LABEL_NAMES[int(label_id)]


def build_user_prompt(
    example_texts: list[str],
    example_labels: list[int],
    query_text: str,
    text_mode: str,
) -> str:
    if text_mode == "timecap_summary":
        chunks = [
            "Your task is to predict whether the stock adjusted-close price will go down, remain stable, or go up in the next trading day.",
            f"First, review the following {len(example_texts)} examples of financial summaries and realized outcomes so that you can refer to them when making predictions.",
        ]
        for idx, (text, label) in enumerate(zip(example_texts, example_labels), start=1):
            chunks.append(f"Summary #{idx}: {text}\nOutcome #{idx}: {label_phrase(label)}")
        chunks.append("The financial situation of the last 20 market days is summarized as follows:")
        chunks.append(f"Summary: {query_text}")
        chunks.append("Refer to the provided examples and predict the outcome of the current financial summary.")
        chunks.append("Respond with exactly one label: down, stable, or up.")
        return "\n\n".join(chunks)

    chunks = [
        "First, review the retrieved training examples and their realized outcomes.",
        f"Here are {len(example_texts)} examples.",
    ]
    for idx, (text, label) in enumerate(zip(example_texts, example_labels), start=1):
        chunks.append(f"Example #{idx}:\n{text}\nOutcome #{idx}: {label_phrase(label)}")
    chunks.append("Current observation window:")
    chunks.append(query_text)
    chunks.append("Based on the examples and current observation, predict one label: down, stable, or up.")
    return "\n\n".join(chunks)


def retrieve(query_vec: np.ndarray, candidate_matrix: np.ndarray, candidate_records: list[dict], k: int) -> list[dict]:
    q = query_vec / max(float(np.linalg.norm(query_vec)), 1e-12)
    scores = candidate_matrix @ q
    order = np.argsort(-scores)
    out = []
    for idx in order[:k]:
        row = candidate_records[int(idx)]
        out.append(
            {
                "sample_id": row["sample_id"],
                "ticker": row["ticker"],
                "label_id": int(row["label_id"]),
                "score": float(scores[int(idx)]),
            }
        )
    return out


def run_incontext(args, records: list[dict], embeddings_by_id: dict[str, np.ndarray], run_dir: Path) -> dict:
    env_candidates = []
    custom_env = os.getenv("TIMECAP_ENV_FILE")
    if custom_env:
        env_candidates.append(Path(custom_env))
    env_candidates.extend([Path.cwd() / ".env", REPO_ROOT / ".env", REPO_ROOT / "experiments" / "time_series_multimodal_tta" / ".env"])
    load_env_files(env_candidates)

    query_records = [row for row in records if args.split == "all" or row["split"] == args.split]
    if args.limit is not None:
        query_records = query_records[: args.limit]
    train_records = [row for row in records if row["split"] == "train"]
    candidate_matrix = normalize_rows(np.asarray([embeddings_by_id[row["sample_id"]] for row in train_records], dtype=np.float32))

    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model_name = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    api_key = args.api_key or os.getenv(args.api_key_env, "")
    if not args.dry_run and not api_key:
        raise RuntimeError(f"Missing API key. Set {args.api_key_env} or pass --api-key.")

    rows = []
    y_true = []
    y_pred = []
    parse_failed = 0
    for record in query_records:
        query_text = render_text(record, args.text_mode, args.news_cutoff, args.news_chars)
        retrieved = retrieve(embeddings_by_id[record["sample_id"]], candidate_matrix, train_records, args.example_k)
        example_texts = [
            render_text(next(row for row in records if row["sample_id"] == item["sample_id"]), args.text_mode, args.news_cutoff, args.news_chars)
            for item in retrieved
        ]
        example_labels = [int(item["label_id"]) for item in retrieved]
        sys_prompt = system_prompt(args.text_mode)
        user_prompt = build_user_prompt(example_texts, example_labels, query_text, args.text_mode)

        response = "<dry-run>" if args.dry_run else ""
        error = None
        if not args.dry_run:
            try:
                response = chat_completion_text(
                    base_url=base_url,
                    api_key=api_key,
                    model=model_name,
                    system_prompt_text=sys_prompt,
                    user_prompt_text=user_prompt,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    top_p=args.top_p,
                    retries=args.retries,
                    retry_backoff=args.retry_backoff,
                    thinking_type=args.thinking_type,
                )
            except Exception as exc:
                error = str(exc)

        parsed = parse_label_text(response) if not args.dry_run else None
        if parsed is None:
            parse_failed += 1
        else:
            y_true.append(int(record["label_id"]))
            y_pred.append(parsed)

        rows.append(
            {
                "sample_id": record["sample_id"],
                "ticker": record["ticker"],
                "y_true": int(record["label_id"]),
                "y_pred": int(parsed) if parsed is not None else None,
                "retrieved": retrieved,
                "system_prompt": sys_prompt,
                "user_prompt": user_prompt,
                "response_text": response,
                "error": error,
            }
        )
        if args.sleep:
            time.sleep(args.sleep)

    write_jsonl(run_dir / "responses.jsonl", rows)
    if args.dry_run:
        metrics = {"n": 0, "accuracy": float("nan"), "f1_micro": float("nan"), "f1_macro": float("nan"), "parse_failed": parse_failed}
        write_json(run_dir / "dry_run.json", {"num_prompts": len(rows), "split": args.split, "example_k": args.example_k})
        return metrics
    metrics = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true else 0.0,
        "f1_micro": float(f1_score(y_true, y_pred, average="micro")) if y_true else 0.0,
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")) if y_true else 0.0,
        "parse_failed": int(parse_failed),
    }
    return metrics


def dataset_audit(records: list[dict], args) -> dict:
    total_news = 0
    eligible_news = 0
    same_day_news = 0
    empty_body_news = 0
    text_source_counts = Counter()
    timecap_summary_count = 0
    empty_timecap_summary_count = 0
    for row in records:
        if "timecap_summary" in row:
            timecap_summary_count += 1
            if not str(row.get("timecap_summary", "")).strip():
                empty_timecap_summary_count += 1
        pred = date_to_int(row["prediction_date"])
        for news in row.get("news_texts", []):
            total_news += 1
            text_source_counts[news.get("text_source", "unknown")] += 1
            pub = date_to_int(news.get("publish_date", "9999-99-99"))
            if pub == pred:
                same_day_news += 1
            if not str(news.get("text", "")).strip():
                empty_body_news += 1
            if news in filtered_news(row, args.news_cutoff):
                eligible_news += 1
    return {
        "samples": len(records),
        "split_counts": dict(Counter(row["split"] for row in records)),
        "label_counts": dict(Counter(row["label"] for row in records)),
        "rows_by_ticker": dict(Counter(row["ticker"] for row in records)),
        "text_mode": args.text_mode,
        "news_cutoff": args.news_cutoff,
        "news_refs_total": total_news,
        "news_refs_eligible_for_text": eligible_news,
        "same_day_news_refs": same_day_news,
        "empty_body_news_refs": empty_body_news,
        "news_text_source_counts": dict(text_source_counts),
        "timecap_summary_count": timecap_summary_count,
        "empty_timecap_summary_count": empty_timecap_summary_count,
    }


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device()
    records = list(read_jsonl(Path(args.input)))
    if not records:
        raise RuntimeError(f"No records found in {args.input}")

    run_name = args.run_name or (
        f"fnspid_strict_timecap_{args.lm_model}_{args.text_mode}_{args.news_cutoff}"
        f"_seed{args.seed}_dm{args.d_model}_lr{args.learning_rate:g}"
    )
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    previous_summary = None
    if summary_path.exists():
        try:
            previous_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous_summary = None

    datasets = {
        split: StrictFNSPIDTimeCAPDataset(records, split, args)
        for split in ("train", "val", "test", "all")
    }
    loaders = {
        split: DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(split == "train" and not args.skip_train),
            num_workers=args.num_workers,
            drop_last=False,
        )
        for split, ds in datasets.items()
    }

    model = TimeCAPModel(build_model_args(args), device).float().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_state = None
    best_epoch = 0
    best_score = -float("inf")
    stale = 0
    history = []

    checkpoint = Path(args.checkpoint) if args.checkpoint else run_dir / "best_model.pth"
    if args.skip_train:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing checkpoint for --skip_train: {checkpoint}")
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        if previous_summary:
            best_epoch = int(previous_summary.get("best_epoch", best_epoch))
            history = list(previous_summary.get("history", history))
    else:
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, loaders["train"], criterion, optimizer, device, args.loss_type, args.grad_clip)
            val_metrics = evaluate(model, loaders["val"], criterion, device)
            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                **{f"val_{key}": value for key, value in val_metrics.items()},
            }
            history.append(record)
            print(json.dumps(record, ensure_ascii=True, allow_nan=True))
            score = val_metrics["f1_macro"]
            if score > best_score:
                best_score = score
                best_epoch = epoch
                stale = 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                torch.save(best_state, checkpoint)
            else:
                stale += 1
                if stale >= args.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)

    split_outputs = {}
    embeddings_by_id = {}
    for split in ("train", "val", "test", "all"):
        y_true, y_pred, y_prob, emb = collect_outputs(model, loaders[split], device)
        split_outputs[split] = {
            "metrics": classification_metrics(y_true, y_pred, y_prob),
            "sample_ids": [row["sample_id"] for row in datasets[split].records],
        }
        np.save(run_dir / f"{split}_true.npy", y_true)
        np.save(run_dir / f"{split}_pred.npy", y_pred)
        np.save(run_dir / f"{split}_prob.npy", y_prob)
        np.save(run_dir / f"{split}_embeddings.npy", emb)
        if split == "all":
            for sample_id, vec in zip(split_outputs[split]["sample_ids"], emb):
                embeddings_by_id[sample_id] = vec

    with (run_dir / "all_embeddings.pkl").open("wb") as handle:
        pkl.dump(
            {
                "sample_ids": split_outputs["all"]["sample_ids"],
                "embeddings": np.asarray([embeddings_by_id[sid] for sid in split_outputs["all"]["sample_ids"]], dtype=np.float32),
            },
            handle,
        )

    incontext_metrics = None
    if not args.skip_incontext:
        incontext_metrics = run_incontext(args, records, embeddings_by_id, run_dir)

    summary = {
        "dataset": "fnspid_subset",
        "method": "fnspid_timecap_style_adaptation",
        "run_dir": relative(run_dir),
        "input": str(Path(args.input)),
        "checkpoint": relative(checkpoint),
        "seed": args.seed,
        "device": str(device),
        "strict_boundary": {
            "architecture": "Original TimeCAP multimodal encoder Model imported from encoder/model.py.",
            "text": (
                "Plain TimeCAP-style textual context only; no structured evidence fields are used. "
                "Original TimeCAP uses LLM-generated gpt_summary text; FNSPID raw title-fallback text is "
                "a title-only adaptation, while materialized timecap_summary JSONL is the closer text-input analogue."
            ),
            "retrieval": "Cosine retrieval over encoder embeddings with train split examples only.",
            "news_cutoff": args.news_cutoff,
        },
        "dataset_audit": dataset_audit(records, args),
        "sizes": {split: len(ds) for split, ds in datasets.items()},
        "class_names": list(LABEL_NAMES),
        "model": {
            "lm_model": args.lm_model,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "e_layers": args.e_layers,
            "d_ff": args.d_ff,
            "dropout": args.dropout,
            "max_text_length": args.max_text_length,
        },
        "optimization": {
            "epochs_requested": args.epochs,
            "epochs_ran": len(history),
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "loss_type": args.loss_type,
            "patience": args.patience,
        },
        "best_epoch": best_epoch,
        "encoder_metrics": {split: payload["metrics"] for split, payload in split_outputs.items() if split != "all"},
        "all_metrics": split_outputs["all"]["metrics"],
        "incontext_metrics": incontext_metrics,
        "history": history,
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=True, allow_nan=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
