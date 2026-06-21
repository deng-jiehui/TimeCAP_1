from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from ..llm_evidence_client import load_env_files
except ImportError:
    import sys

    SRC_ROOT = Path(__file__).resolve().parents[1]
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from llm_evidence_client import load_env_files

try:
    from .common import IC_JSONL, LABEL_NAMES, LABEL_TO_ID, REPO_ROOT, read_jsonl, write_jsonl, write_json
except ImportError:
    from common import IC_JSONL, LABEL_NAMES, LABEL_TO_ID, REPO_ROOT, read_jsonl, write_jsonl, write_json


def parse_args():
    parser = argparse.ArgumentParser(description="Run a pure TimeCAP-style in-context pilot on a small FNSPID subset.")
    parser.add_argument("--input", default=str(IC_JSONL))
    parser.add_argument("--output_root", default=str(REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_fnspid_incontext"))
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--example_k", type=int, default=4)
    parser.add_argument("--prompt_mode", choices=["price", "news", "price_plus_news"], default="price_plus_news")
    parser.add_argument("--retrieval_scope", choices=["all", "same_ticker"], default="all")
    parser.add_argument("--news_chars", type=int, default=500)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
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
    parser.add_argument("--thinking_type", choices=["enabled", "disabled"], default=None)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--dry_run", action="store_true", default=False)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)


def normalize(text: str) -> str:
    return " ".join((text or "").lower().split())


def label_phrase(label_id: int) -> str:
    return LABEL_NAMES[label_id]


def parse_label_text(text: str) -> int | None:
    normalized = normalize(text)
    phrases = [
        ("down", 0),
        ("decrease", 0),
        ("fall", 0),
        ("stable", 1),
        ("neutral", 1),
        ("flat", 1),
        ("up", 2),
        ("increase", 2),
        ("rise", 2),
    ]
    for phrase, label_id in phrases:
        if phrase in normalized:
            return label_id
    return None


def build_text(sample: dict, prompt_mode: str, news_chars: int) -> str:
    parts = [
        f"Ticker: {sample['ticker']}",
        f"Prediction date: {sample['prediction_date']}",
    ]
    if prompt_mode in {"price", "price_plus_news"}:
        parts.append("Price context:")
        parts.append(sample["price_context"])
    if prompt_mode in {"news", "price_plus_news"}:
        parts.append("Recent news:")
        news = sample["news_context"][:news_chars].strip()
        parts.append(news if news else "No news")
    return "\n".join(parts)


def system_prompt() -> str:
    return (
        "You are a cautious financial analyst. "
        "Use the price history and recent news to predict the next-day direction. "
        "Respond with exactly one label: down, stable, or up."
    )


def user_prompt(example_texts: list[str], example_labels: list[int], query_text: str, example_k: int) -> str:
    chunks = [
        "The label is the next trading day's adjusted-close direction relative to the prediction date.",
        "Use examples as calibration cases, but decide from the current sample.",
        f"Here are {example_k} labeled examples.",
    ]
    for idx, (text, label) in enumerate(zip(example_texts, example_labels), start=1):
        chunks.append(f"Example {idx}:\n{text}\nLabel: {label_phrase(label)}")
    chunks.append("Current sample:")
    chunks.append(query_text)
    chunks.append("Predict the label. Respond with one of: down, stable, up.")
    return "\n\n".join(chunks)


def chat_completion_text(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt_text: str,
    user_prompt_text: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    top_p: float,
    retries: int,
    retry_backoff: float,
    thinking_type: str | None,
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt_text},
            {"role": "user", "content": user_prompt_text},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if thinking_type:
        payload["thinking"] = {"type": thinking_type}
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"

    last_error = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            choices = body.get("choices", [])
            message = choices[0].get("message", {}) if choices else {}
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
            last_error = "empty model content"
            retryable = True
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            last_error = f"HTTP {exc.code}: {error_body[:300]}"
            retryable = exc.code in {408, 409, 429} or 500 <= exc.code < 600
        except urllib.error.URLError as exc:
            last_error = f"URL error: {exc.reason}"
            retryable = True

        if attempt >= retries or not retryable:
            raise RuntimeError(last_error or "Unknown LLM request failure")
        time.sleep(retry_backoff * (2**attempt))
    raise RuntimeError(last_error or "Unknown LLM request failure")


def main() -> int:
    env_candidates = []
    custom_env = os.getenv("TIMECAP_ENV_FILE")
    if custom_env:
        env_candidates.append(Path(custom_env))
    env_candidates.extend([Path.cwd() / ".env", REPO_ROOT / ".env"])
    load_env_files(env_candidates)

    args = parse_args()
    set_seed(args.seed)
    records = [row for row in read_jsonl(Path(args.input)) if args.split == "all" or row["split"] == args.split]
    if not records:
        raise RuntimeError(f"No records found in {args.input} for split={args.split}")

    train_records = [row for row in read_jsonl(Path(args.input)) if row["split"] == "train"]
    if not train_records:
        raise RuntimeError("Need train records for retrieval.")

    train_texts = [build_text(row, args.prompt_mode, args.news_chars) for row in train_records]
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    train_matrix = vectorizer.fit_transform(train_texts)

    run_name = args.run_name or f"fnspid_ic_{args.prompt_mode}_k{args.example_k}_split{args.split}_seed{args.seed}"
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    api_key = args.api_key or os.getenv(args.api_key_env, "")
    if not args.dry_run and not api_key:
        raise RuntimeError(f"Missing API key. Set {args.api_key_env} or pass --api-key.")

    rows = []
    y_true = []
    y_pred = []
    parse_failed = 0

    for sample in records:
        query_text = build_text(sample, args.prompt_mode, args.news_chars)
        query_vec = vectorizer.transform([query_text])
        scores = (train_matrix @ query_vec.T).toarray().ravel()
        order = np.argsort(-scores)
        retrieved = []
        for idx in order:
            candidate = train_records[int(idx)]
            if candidate["sample_id"] == sample["sample_id"]:
                continue
            if args.retrieval_scope == "same_ticker" and candidate["ticker"] != sample["ticker"]:
                continue
            retrieved.append(
                {
                    "sample_id": candidate["sample_id"],
                    "label_id": int(candidate["label_id"]),
                    "score": float(scores[int(idx)]),
                    "text": build_text(candidate, args.prompt_mode, args.news_chars),
                }
            )
            if len(retrieved) >= args.example_k:
                break

        example_texts = [item["text"] for item in retrieved]
        example_labels = [int(item["label_id"]) for item in retrieved]
        if not example_texts:
            fallback = train_records[int(order[0])]
            example_texts = [build_text(fallback, args.prompt_mode, args.news_chars)]
            example_labels = [int(fallback["label_id"])]
        system_text = system_prompt()
        user_text = user_prompt(example_texts, example_labels, query_text, len(example_texts))

        response = "<dry-run>" if args.dry_run else ""
        error = None
        if not args.dry_run:
            try:
                response = chat_completion_text(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    system_prompt_text=system_text,
                    user_prompt_text=user_text,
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
            y_true.append(int(sample["label_id"]))
            y_pred.append(parsed)

        rows.append(
            {
                "sample_id": sample["sample_id"],
                "y_true": int(sample["label_id"]),
                "y_pred": int(parsed) if parsed is not None else None,
                "retrieved": retrieved,
                "system_prompt": system_text,
                "user_prompt": user_text,
                "response_text": response,
                "error": error,
            }
        )

        if args.sleep:
            time.sleep(args.sleep)

        if args.limit is not None and len(rows) >= args.limit:
            break

    write_jsonl(run_dir / "responses.jsonl", rows)
    if args.dry_run:
        write_json(
            run_dir / "dry_run.json",
            {
                "input": str(Path(args.input)),
                "split": args.split,
                "prompt_mode": args.prompt_mode,
                "example_k": args.example_k,
                "num_prompts": len(rows),
            },
        )
        print(json.dumps({"run_dir": str(run_dir), "num_prompts": len(rows)}, ensure_ascii=True, indent=2))
        return 0

    metrics = {
        "n": int(len(y_true)),
        "accuracy": float((np.asarray(y_true) == np.asarray(y_pred)).mean()) if y_true else 0.0,
        "f1_macro": float("nan"),
        "parse_failed": int(parse_failed),
    }
    if y_true:
        from sklearn.metrics import f1_score

        metrics["f1_macro"] = float(f1_score(y_true, y_pred, average="macro"))
    write_json(run_dir / "metrics.json", metrics)
    print(json.dumps({"run_dir": str(run_dir), "metrics": metrics}, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
