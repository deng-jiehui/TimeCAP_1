from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from baselines.common import (
    DATASET_CHOICES,
    build_prompt,
    classification_metrics,
    ensure_dir,
    get_task_spec,
    load_timecap_split,
    maybe_slice_split,
    parse_label_text,
    save_json,
    write_jsonl,
)


def chat_completion(
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
    thinking_type: str | None,
    retries: int,
    retry_backoff: float,
) -> str:
    api_base = normalize_api_base(api_base)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": 1,
    }
    if thinking_type:
        payload["thinking"] = {"type": thinking_type}
    req = urllib.request.Request(
        url=api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    last_error = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace").strip()
            last_error = f"HTTPError: {exc.code}" + (f" {body[:300]}" if body else "")
            retryable = exc.code in {408, 409, 429} or 500 <= exc.code < 600
        except urllib.error.URLError as exc:
            last_error = f"URLError: {exc.reason}"
            retryable = True

        if attempt >= retries or not retryable:
            raise RuntimeError(last_error or "Unknown request failure")
        time.sleep(retry_backoff * (2**attempt))

    raise RuntimeError(last_error or "Unknown request failure")


def normalize_api_base(api_base: str) -> str:
    api_base = api_base.rstrip("/")
    if api_base.endswith("/chat/completions"):
        api_base = api_base[: -len("/chat/completions")]
    parsed = urlsplit(api_base)
    if parsed.scheme in {"http", "https"} and parsed.netloc == "open.bigmodel.cn" and parsed.path == "/v1":
        return urlunsplit((parsed.scheme, parsed.netloc, "/api/paas/v4", "", ""))
    return api_base


def main() -> int:
    parser = argparse.ArgumentParser(description="Run adapted LLM prompt baselines on TimeCAP.")
    parser.add_argument("--method", choices=["llmtime", "promptcast"], required=True)
    parser.add_argument("--dataset", choices=DATASET_CHOICES, required=True)
    parser.add_argument("--model", type=str, default="gpt-4-1106-preview")
    parser.add_argument("--api-base", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--thinking-type", choices=["enabled", "disabled"], default=None)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-backoff", type=float, default=2.0)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--results-dir", type=str, default="baselines/results")
    args = parser.parse_args()

    import os

    api_key = args.api_key or os.environ.get(args.api_key_env, "")
    if not args.dry_run and not api_key:
        raise RuntimeError(f"Missing API key. Set {args.api_key_env} or pass --api-key.")

    spec = get_task_spec(args.dataset)
    split_data = maybe_slice_split(load_timecap_split(args.dataset, "test"), args.limit)
    run_dir = ensure_dir(Path(args.results_dir) / args.method / args.dataset / args.model.replace("/", "_"))

    rows = []
    y_pred = []
    parse_failed = 0

    for sample_id, x_time, y_true in zip(split_data.sample_ids, split_data.x_time, split_data.y):
        system_prompt, user_prompt = build_prompt(args.method, spec, x_time)
        response_text = ""
        error = None

        if not args.dry_run:
            try:
                response_text = chat_completion(
                    api_base=args.api_base,
                    api_key=api_key,
                    model=args.model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    thinking_type=args.thinking_type,
                    retries=args.retries,
                    retry_backoff=args.retry_backoff,
                )
            except RuntimeError as exc:
                error = str(exc)
        else:
            response_text = "<dry-run>"

        parsed = parse_label_text(response_text, spec) if not args.dry_run else None
        if parsed is None:
            parse_failed += 1
            parsed = 0

        y_pred.append(parsed)
        rows.append(
            {
                "sample_id": sample_id,
                "y_true": int(y_true),
                "y_pred": int(parsed),
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response_text": response_text,
                "error": error,
            }
        )
        if args.sleep:
            time.sleep(args.sleep)

    write_jsonl(run_dir / "responses.jsonl", rows)
    if args.dry_run:
        save_json(
            run_dir / "dry_run.json",
            {
                "method": args.method,
                "dataset": args.dataset,
                "model": args.model,
                "num_prompts": len(rows),
            },
        )
        print(json.dumps({"run_dir": str(run_dir), "num_prompts": len(rows)}, ensure_ascii=True, indent=2))
        return 0

    metrics = classification_metrics(split_data.y, np.asarray(y_pred))
    save_json(
        run_dir / "metrics.json",
        {
            **metrics,
            "method": args.method,
            "dataset": args.dataset,
            "model": args.model,
            "parse_failed": parse_failed,
            "note": (
                "These are TimeCAP event-classification adaptations of the original forecasting-oriented baselines. "
                "The LLM backbone defaults to GPT-4-1106-preview to match the public TimeCAP GPT-4 notebook setup."
            ),
        },
    )
    print(json.dumps({"run_dir": str(run_dir), "metrics": metrics, "parse_failed": parse_failed}, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
