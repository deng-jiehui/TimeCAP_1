from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SRC_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SRC_ROOT.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from llm_evidence_client import OpenAICompatibleLLMClient, load_env_files


PROMPT_VERSION = "timecap_gpt_contextualize_faithful_v1"
DEFAULT_RUN_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_timecap_deepseek_summaries"
)
CITY_NAMES = {"ny": "New York City", "hs": "Houston", "sf": "San Francisco"}


@dataclass(frozen=True)
class SourceSpec:
    key: str
    domain: str
    target: str
    data_file: str
    indices_file: str
    window_size: int
    downstream_datasets: tuple[str, ...]


SOURCES = {
    "finance": SourceSpec(
        "finance",
        "finance",
        "shared",
        "time_series.pkl",
        "indices.pkl",
        20,
        ("finance_sp500", "finance_nikkei"),
    ),
    "weather_ny": SourceSpec(
        "weather_ny", "weather", "ny", "time_series_ny.pkl", "indices.pkl", 24, ("weather_ny",)
    ),
    "weather_sf": SourceSpec(
        "weather_sf", "weather", "sf", "time_series_sf.pkl", "indices.pkl", 24, ("weather_sf",)
    ),
    "weather_hs": SourceSpec(
        "weather_hs", "weather", "hs", "time_series_hs.pkl", "indices.pkl", 24, ("weather_hs",)
    ),
    "healthcare_positive": SourceSpec(
        "healthcare_positive",
        "healthcare",
        "positive",
        "time_series_positive.pkl",
        "indices_positive.pkl",
        20,
        ("healthcare_positive",),
    ),
    "healthcare_mortality": SourceSpec(
        "healthcare_mortality",
        "healthcare",
        "mortality",
        "time_series_mortality.pkl",
        "indices_mortality.pkl",
        20,
        ("healthcare_mortality",),
    ),
}


@dataclass(frozen=True)
class SummaryTask:
    source: str
    sample_id: int
    position: int
    window_start: int
    window_end_exclusive: int
    messages: list[dict[str, str]]
    prompt_hash: str
    summary_path: Path
    response_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate DeepSeek summaries for the original TimeCAP datasets.")
    parser.add_argument("--sources", default=",".join(SOURCES))
    parser.add_argument("--data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--run_root", default=str(DEFAULT_RUN_ROOT))
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--thinking_type", choices=["disabled"], default="disabled")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--retry_backoff", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit_per_source", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--no_resume", action="store_true")
    return parser.parse_args()


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "model"


def digest(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n")


def series(window: Any, column: int, numeric: bool = True) -> str:
    if numeric:
        return "|".join(f"{float(value):.2f}" for value in window[:, column])
    return "|".join(str(value) for value in window[:, column])


def finance_messages(window: Any) -> list[dict[str, str]]:
    system = (
        "Your job is to act as a professional finance analyst. You will write a high-quality report "
        "that is informative and helps in understanding the current financial situation."
    )
    names = (
        "S&P 500",
        "VIX (Volatility Index)",
        "Nikkei 225",
        "FTSE 100",
        "Gold Futures",
        "Crude Oil Futures",
        "Exchange rate for EUR/USD",
        "Exchange rate for USD/JYP",
        "Exchange rate for USD/CNY",
    )
    indicators = "\n".join(f"- {name}: {series(window, column)}" for column, name in enumerate(names, 1))
    user = (
        "Your task is to analyze key financial indicators over the last 20 market days.\n\n"
        "Review the time-series data provided for the last 20 market days. Each time-series consists "
        "of daily values separated by a '|' token for the following indicators:\n"
        f"{indicators}\n\nBased on this time-series data, write a concise report that provides insights "
        "crucial for understanding the current financial situation. Your report should be limited to five "
        "sentences, yet comprehensive, highlighting key trends and considering their potential impact on the "
        "market. Do not write numerical values while writing the report."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def weather_messages(window: Any, city: str) -> list[dict[str, str]]:
    full_name = CITY_NAMES[city]
    system = (
        "Your job is to act as a professional weather analyst. You will write a high-quality report that is "
        "informative and helps in understanding the current weather situation."
    )
    indicators = "\n".join(
        (
            f"- Temperature (Kelvin): {series(window, 2)}",
            f"- Humidity (%): {series(window, 0)}",
            f"- Air Pressure (hPa): {series(window, 1)}",
            f"- Wind Speed (m/s): {series(window, 3)}",
            f"- Wind Direction (degrees): {series(window, 4)}",
        )
    )
    user = (
        f"Your task is to analyze key weather indicators in {full_name} over the last 24 hours.\n\n"
        "Review the time-series data provided for the last 24 hours. Each time-series consists of hourly "
        "values separated by a '|' token for the following indicators:\n"
        f"{indicators}\n\nBased on this time-series data, write a concise report that provides insights "
        "crucial for understanding the current weather situation. Your report should be limited to five "
        f"sentences, yet comprehensive, highlighting key trends and considering their potential impact on the "
        f"weather in {full_name}. Do not write numerical values while writing the report."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def healthcare_messages(window: Any, indicator: str) -> list[dict[str, str]]:
    system = (
        "Your job is to act as a professional healthcare analyst. You will write a high-quality report that "
        "is informative and helps understand the current healthcare situation."
    )
    if indicator == "positive":
        prefix = (
            "Your task is to analyze the respiratory specimens testing positive for influenza over the last "
            "20 weeks. The average ratio of positive speciemens is 6.26%."
        )
        indicators = "\n".join(
            (
                f"- Number of specimens tested: {series(window, 1, numeric=False)}",
                f"- Number of positive specimens for Influenza A: {series(window, 2, numeric=False)}",
                f"- Number of positive specimens for Influenza B: {series(window, 3, numeric=False)}",
                f"- Ratio of positive specimens (%): {series(window, 4)}",
                f"- Ratio of positive specimens for Influenza A (%): {series(window, 5)}",
                f"- Ratio of positive specimens for Influenza B (%): {series(window, 6)}",
            )
        )
    else:
        prefix = (
            "Your task is to analyze the mortality from Influenza or Pneumonia over the last 20 weeks. "
            "The average ratio of mortality from Influenza or Pneumonia to the total number of death is 7.84%."
        )
        indicators = "\n".join(
            (
                f"- Total number of death: {series(window, 3, numeric=False)}",
                f"- Number of death from influenza: {series(window, 1, numeric=False)}",
                f"- Number of death from pneumonia: {series(window, 2, numeric=False)}",
                f"- Ratio of mortality from Influenza or Pneumonia (%): {series(window, 4)}",
            )
        )
    user = (
        f"{prefix}\n\nReview the time-series data provided for the last 20 weeks. Each time-series consists "
        "of weekly values separated by a '|' token for the following indicators:\n"
        f"{indicators}\n\nBased on this time-series data, write a concise report that provides insights "
        "crucial for understanding the current healthcare situation. Your report should be limited to five "
        "sentences, yet comprehensive, highlighting key trends and considering their potential impact on the "
        "healthcare system. Do not write redundant information."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def summary_filename(spec: SourceSpec, sample_id: int) -> str:
    if spec.domain == "finance":
        return f"{sample_id}.txt"
    if spec.domain == "weather":
        return f"{spec.target}_{sample_id}.txt"
    return f"{sample_id}_{spec.target}.txt"


def build_tasks(spec: SourceSpec, data_root: Path, run_dir: Path, limit: int | None) -> tuple[list[SummaryTask], dict[str, str]]:
    source_root = data_root / spec.domain
    data_path = source_root / spec.data_file
    indices_path = source_root / spec.indices_file
    data = load_pickle(data_path)
    indices = [int(value) for value in load_pickle(indices_path)]
    if limit is not None:
        indices = indices[:limit]
    tasks = []
    for position, sample_id in enumerate(indices):
        window_end = sample_id + spec.window_size
        if sample_id < 0 or window_end > len(data):
            raise ValueError(f"Invalid window for {spec.key}:{sample_id}: [{sample_id}, {window_end})")
        window = data[sample_id:window_end]
        if spec.domain == "finance":
            messages = finance_messages(window)
        elif spec.domain == "weather":
            messages = weather_messages(window, spec.target)
        else:
            messages = healthcare_messages(window, spec.target)
        prompt_hash = digest({"prompt_version": PROMPT_VERSION, "messages": messages})
        filename = summary_filename(spec, sample_id)
        tasks.append(
            SummaryTask(
                source=spec.key,
                sample_id=sample_id,
                position=position,
                window_start=sample_id,
                window_end_exclusive=window_end,
                messages=messages,
                prompt_hash=prompt_hash,
                summary_path=run_dir / "summaries" / spec.domain / filename,
                response_path=run_dir / "responses" / spec.key / filename.replace(".txt", ".json"),
            )
        )
    return tasks, {str(data_path): sha256_file(data_path), str(indices_path): sha256_file(indices_path)}


def reusable(task: SummaryTask) -> bool:
    if not task.summary_path.exists() or not task.response_path.exists():
        return False
    record = json.loads(task.response_path.read_text(encoding="utf-8"))
    if record.get("prompt_hash") != task.prompt_hash:
        raise RuntimeError(f"Prompt hash mismatch for existing response: {task.response_path}")
    return bool(task.summary_path.read_text(encoding="utf-8").strip())


def call_one(client: OpenAICompatibleLLMClient, task: SummaryTask, args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    errors = []
    for attempt in range(args.retries + 1):
        try:
            response = client.chat(task.messages, seed=args.seed)
            choices = response.get("choices", [])
            content = choices[0].get("message", {}).get("content", "") if choices else ""
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty summary response")
            return {
                "source": task.source,
                "sample_id": task.sample_id,
                "position": task.position,
                "window_start": task.window_start,
                "window_end_exclusive": task.window_end_exclusive,
                "prompt_version": PROMPT_VERSION,
                "prompt_hash": task.prompt_hash,
                "model": args.model,
                "seed": args.seed,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
                "thinking_type": args.thinking_type,
                "summary": content.strip(),
                "usage": response.get("usage"),
                "response_id": response.get("id"),
                "finish_reason": choices[0].get("finish_reason") if choices else None,
                "attempts": attempt + 1,
                "retry_errors": errors,
                "elapsed_seconds": time.monotonic() - started,
            }
        except Exception as exc:
            errors.append(str(exc))
            if attempt >= args.retries:
                raise RuntimeError(" | ".join(errors)) from exc
            time.sleep(min(args.retry_backoff * (2**attempt), 60.0))
    raise AssertionError("unreachable")


def locked_config(args: argparse.Namespace) -> None:
    expected = ("deepseek-v4-flash", 0.7, 1.0, 2048, 2022, "disabled")
    actual = (args.model, args.temperature, args.top_p, args.max_tokens, args.seed, args.thinking_type)
    if actual != expected:
        raise ValueError(f"Locked summary protocol requires {expected}, got {actual}")
    if not 1 <= args.workers <= 2:
        raise ValueError("workers must be 1 or 2")


def main() -> None:
    load_env_files(
        [
            Path.cwd() / ".env",
            REPO_ROOT / ".env",
            REPO_ROOT / "experiments" / "time_series_multimodal_tta" / ".env",
        ]
    )
    args = parse_args()
    locked_config(args)
    selected = [value.strip() for value in args.sources.split(",") if value.strip()]
    unknown = sorted(set(selected) - set(SOURCES))
    if unknown:
        raise ValueError(f"Unknown sources: {unknown}")
    run_name = args.run_name or f"original-seven_{slugify(args.model)}_temp-{args.temperature:g}_seed-{args.seed}"
    run_dir = Path(args.run_root) / run_name
    data_root = Path(args.data_root)
    tasks = []
    input_hashes = {}
    source_counts = {}
    for key in selected:
        source_tasks, hashes = build_tasks(SOURCES[key], data_root, run_dir, args.limit_per_source)
        tasks.extend(source_tasks)
        input_hashes.update(hashes)
        source_counts[key] = len(source_tasks)

    protocol = {
        "prompt_version": PROMPT_VERSION,
        "model": args.model,
        "base_url": args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "thinking_type": args.thinking_type,
        "workers": args.workers,
        "sources": selected,
        "source_counts": source_counts,
        "unique_summary_count": len(tasks),
        "downstream_datasets": sorted({name for key in selected for name in SOURCES[key].downstream_datasets}),
        "input_sha256": input_hashes,
        "labels_loaded": False,
        "future_rows_loaded": False,
        "original_gpt_summaries_read": False,
        "original_gpt_summaries_overwritten": False,
        "prompt_hash_set_sha256": digest(sorted(task.prompt_hash for task in tasks)),
    }
    write_json(run_dir / "protocol.json", protocol)
    write_json(
        run_dir / "protocol_audit.json",
        {
            "passed": True,
            "task_count": len(tasks),
            "unique_prompt_hashes": len({task.prompt_hash for task in tasks}),
            "all_windows_in_bounds": True,
            "labels_or_future_data_loaded": False,
            "finance_shared_across_two_tasks": "finance" in selected,
        },
    )
    if args.dry_run:
        print(json.dumps(protocol, ensure_ascii=True, indent=2, sort_keys=True))
        return

    client = OpenAICompatibleLLMClient(
        base_url=protocol["base_url"],
        model=args.model,
        api_key=args.api_key,
        api_key_env=args.api_key_env,
        timeout=args.timeout,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
        extra_payload={"thinking": {"type": args.thinking_type}},
    )
    pending = tasks if args.no_resume else [task for task in tasks if not reusable(task)]
    reused_count = len(tasks) - len(pending)
    failures = []
    generated = 0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_task = {executor.submit(call_one, client, task, args): task for task in pending}
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                record = future.result()
                write_json(task.response_path, record)
                atomic_write_text(task.summary_path, record["summary"] + "\n")
                generated += 1
            except Exception as exc:
                failures.append({"source": task.source, "sample_id": task.sample_id, "error": str(exc)})
            completed = generated + len(failures)
            if completed % 25 == 0 or completed == len(pending):
                print(f"completed={completed}/{len(pending)} generated={generated} failed={len(failures)}", flush=True)

    manifest = {
        **protocol,
        "run_dir": str(run_dir),
        "requested": len(tasks),
        "generated": generated,
        "reused": reused_count,
        "failed": len(failures),
        "failures": failures[:100],
        "elapsed_seconds": time.monotonic() - started,
        "complete": not failures and generated + reused_count == len(tasks),
    }
    write_json(run_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
