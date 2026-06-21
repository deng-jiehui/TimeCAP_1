from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from .evidence_schema import state_to_tokens, validate_state_payload
    from .llm_evidence_client import (
        OpenAICompatibleLLMClient,
        generate_structured_evidence_state,
        load_env_files,
        sample_id_from_record,
    )
except ImportError:
    from evidence_schema import state_to_tokens, validate_state_payload
    from llm_evidence_client import (
        OpenAICompatibleLLMClient,
        generate_structured_evidence_state,
        load_env_files,
        sample_id_from_record,
    )


REPO_ROOT = Path(__file__).resolve().parents[3]


def parse_args():
    parser = argparse.ArgumentParser(description="Generate structured evidence states with an LLM API.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input_path", required=True, help="JSON or JSONL file with sample_id and context_text.")
    parser.add_argument("--variant", default="llm_v1")
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--output_root", default=str(REPO_ROOT / "artifacts" / "evidence_states"))
    parser.add_argument("--token_root", default=str(REPO_ROOT / "artifacts" / "evidence_tokens"))
    parser.add_argument("--write_tokens", action="store_true", default=True)
    parser.add_argument("--no_write_tokens", action="store_true", default=False)
    parser.add_argument("--base_url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=1200)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--continue_on_error", action="store_true", default=False)
    return parser.parse_args()


def load_records(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)
        return

    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            for item in payload:
                yield item
            return
        if isinstance(payload, dict):
            yield payload
            return
        raise ValueError("JSON input must be either a list or a dict.")

    raise ValueError("input_path must end with .json or .jsonl")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def main() -> None:
    env_candidates = []
    custom_env = os.getenv("TIMECAP_ENV_FILE")
    if custom_env:
        env_candidates.append(Path(custom_env))
    env_candidates.extend(
        [
            Path.cwd() / ".env",
            REPO_ROOT / ".env",
            Path(__file__).resolve().parents[1] / ".env",
        ]
    )
    load_env_files(env_candidates)

    args = parse_args()
    input_path = Path(args.input_path)
    output_dir = Path(args.output_root) / args.dataset / args.variant
    token_dir = Path(args.token_root) / args.dataset / args.variant
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.write_tokens and not args.no_write_tokens:
        token_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAICompatibleLLMClient(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        api_key_env=args.api_key_env,
        timeout=args.timeout,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
    )

    generated = 0
    failed = []
    records = load_records(input_path)
    for idx, record in enumerate(records):
        if args.limit is not None and idx >= args.limit:
            break

        try:
            sample_id = sample_id_from_record(args.dataset, record)
            context_text = record.get("context_text") or record.get("text") or record.get("content")
            if not context_text:
                raise ValueError("Each record must contain context_text, text, or content.")
            task = record.get("task")
            extra_context = record.get("extra_context")

            state = generate_structured_evidence_state(
                client=client,
                dataset=args.dataset,
                sample_id=sample_id,
                context_text=str(context_text),
                top_k=args.top_k,
                task=task,
                extra_context=extra_context,
                retries=args.retries,
            )
            errors = validate_state_payload(args.dataset, state, expected_top_k=args.top_k)
            if errors:
                raise ValueError(f"Generated invalid state for {sample_id}: {errors}")

            save_json(output_dir / f"{sample_id}.json", state)
            if args.write_tokens and not args.no_write_tokens:
                (token_dir / f"{sample_id}.txt").write_text(state_to_tokens(state), encoding="utf-8")
            generated += 1
        except Exception as exc:
            failed.append({"index": idx, "error": str(exc), "record": record})
            if not args.continue_on_error:
                raise
        finally:
            if args.sleep > 0:
                import time

                time.sleep(args.sleep)

    manifest = {
        "dataset": args.dataset,
        "variant": args.variant,
        "source": str(input_path),
        "output_dir": str(output_dir.relative_to(REPO_ROOT) if output_dir.is_relative_to(REPO_ROOT) else output_dir),
        "token_dir": str(token_dir.relative_to(REPO_ROOT) if token_dir.is_relative_to(REPO_ROOT) else token_dir),
        "model": args.model,
        "base_url": args.base_url,
        "top_k": args.top_k,
        "generated": generated,
        "failed": len(failed),
        "failures": failed[:10],
    }
    save_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
