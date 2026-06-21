from __future__ import annotations

import argparse
import json
import pickle as pkl
import random
import urllib.error
import urllib.request
import time
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from .evidence_schema import state_to_tokens, validate_state_payload
    from .llm_evidence_client import OpenAICompatibleLLMClient, load_env_files
    from .model_structured_evidence import TimeCAPStructuredEvidenceModel
    from .structured_evidence_dataset import StructuredEvidenceTimeCAPDataset, evidence_config_kwargs
except ImportError:
    from evidence_schema import state_to_tokens, validate_state_payload
    from llm_evidence_client import OpenAICompatibleLLMClient, load_env_files
    from model_structured_evidence import TimeCAPStructuredEvidenceModel
    from structured_evidence_dataset import StructuredEvidenceTimeCAPDataset, evidence_config_kwargs

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.common import (
    CITY_NAME,
    FINANCE_NAME,
    classification_metrics,
    ensure_dir,
    get_task_spec,
    load_timecap_split,
    maybe_slice_split,
    parse_label_text,
    save_json,
    write_jsonl,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run TimeCAP-style in-context prompting with structured evidence.")
    parser.add_argument("--dataset", default="weather_ny")
    parser.add_argument("--split", choices=["val", "test", "all"], default="test")
    parser.add_argument("--data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--evidence_root", default=str(REPO_ROOT / "artifacts" / "evidence_states"))
    parser.add_argument("--evidence_variant", default="heuristic_v1")
    parser.add_argument("--example_k", type=int, default=5)
    parser.add_argument(
        "--prompt_mode",
        choices=["summary", "evidence", "summary_plus_evidence"],
        default="evidence",
        help="What to place in the in-context examples and query body.",
    )
    parser.add_argument(
        "--retrieval_source",
        choices=["released", "structured_checkpoint"],
        default="released",
        help="Which embedding bank to use for top-k retrieval.",
    )
    parser.add_argument(
        "--released_embedding_path",
        default=None,
        help="Optional pickle file with released TimeCAP embeddings. Defaults to encoder/embeddings/<dataset>.pkl.",
    )
    parser.add_argument(
        "--structured_checkpoint",
        default=None,
        help="Optional structured-evidence checkpoint for computing retrieval embeddings on the fly.",
    )
    parser.add_argument("--run_name", default=None)
    parser.add_argument(
        "--output_root",
        default=str(REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_weather_incontext"),
    )
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry_backoff", type=float, default=2.0)
    parser.add_argument("--thinking_type", choices=["enabled", "disabled"], default=None)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true", default=False)
    parser.add_argument("--embedding_batch_size", type=int, default=256)
    parser.add_argument("--device", choices=["auto", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--top_k", type=int, default=4)
    return parser.parse_args()


def chat_completion_text(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    top_p: float,
    thinking_type: str | None,
    retries: int,
    retry_backoff: float,
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment; refusing to fall back to CPU.")
    if name == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _relative_path(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path)


def load_state(dataset: str, evidence_root: Path, evidence_variant: str, sample_id: str) -> dict:
    path = evidence_root / dataset / evidence_variant / f"{sample_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing evidence state: {path}")
    state = json.loads(path.read_text(encoding="utf-8"))
    errors = validate_state_payload(dataset, state)
    if errors:
        raise ValueError(f"Invalid evidence state {path}: {errors}")
    return state


def load_summary_text(dataset: str, sample_id: str) -> str:
    domain, _ = dataset.split("_", 1)
    path = REPO_ROOT / "dataset" / domain / "gpt_summary" / f"{sample_id}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing summary text: {path}")
    return path.read_text(encoding="utf-8").strip()


def render_context_text(dataset: str, sample_id: str, prompt_mode: str, evidence_root: Path, evidence_variant: str) -> str:
    state = load_state(dataset, evidence_root, evidence_variant, sample_id)
    evidence_text = state_to_tokens(state).strip()
    if prompt_mode == "evidence":
        return evidence_text

    summary_text = load_summary_text(dataset, sample_id)
    if prompt_mode == "summary":
        return summary_text

    return f"{summary_text}\n\nStructured evidence state:\n{evidence_text}"


def build_context_label(label: int, spec) -> str:
    if spec.domain == "weather":
        return "It rained." if label == 1 else "It did not rain."
    if spec.domain == "finance":
        if label == 0:
            return "It decreased."
        if label == 1:
            return "It stayed neutral."
        return "It increased."
    if spec.subset == "positive":
        return "It exceeded the average." if label == 1 else "It did not exceed the average."
    return "It exceeded the average." if label == 1 else "It did not exceed the average."


def _task_location(spec) -> str:
    if spec.domain == "weather":
        return CITY_NAME[spec.subset]
    if spec.domain == "finance":
        return FINANCE_NAME[spec.subset]
    if spec.subset == "positive":
        return "influenza positivity"
    return "mortality threshold"


def _outcome_instruction(spec) -> str:
    if spec.domain == "weather":
        return "Respond with either 'rain' or 'not rain'. Response should not include other terms."
    if spec.domain == "finance":
        return "Respond with either 'decrease', 'neutral', or 'increase'. Response should not include other terms."
    return "Respond with either 'exceed' or 'not exceed'. Response should not include other terms."


def build_prompt(spec, prompt_mode: str, example_texts: list[str], example_labels: list[int], query_text: str, example_k: int) -> tuple[str, str]:
    mode_name = {
        "summary": "summaries",
        "evidence": "structured evidence states",
        "summary_plus_evidence": "summaries and structured evidence states",
    }[prompt_mode]

    user_prompt = [
        f"Your task is to predict the next-horizon event for {_task_location(spec)}.",
        f"First, review the following {example_k} examples of {mode_name} and outcomes so that you can refer to when making predictions.\n",
    ]

    for idx, (text, label) in enumerate(zip(example_texts, example_labels), start=1):
        user_prompt.append(f"Example #{idx}:\n{text}\nOutcome #{idx}: {build_context_label(label, spec)}\n")

    user_prompt.append(f"The current observation window is summarized as follows:\n\n{query_text}\n")
    user_prompt.append(
        "Based on the understanding of the provided examples, predict the outcome of the current observation window. "
        f"{_outcome_instruction(spec)}"
    )

    return spec.system_prompt, "\n".join(user_prompt)


def load_embedding_bank(args, dataset: str, device: torch.device) -> tuple[list[str], np.ndarray]:
    if args.retrieval_source == "released":
        path = Path(args.released_embedding_path) if args.released_embedding_path else REPO_ROOT / "encoder" / "embeddings" / f"{dataset}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Missing released embedding bank: {path}")
        obj = pkl.load(path.open("rb"))
        if torch.is_tensor(obj):
            emb = obj.detach().cpu().numpy()
        else:
            emb = np.asarray(obj)
        all_split = load_timecap_split(dataset, "all")
        if len(all_split.sample_ids) != len(emb):
            raise ValueError(
                f"Embedding bank size mismatch: {len(emb)} embeddings vs {len(all_split.sample_ids)} samples"
            )
        return all_split.sample_ids, emb.astype(np.float32)

    if args.structured_checkpoint is None:
        raise ValueError("--structured_checkpoint is required when --retrieval_source structured_checkpoint")

    dataset_obj = StructuredEvidenceTimeCAPDataset(
        dataset=dataset,
        flag="ALL",
        data_root=Path(args.data_root),
        evidence_root=Path(args.evidence_root),
        evidence_variant=args.evidence_variant,
        top_k=args.top_k,
    )
    loader = DataLoader(dataset_obj, batch_size=args.embedding_batch_size, shuffle=False, num_workers=args.num_workers)
    configs = SimpleNamespace(
        task_name="classification",
        seq_len=dataset_obj.seq_len,
        pred_len=0,
        enc_in=dataset_obj.num_feature,
        num_class=len(dataset_obj.class_names),
        d_model=64,
        n_heads=8,
        e_layers=1,
        d_ff=128,
        dropout=0.05,
        factor=1,
        output_attention=False,
        activation="gelu",
        evidence_layers=1,
        patch_encoder="phase",
        phase_period=6,
        evidence_mode="structured",
        fusion_mode="append",
        freq_mode="none",
        retrieval_mode="none",
        retrieval_top_k=args.top_k,
        retrieval_temperature=0.2,
        **evidence_config_kwargs(dataset, args.top_k),
    )
    model = TimeCAPStructuredEvidenceModel(configs, device=device).float().to(device)
    try:
        state_dict = torch.load(args.structured_checkpoint, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(args.structured_checkpoint, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    embeddings = []
    with torch.no_grad():
        for batch_x_time, batch_evidence, _labels in loader:
            batch_x_time = batch_x_time.float().to(device)
            batch_evidence = {key: value.to(device) for key, value in batch_evidence.items()}
            _logits, emb = model(batch_x_time, batch_evidence)
            embeddings.append(emb.detach().cpu())

    emb = torch.cat(embeddings, dim=0).numpy().astype(np.float32)
    all_split = load_timecap_split(dataset, "all")
    return all_split.sample_ids, emb


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(matrix, axis=1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return matrix / denom


def retrieve_top_k(query_vec: np.ndarray, candidate_matrix: np.ndarray, candidate_ids: list[str], candidate_labels: np.ndarray, k: int) -> list[dict]:
    q = query_vec.astype(np.float32)
    q = q / max(np.linalg.norm(q), 1e-12)
    scores = candidate_matrix @ q
    top_k = min(k, len(scores))
    order = np.argsort(-scores)[:top_k]
    return [
        {
            "sample_id": candidate_ids[idx],
            "label": int(candidate_labels[idx]),
            "score": float(scores[idx]),
        }
        for idx in order
    ]


def build_example_text(dataset: str, sample_id: str, prompt_mode: str, evidence_root: Path, evidence_variant: str) -> str:
    return render_context_text(dataset, sample_id, prompt_mode, evidence_root, evidence_variant)


def main() -> int:
    env_candidates = []
    custom_env = Path.cwd() / ".env"
    if custom_env.exists():
        env_candidates.append(custom_env)
    repo_env = REPO_ROOT / ".env"
    if repo_env.exists():
        env_candidates.append(repo_env)
    exp_env = Path(__file__).resolve().parents[1] / ".env"
    if exp_env.exists():
        env_candidates.append(exp_env)
    load_env_files(env_candidates)

    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)

    spec = get_task_spec(args.dataset)
    query_split = maybe_slice_split(load_timecap_split(args.dataset, args.split), args.limit)
    train_split = load_timecap_split(args.dataset, "train")
    all_sample_ids, emb_bank = load_embedding_bank(args, args.dataset, device)

    emb_by_id = {sample_id: emb_bank[idx] for idx, sample_id in enumerate(all_sample_ids)}
    candidate_ids = []
    candidate_labels = []
    candidate_vecs = []
    for sample_id, label in zip(train_split.sample_ids, train_split.y):
        if sample_id not in emb_by_id:
            continue
        candidate_ids.append(sample_id)
        candidate_labels.append(int(label))
        candidate_vecs.append(emb_by_id[sample_id])

    if not candidate_vecs:
        raise RuntimeError("No retrieval candidates were loaded.")

    candidate_matrix = normalize_rows(np.asarray(candidate_vecs, dtype=np.float32))
    candidate_labels = np.asarray(candidate_labels, dtype=np.int64)

    run_name = args.run_name or (
        f"{args.dataset}_incontext_{args.prompt_mode}_k{args.example_k}"
        f"_retr{args.retrieval_source}"
        f"{'_ckpt' if args.retrieval_source == 'structured_checkpoint' else ''}"
        f"_seed{args.seed}"
    )
    run_dir = ensure_dir(Path(args.output_root) / run_name)

    base_url = None
    model_name = None
    api_key = None
    if not args.dry_run:
        from os import getenv

        base_url = args.base_url or getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        model_name = args.model or getenv("OPENAI_MODEL", "gpt-4.1-mini")
        api_key = args.api_key or getenv(args.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Missing API key. Set {args.api_key_env} or pass --api-key.")

    rows = []
    valid_true = []
    y_pred = []
    parse_failed = 0

    for sample_id, y_true in zip(query_split.sample_ids, query_split.y):
        query_text = build_example_text(args.dataset, sample_id, args.prompt_mode, Path(args.evidence_root), args.evidence_variant)
        query_vec = emb_by_id[sample_id]
        retrieved = retrieve_top_k(query_vec, candidate_matrix, candidate_ids, candidate_labels, args.example_k)

        example_texts = [
            build_example_text(args.dataset, item["sample_id"], args.prompt_mode, Path(args.evidence_root), args.evidence_variant)
            for item in retrieved
        ]
        example_labels = [item["label"] for item in retrieved]
        system_prompt, user_prompt = build_prompt(spec, args.prompt_mode, example_texts, example_labels, query_text, len(retrieved))

        response_text = "<dry-run>" if args.dry_run else ""
        error = None
        if not args.dry_run:
            try:
                response_text = chat_completion_text(
                    base_url=base_url,
                    api_key=api_key,
                    model=model_name,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    top_p=args.top_p,
                    thinking_type=args.thinking_type,
                    retries=args.retries,
                    retry_backoff=args.retry_backoff,
                )
            except Exception as exc:
                error = str(exc)

        parsed = parse_label_text(response_text, spec) if not args.dry_run else None
        if parsed is None:
            parse_failed += 1
            parsed_for_metrics = None
        else:
            parsed_for_metrics = parsed

        if parsed_for_metrics is not None:
            valid_true.append(int(y_true))
            y_pred.append(parsed_for_metrics)
        rows.append(
            {
                "sample_id": sample_id,
                "y_true": int(y_true),
                "y_pred": int(parsed) if parsed is not None else None,
                "retrieved": retrieved,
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
                "dataset": args.dataset,
                "split": args.split,
                "prompt_mode": args.prompt_mode,
                "retrieval_source": args.retrieval_source,
                "num_prompts": len(rows),
            },
        )
        print(json.dumps({"run_dir": _relative_path(run_dir), "num_prompts": len(rows)}, ensure_ascii=True, indent=2))
        return 0

    metrics = classification_metrics(np.asarray(valid_true), np.asarray(y_pred)) if y_pred else {
        "n": 0,
        "accuracy": float("nan"),
        "f1_micro": float("nan"),
        "f1_macro": float("nan"),
        "auroc": float("nan"),
    }
    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "prompt_mode": args.prompt_mode,
        "retrieval_source": args.retrieval_source,
        "example_k": args.example_k,
        "seed": args.seed,
        "device": str(device),
        "run_dir": _relative_path(run_dir),
        "metrics": metrics,
        "parse_failed": parse_failed,
        "baseline": {
            "note": "This script is a TimeCAP-style in-context ablation entry point.",
        },
    }
    save_json(run_dir / "metrics.json", summary)
    print(json.dumps(summary, ensure_ascii=True, indent=2, allow_nan=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
