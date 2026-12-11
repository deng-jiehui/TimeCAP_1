from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

try:
    from .common import REPO_ROOT, compact_text, write_json
except ImportError:
    from common import REPO_ROOT, compact_text, write_json


DEFAULT_MODEL_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "models"
    / "Qwen3-Embedding-0.6B"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "timecap"
    / "qwen3_summary_embeddings_record_aligned_v1.npz"
)
SCHEMA_VERSION = "timecap_qwen3_summary_embeddings_v2"
TIMECAP_FINANCE_DATASETS = ("finance_sp500", "finance_nikkei")
TIMECAP_WEATHER_DATASETS = ("weather_ny", "weather_sf", "weather_hs")
TIMECAP_HEALTHCARE_DATASETS = ("healthcare_mortality", "healthcare_positive")
TIMECAP_DATASETS = (*TIMECAP_FINANCE_DATASETS, *TIMECAP_WEATHER_DATASETS, *TIMECAP_HEALTHCARE_DATASETS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build frozen Qwen3 embeddings for TimeCAP GPT summaries."
    )
    parser.add_argument("--data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument(
        "--summary_root",
        default=None,
        help=(
            "Optional external root containing finance/, weather/, and healthcare/ summary directories. "
            "When omitted, read dataset/<domain>/gpt_summary as before."
        ),
    )
    parser.add_argument("--model_dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_seq_len", type=int, default=32768)
    parser.add_argument("--max_text_chars", type=int, default=4000)
    parser.add_argument(
        "--datasets",
        default=",".join(TIMECAP_DATASETS),
        help="Comma-separated TimeCAP dataset ids to materialize as sample_id prefixes.",
    )
    parser.add_argument(
        "--instruction",
        default="Represent this time-series summary for downstream classification.",
    )
    parser.add_argument(
        "--source",
        choices=["records", "summary_files"],
        default="records",
        help=(
            "records aligns embeddings exactly to the TimeCAP loader sample_ids; "
            "summary_files preserves the legacy behavior of embedding every summary file."
        ),
    )
    parser.add_argument("--normalize_embeddings", action="store_true", default=True)
    parser.add_argument("--no_normalize_embeddings", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=None, help="Optional first-N summaries for smoke tests.")
    return parser.parse_args()


def parse_datasets(value: str) -> list[str]:
    datasets = [part.strip() for part in value.split(",") if part.strip()]
    invalid = [name for name in datasets if name not in TIMECAP_DATASETS]
    if invalid:
        raise ValueError(f"Unsupported TimeCAP dataset(s): {invalid}")
    if not datasets:
        raise ValueError("--datasets must contain at least one dataset.")
    return datasets


def summary_paths_for_dataset(
    data_root: Path,
    dataset: str,
    summary_root: Path | None = None,
) -> list[tuple[str, Path]]:
    if dataset in TIMECAP_FINANCE_DATASETS:
        summary_dir = summary_root / "finance" if summary_root else data_root / "finance" / "gpt_summary"
        if not summary_dir.exists():
            raise FileNotFoundError(f"Missing TimeCAP finance summary directory: {summary_dir}")
        return [(path.stem, path) for path in sorted(summary_dir.glob("*.txt"), key=lambda item: int(item.stem))]

    if dataset in TIMECAP_WEATHER_DATASETS:
        city = dataset.split("_", 1)[1]
        summary_dir = summary_root / "weather" if summary_root else data_root / "weather" / "gpt_summary"
        if not summary_dir.exists():
            raise FileNotFoundError(f"Missing TimeCAP weather summary directory: {summary_dir}")
        rows = []
        for path in sorted(summary_dir.glob(f"{city}_*.txt"), key=lambda item: item.stem):
            parts = path.stem.split("_", 1)
            if len(parts) == 2 and parts[1]:
                rows.append((parts[1], path))
        return rows

    if dataset in TIMECAP_HEALTHCARE_DATASETS:
        indicator = dataset.split("_", 1)[1]
        summary_dir = summary_root / "healthcare" if summary_root else data_root / "healthcare" / "gpt_summary"
        if not summary_dir.exists():
            raise FileNotFoundError(f"Missing TimeCAP healthcare summary directory: {summary_dir}")
        rows = []
        for path in sorted(summary_dir.glob(f"*_{indicator}.txt"), key=lambda item: item.stem):
            raw_id = path.stem[: -(len(indicator) + 1)]
            if raw_id:
                rows.append((raw_id, path))
        return rows

    raise ValueError(f"Unsupported TimeCAP dataset: {dataset}")


def load_sentence_transformer(model_dir: Path, device: str, max_seq_len: int):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(model_dir),
        device=device,
        trust_remote_code=True,
        local_files_only=True,
    )
    if max_seq_len > 0:
        model.max_seq_length = max_seq_len
    return model


def load_timecap_records_for_alignment(dataset: str, data_root: Path) -> list[dict]:
    try:
        from .train_structured_only import load_timecap_records
    except ImportError:
        from train_structured_only import load_timecap_records

    records, _meta = load_timecap_records(dataset, data_root)
    return records


def aligned_summary_rows(
    data_root: Path,
    dataset: str,
    summary_root: Path | None = None,
) -> tuple[list[tuple[str, str, Path]], dict]:
    paths_by_raw_id = dict(summary_paths_for_dataset(data_root, dataset, summary_root))
    rows: list[tuple[str, str, Path]] = []
    missing: list[str] = []
    records = load_timecap_records_for_alignment(dataset, data_root)
    for record in records:
        sample_id = str(record.get("sample_id", ""))
        prefix = f"{dataset}_"
        if not sample_id.startswith(prefix):
            raise ValueError(f"Unexpected sample_id for {dataset}: {sample_id!r}")
        raw_id = sample_id[len(prefix) :]
        path = paths_by_raw_id.get(raw_id)
        if path is None:
            missing.append(raw_id)
            continue
        rows.append((sample_id, raw_id, path))
    if missing:
        raise FileNotFoundError(f"Missing {dataset} summary files for raw ids: {missing[:10]}")
    extras = sorted(set(paths_by_raw_id) - {raw_id for _sample_id, raw_id, _path in rows})
    return rows, {
        "records": len(records),
        "matched": len(rows),
        "missing": len(missing),
        "extra_summary_files": len(extras),
        "extra_summary_file_ids_preview": extras[:10],
    }


def main() -> None:
    args = parse_args()
    normalize_embeddings = args.normalize_embeddings and not args.no_normalize_embeddings
    data_root = Path(args.data_root)
    summary_root = Path(args.summary_root) if args.summary_root else None
    model_dir = Path(args.model_dir)
    output_path = Path(args.output)
    datasets = parse_datasets(args.datasets)

    if not model_dir.exists():
        raise FileNotFoundError(f"Missing local model directory: {model_dir}")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sample_ids: list[str] = []
    raw_ids: list[str] = []
    dataset_index: list[str] = []
    texts: list[str] = []
    text_chars: list[int] = []
    alignment: dict[str, dict] = {}
    for dataset in datasets:
        if args.source == "records":
            rows, alignment[dataset] = aligned_summary_rows(data_root, dataset, summary_root)
        else:
            raw_rows = summary_paths_for_dataset(data_root, dataset, summary_root)
            rows = [(f"{dataset}_{raw_id}", raw_id, path) for raw_id, path in raw_rows]
            alignment[dataset] = {
                "records": None,
                "matched": len(rows),
                "missing": None,
                "extra_summary_files": 0,
                "extra_summary_file_ids_preview": [],
            }
        if args.limit is not None:
            rows = rows[: max(0, args.limit)]
        for sample_id, raw_id, path in rows:
            text = compact_text(path.read_text(encoding="utf-8"), max_chars=args.max_text_chars)
            if args.instruction and text:
                text = f"{args.instruction.strip()}\n{text}"
            sample_ids.append(sample_id)
            raw_ids.append(raw_id)
            dataset_index.append(dataset)
            texts.append(text)
            text_chars.append(len(text))

    model = load_sentence_transformer(model_dir, device=args.device, max_seq_len=args.max_seq_len)
    if texts:
        raw_embeddings = model.encode(
            texts,
            batch_size=args.batch_size,
            normalize_embeddings=normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)
        dim = int(raw_embeddings.shape[-1])
    else:
        raw_embeddings = np.zeros((0, 0), dtype=np.float32)
        dim = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        sample_ids=np.asarray(sample_ids, dtype="U96"),
        raw_summary_ids=np.asarray(raw_ids, dtype="U32"),
        datasets=np.asarray(dataset_index, dtype="U32"),
        embeddings=raw_embeddings,
        text_chars=np.asarray(text_chars, dtype=np.int32),
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "data_root": str(data_root),
        "summary_root": str(summary_root) if summary_root else None,
        "model_dir": str(model_dir),
        "output": str(output_path),
        "datasets": datasets,
        "source": args.source,
        "alignment": alignment,
        "raw_summaries": len(raw_ids),
        "records": len(sample_ids),
        "embedding_dim": dim,
        "max_text_chars": args.max_text_chars,
        "normalize_embeddings": normalize_embeddings,
        "instruction": args.instruction,
        "device": args.device,
    }
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
