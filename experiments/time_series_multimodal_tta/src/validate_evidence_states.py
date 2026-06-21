from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from evidence_schema import evidence_summary_text, supports_for_dataset, validate_state_payload


REPO_ROOT = Path(__file__).resolve().parents[3]


def validate_dir(dataset: str, variant: str, top_k: int | None, limit: int | None):
    state_dir = REPO_ROOT / "artifacts" / "evidence_states" / dataset / variant
    if not state_dir.is_dir():
        raise FileNotFoundError(f"Missing evidence state directory: {state_dir}")

    files = sorted(path for path in state_dir.glob("*.json") if path.name != "manifest.json")
    if limit is not None:
        files = files[:limit]

    errors = []
    support_counter = Counter()
    uncertainty_counter = Counter()
    examples = []

    for path in files:
        state = json.loads(path.read_text(encoding="utf-8"))
        state_errors = validate_state_payload(dataset, state, expected_top_k=top_k)
        if state_errors:
            errors.append({"file": str(path), "errors": state_errors})
            continue

        for row in state["evidence"]:
            support_counter[row["support"]] += 1
        uncertainty_counter[state["uncertainty"]] += 1
        if len(examples) < 3:
            examples.append({"sample_id": state["sample_id"], "summary": evidence_summary_text(state)})

    report = {
        "dataset": dataset,
        "variant": variant,
        "checked_files": len(files),
        "num_errors": len(errors),
        "support_counts": dict(sorted(support_counter.items())),
        "uncertainty_counts": dict(sorted(uncertainty_counter.items())),
        "allowed_supports": sorted(supports_for_dataset(dataset)),
        "examples": examples,
        "errors": errors[:10],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if errors:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="Validate structured TimeCAP evidence states.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--variant", default="heuristic_v1")
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    validate_dir(args.dataset, args.variant, args.top_k, args.limit)


if __name__ == "__main__":
    main()
