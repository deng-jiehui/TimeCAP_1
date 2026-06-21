import argparse
import re
from pathlib import Path

import numpy as np

from encoder.result_utils import derive_test_split_arrays, repo_root, save_result_bundle


EXPECTED_ENCODER_DATASETS = [
    "weather_hs",
    "weather_ny",
    "weather_sf",
    "finance_nikkei",
    "finance_sp500",
    "healthcare_mortality",
    "healthcare_positive",
]


def _result_dirs(results_root: Path, dataset: str):
    pattern = re.compile(re.escape(dataset) + r"_bert_seed\d+_el\d+_dim\d+_lr[^/]+$")
    for path in sorted(results_root.iterdir()):
        if path.is_dir() and pattern.match(path.name):
            yield path


def _load_all_arrays(result_dir: Path):
    legacy_true = result_dir / "true.npy"
    legacy_pred = result_dir / "pred.npy"
    legacy_prob = result_dir / "prob.npy"

    all_true = result_dir / "all_true.npy"
    all_pred = result_dir / "all_pred.npy"
    all_prob = result_dir / "all_prob.npy"

    true_path = all_true if all_true.exists() else legacy_true
    pred_path = all_pred if all_pred.exists() else legacy_pred
    prob_path = all_prob if all_prob.exists() else legacy_prob

    if not (true_path.exists() and pred_path.exists() and prob_path.exists()):
        raise FileNotFoundError(f"Missing prediction arrays in {result_dir}")

    return np.load(true_path), np.load(pred_path), np.load(prob_path)


def main():
    parser = argparse.ArgumentParser(description="Derive TEST-split encoder metrics from saved ALL predictions.")
    parser.add_argument(
        "--root",
        type=Path,
        default=repo_root(),
        help="Repository root directory.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    results_root = root / "encoder" / "results"

    print(f"{'dataset':<22}{'split':<8}{'n':>6}{'acc':>10}{'f1_micro':>12}{'f1_macro':>12}{'auroc':>10}")
    print("-" * 80)

    for dataset in EXPECTED_ENCODER_DATASETS:
        for result_dir in _result_dirs(results_root, dataset):
            y_true, y_pred, prob = _load_all_arrays(result_dir)
            all_metrics = save_result_bundle(result_dir, "all", y_true, y_pred, prob)
            test_true, test_pred, test_prob = derive_test_split_arrays(root, dataset, y_true, y_pred, prob)
            test_metrics = save_result_bundle(result_dir, "test", test_true, test_pred, test_prob)

            print(
                f"{dataset:<22}{'all':<8}{all_metrics['n']:>6}{all_metrics['accuracy']:>10.4f}"
                f"{all_metrics['f1_micro']:>12.4f}{all_metrics['f1_macro']:>12.4f}{all_metrics['auroc']:>10.4f}"
            )
            print(
                f"{dataset:<22}{'test':<8}{test_metrics['n']:>6}{test_metrics['accuracy']:>10.4f}"
                f"{test_metrics['f1_micro']:>12.4f}{test_metrics['f1_macro']:>12.4f}{test_metrics['auroc']:>10.4f}"
            )


if __name__ == "__main__":
    main()
