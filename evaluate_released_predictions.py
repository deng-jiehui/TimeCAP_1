import argparse
import pickle as pkl
import re
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score


METHOD_DIRS = {
    "time": "gpt_predict_time",
    "text": "gpt_predict_text",
    "in_context": "gpt_predict_in-context",
}

FINANCE_LABELS = {
    "decrease": 0,
    "neutral": 1,
    "increase": 2,
}

WEATHER_LABELS = {
    "not rain": 0,
    "rain": 1,
}

HEALTHCARE_LABELS = {
    "not exceed": 0,
    "exceed": 1,
}


def _read_first_line(path: Path) -> str:
    lines = path.read_text(errors="ignore").strip().splitlines()
    return lines[0].strip().lower() if lines else ""


def _normalize_prediction(first_line: str, label_map):
    for label in sorted(label_map, key=len, reverse=True):
        if first_line.startswith(label):
            return label_map[label]
    raise ValueError(f"Unrecognized prediction: {first_line!r}")


def _finance_entries(root: Path, method: str, indicator: str):
    pattern = {
        "time": re.compile(r"(\d+)_" + re.escape(indicator) + r"\.txt$"),
        "text": re.compile(r"(\d+)_" + re.escape(indicator) + r"\.txt$"),
        "in_context": re.compile(r"k\d+_(\d+)_" + re.escape(indicator) + r"_ref(?:_int)?\.txt$"),
    }[method]

    labels = pkl.load(open(root / "dataset" / "finance" / f"labels_{indicator}.pkl", "rb"))
    pred_dir = root / "dataset" / "finance" / METHOD_DIRS[method]

    for path in sorted(pred_dir.glob(f"*{indicator}*.txt")):
        match = pattern.match(path.name)
        if not match:
            continue
        idx = int(match.group(1))
        yield idx, int(labels[idx]), _normalize_prediction(_read_first_line(path), FINANCE_LABELS)


def _healthcare_entries(root: Path, method: str, indicator: str):
    pattern = {
        "time": re.compile(r"(\d+)_" + re.escape(indicator) + r"\.txt$"),
        "text": re.compile(r"(\d+)_" + re.escape(indicator) + r"\.txt$"),
        "in_context": re.compile(r"k\d+_(\d+)_" + re.escape(indicator) + r"_ref(?:_int)?\.txt$"),
    }[method]

    labels = pkl.load(open(root / "dataset" / "healthcare" / f"labels_{indicator}.pkl", "rb"))
    pred_dir = root / "dataset" / "healthcare" / METHOD_DIRS[method]

    for path in sorted(pred_dir.glob(f"*{indicator}*.txt")):
        match = pattern.match(path.name)
        if not match:
            continue
        idx = int(match.group(1))
        yield idx, int(labels[idx]), _normalize_prediction(_read_first_line(path), HEALTHCARE_LABELS)


def _weather_entries(root: Path, method: str, city: str):
    pattern = {
        "time": re.compile(re.escape(city) + r"_(\d+)\.txt$"),
        "text": re.compile(re.escape(city) + r"_(\d+)\.txt$"),
        "in_context": re.compile(re.escape(city) + r"_k\d+_(\d+)_ref\.txt$"),
    }[method]

    indices = pkl.load(open(root / "dataset" / "weather" / "indices.pkl", "rb"))
    rains = pkl.load(open(root / "dataset" / "weather" / f"rain_{city}.pkl", "rb"))
    position_by_index = {int(index): pos for pos, index in enumerate(indices)}
    pred_dir = root / "dataset" / "weather" / METHOD_DIRS[method]

    for path in sorted(pred_dir.glob(f"{city}*.txt")):
        match = pattern.match(path.name)
        if not match:
            continue
        event_index = int(match.group(1))
        pos = position_by_index[event_index]
        yield event_index, int(rains[pos + 1]), _normalize_prediction(_read_first_line(path), WEATHER_LABELS)


def _collect_dataset_metrics(entries):
    y_true, y_pred = [], []
    for _, truth, pred in entries:
        y_true.append(truth)
        y_pred.append(pred)

    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_micro": f1_score(y_true, y_pred, average="micro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }


def _format_row(dataset: str, method: str, metrics):
    return (
        f"{dataset:<22}"
        f"{method:<12}"
        f"{metrics['n']:>6}"
        f"{metrics['accuracy']:>10.4f}"
        f"{metrics['f1_micro']:>12.4f}"
        f"{metrics['f1_macro']:>12.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate the released TimeCAP prediction files.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Repository root directory.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    specs = [
        ("weather_hs", lambda method: _weather_entries(root, method, "hs")),
        ("weather_ny", lambda method: _weather_entries(root, method, "ny")),
        ("weather_sf", lambda method: _weather_entries(root, method, "sf")),
        ("finance_nikkei", lambda method: _finance_entries(root, method, "nikkei")),
        ("finance_sp500", lambda method: _finance_entries(root, method, "sp500")),
        ("healthcare_mortality", lambda method: _healthcare_entries(root, method, "mortality")),
        ("healthcare_positive", lambda method: _healthcare_entries(root, method, "positive")),
    ]

    print(f"{'dataset':<22}{'method':<12}{'n':>6}{'accuracy':>10}{'f1_micro':>12}{'f1_macro':>12}")
    print("-" * 74)

    aggregate = {method: {"y_true": [], "y_pred": []} for method in METHOD_DIRS}

    for dataset, loader in specs:
        for method in METHOD_DIRS:
            entries = list(loader(method))
            metrics = _collect_dataset_metrics(entries)
            print(_format_row(dataset, method, metrics))

            aggregate[method]["y_true"].extend(truth for _, truth, _ in entries)
            aggregate[method]["y_pred"].extend(pred for _, _, pred in entries)

    print("-" * 74)
    for method, bundle in aggregate.items():
        metrics = {
            "n": len(bundle["y_true"]),
            "accuracy": accuracy_score(bundle["y_true"], bundle["y_pred"]),
            "f1_micro": f1_score(bundle["y_true"], bundle["y_pred"], average="micro"),
            "f1_macro": f1_score(bundle["y_true"], bundle["y_pred"], average="macro"),
        }
        print(_format_row("all_datasets", method, metrics))


if __name__ == "__main__":
    main()
