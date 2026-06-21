from pathlib import Path

import numpy as np
import pickle as pkl
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def dataset_split_bounds(root: Path, dataset: str):
    if dataset.startswith("weather_"):
        indices = pkl.load(open(root / "dataset" / "weather" / "indices.pkl", "rb"))
        data_size = len(indices)
        num_train = int(data_size * 0.6)
        num_test = int(data_size * 0.2)
        num_vali = data_size - num_train - num_test
        seq_len_day = 1
        start = num_train + num_vali - seq_len_day
        end = num_train + num_vali + num_test - seq_len_day
        return start, end

    if dataset.startswith("finance_"):
        indicator = dataset.split("_", 1)[1]
        labels = pkl.load(open(root / "dataset" / "finance" / f"labels_{indicator}.pkl", "rb"))
        data_size = len(labels)
    elif dataset.startswith("healthcare_"):
        indicator = dataset.split("_", 1)[1]
        labels = pkl.load(open(root / "dataset" / "healthcare" / f"labels_{indicator}.pkl", "rb"))
        data_size = len(labels)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    num_train = int(data_size * 0.6)
    num_test = int(data_size * 0.2)
    num_vali = data_size - num_train - num_test
    start = num_train + num_vali
    end = num_train + num_vali + num_test
    return start, end


def classification_metrics(y_true, y_pred, prob=None):
    metrics = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro")),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "auroc": float("nan"),
    }

    if prob is None:
        return metrics

    try:
        if prob.ndim == 2 and prob.shape[1] == 2:
            metrics["auroc"] = float(roc_auc_score(y_true, prob[:, 1]))
        elif prob.ndim == 2 and prob.shape[1] > 2:
            metrics["auroc"] = float(roc_auc_score(y_true, prob, multi_class="ovr", average="macro"))
    except ValueError:
        metrics["auroc"] = float("nan")

    return metrics


def metrics_vector(metrics):
    return np.array(
        [
            metrics["accuracy"],
            metrics["f1_micro"],
            metrics["f1_macro"],
            metrics["auroc"],
        ],
        dtype=np.float64,
    )


def derive_test_split_arrays(root: Path, dataset: str, y_true, y_pred, prob):
    start, end = dataset_split_bounds(root, dataset)
    return y_true[start:end], y_pred[start:end], prob[start:end]


def save_result_bundle(result_dir: Path, split: str, y_true, y_pred, prob):
    metrics = classification_metrics(y_true, y_pred, prob)
    np.save(result_dir / f"{split}_metrics.npy", metrics_vector(metrics))
    np.save(result_dir / f"{split}_true.npy", y_true)
    np.save(result_dir / f"{split}_pred.npy", y_pred)
    np.save(result_dir / f"{split}_prob.npy", prob)
    return metrics
