from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pickle as pkl
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


REPO_ROOT = Path(__file__).resolve().parents[1]

CITY_NAME = {
    "hs": "Houston",
    "ny": "New York",
    "sf": "San Francisco",
}

FINANCE_NAME = {
    "sp500": "S&P 500",
    "nikkei": "Nikkei 225",
}

DATASET_CHOICES = (
    "weather_hs",
    "weather_ny",
    "weather_sf",
    "finance_sp500",
    "finance_nikkei",
    "healthcare_positive",
    "healthcare_mortality",
)


@dataclass(frozen=True)
class TaskSpec:
    dataset: str
    domain: str
    subset: str
    seq_len: int
    class_names: Tuple[str, ...]
    feature_names: Tuple[str, ...]
    system_prompt: str
    task_summary: str
    label_aliases: Dict[int, Tuple[str, ...]]

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


@dataclass
class SplitData:
    spec: TaskSpec
    split: str
    sample_ids: List[str]
    sample_keys: np.ndarray
    x_time: np.ndarray
    y: np.ndarray


def repo_root() -> Path:
    return REPO_ROOT


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def parse_dataset_name(dataset: str) -> Tuple[str, str]:
    if dataset not in DATASET_CHOICES:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return dataset.split("_", 1)


def get_task_spec(dataset: str) -> TaskSpec:
    domain, subset = parse_dataset_name(dataset)

    if domain == "weather":
        city_name = CITY_NAME[subset]
        return TaskSpec(
            dataset=dataset,
            domain=domain,
            subset=subset,
            seq_len=24,
            class_names=("not rain", "rain"),
            feature_names=(
                "Temperature (Kelvin)",
                "Humidity (%)",
                "Air Pressure (hPa)",
                "Wind Speed (m/s)",
                "Wind Direction (degrees)",
            ),
            system_prompt=(
                "Your job is to act as a professional weather forecaster. "
                "You will be given a time-series data of the weather from the "
                "past 24 hours. Based on this information, your task is to "
                "predict whether it will rain in the next 24 hours."
            ),
            task_summary=(
                f"Weather event classification for {city_name}. Input is the "
                "last 24 hours of multivariate weather observations and the "
                "label is whether it will rain in the next 24 hours."
            ),
            label_aliases={
                0: ("not rain", "did not rain", "no rain"),
                1: ("rain", "rained"),
            },
        )

    if domain == "finance":
        indicator_name = FINANCE_NAME[subset]
        return TaskSpec(
            dataset=dataset,
            domain=domain,
            subset=subset,
            seq_len=20,
            class_names=("decrease", "neutral", "increase"),
            feature_names=(
                "S&P 500",
                "VIX (Volatility Index)",
                "Nikkei 225",
                "FTSE 100",
                "Gold Futures",
                "Crude Oil Futures",
                "Exchange rate for EUR/USD",
                "Exchange rate for USD/JPY",
                "Exchange rate for USD/CNY",
            ),
            system_prompt=(
                "Your job is to act as a professional financial forecaster. "
                "You will be given a time-series data from the past 20 market "
                "days. Based on this information, your task is to predict "
                f"whether the {indicator_name} price will decrease by more than "
                "1%, increase by more than 1%, or change minimally in the next "
                "market day."
            ),
            task_summary=(
                f"Financial event classification for {indicator_name}. Input is "
                "the last 20 market days of multivariate market indicators and "
                "the label is decrease / neutral / increase on the next market "
                "day."
            ),
            label_aliases={
                0: ("decrease", "decreased", "down"),
                1: ("neutral", "unchanged", "flat"),
                2: ("increase", "increased", "up"),
            },
        )

    if subset == "positive":
        return TaskSpec(
            dataset=dataset,
            domain=domain,
            subset=subset,
            seq_len=20,
            class_names=("not exceed", "exceed"),
            feature_names=(
                "Number of specimens tested",
                "Number of positive specimens for Influenza A",
                "Number of positive specimens for Influenza B",
                "Ratio of positive specimens (%)",
                "Ratio of positive specimens for Influenza A (%)",
                "Ratio of positive specimens for Influenza B (%)",
            ),
            system_prompt=(
                "Your job is to act as a professional healthcare forecaster. "
                "You will be given a time-series data from the past 20 weeks. "
                "Based on this information, your task is to predict whether the "
                "percentage of respiratory specimens testing positive for "
                "influenza will exceed its average in the comming week."
            ),
            task_summary=(
                "Healthcare event classification for influenza positivity. "
                "Input is the last 20 weeks of surveillance statistics and the "
                "label is whether the positivity ratio exceeds 6.26% next week."
            ),
            label_aliases={
                0: ("not exceed", "did not exceed", "below threshold"),
                1: ("exceed", "exceeded", "above threshold"),
            },
        )

    return TaskSpec(
        dataset=dataset,
        domain=domain,
        subset=subset,
        seq_len=20,
        class_names=("not exceed", "exceed"),
        feature_names=(
            "Total number of death",
            "Number of death from influenza",
            "Number of death from pneumonia",
            "Ratio of mortality from Influenza or Pneumonia (%)",
        ),
        system_prompt=(
            "Your job is to act as a professional healthcare forecaster. "
            "You will be given a time-series data from the past 20 weeks. "
            "Based on this information, your task is to predict whether the "
            "ratio of mortality from Influenza or Pneumonia to the total "
            "number of death will exceed its average in the comming week."
        ),
        task_summary=(
            "Healthcare event classification for influenza/pneumonia mortality. "
            "Input is the last 20 weeks of mortality statistics and the label "
            "is whether the ratio exceeds 7.84% next week."
        ),
        label_aliases={
            0: ("not exceed", "did not exceed", "below threshold"),
            1: ("exceed", "exceeded", "above threshold"),
        },
    )


def _split_bounds(length: int) -> Tuple[int, int, int]:
    num_train = int(length * 0.6)
    num_test = int(length * 0.2)
    num_val = length - num_train - num_test
    return num_train, num_val, num_test


def load_timecap_split(dataset: str, split: str) -> SplitData:
    split = split.lower()
    spec = get_task_spec(dataset)
    domain, subset = spec.domain, spec.subset

    if domain == "weather":
        root = repo_root() / "dataset" / "weather"
        indices = np.asarray(pkl.load((root / "indices.pkl").open("rb")), dtype=np.int64)
        time_series = pkl.load((root / f"time_series_{subset}.pkl").open("rb"))
        labels = np.asarray(pkl.load((root / f"rain_{subset}.pkl").open("rb")), dtype=np.int64)

        num_train, num_val, num_test = _split_bounds(len(indices))
        if split == "train":
            pos = np.arange(num_train - 1)
        elif split == "val":
            pos = np.arange(num_train - 1, num_train + num_val - 1)
        elif split == "test":
            pos = np.arange(num_train + num_val - 1, num_train + num_val + num_test - 1)
        elif split == "all":
            pos = np.arange(len(indices) - 1)
        else:
            raise ValueError(f"Unsupported split: {split}")

        x_time = np.stack(
            [np.asarray(time_series[indices[i] : indices[i] + spec.seq_len], dtype=np.float32) for i in pos]
        )
        y = labels[pos + 1].astype(np.int64)
        sample_keys = np.asarray(indices[pos], dtype=np.int64)
        sample_ids = [f"{subset}_{int(i)}" for i in sample_keys]
        return SplitData(spec=spec, split=split, sample_ids=sample_ids, sample_keys=sample_keys, x_time=x_time, y=y)

    if domain == "finance":
        root = repo_root() / "dataset" / "finance"
        indices = np.asarray(pkl.load((root / "indices.pkl").open("rb")), dtype=np.int64)
        raw = pkl.load((root / "time_series.pkl").open("rb"))
        time_series = np.asarray(raw[:, 1:], dtype=np.float32)
        labels = np.asarray(pkl.load((root / f"labels_{subset}.pkl").open("rb")), dtype=np.int64)

        num_train, num_val, num_test = _split_bounds(len(indices))
        if split == "train":
            pos = np.arange(num_train)
        elif split == "val":
            pos = np.arange(num_train, num_train + num_val)
        elif split == "test":
            pos = np.arange(num_train + num_val, num_train + num_val + num_test)
        elif split == "all":
            pos = np.arange(len(indices))
        else:
            raise ValueError(f"Unsupported split: {split}")

        x_time = np.stack([time_series[i : i + spec.seq_len] for i in pos]).astype(np.float32)
        y = labels[pos].astype(np.int64)
        sample_keys = indices[pos]
        sample_ids = [f"{int(i)}_{subset}" for i in sample_keys]
        return SplitData(spec=spec, split=split, sample_ids=sample_ids, sample_keys=sample_keys, x_time=x_time, y=y)

    root = repo_root() / "dataset" / "healthcare"
    indices = np.asarray(pkl.load((root / f"indices_{subset}.pkl").open("rb")), dtype=np.int64)
    raw = pkl.load((root / f"time_series_{subset}.pkl").open("rb"))
    time_series = np.asarray(raw[:, 1:], dtype=np.float32)
    labels = np.asarray(pkl.load((root / f"labels_{subset}.pkl").open("rb")), dtype=np.int64)

    num_train, num_val, num_test = _split_bounds(len(indices))
    if split == "train":
        pos = np.arange(num_train)
    elif split == "val":
        pos = np.arange(num_train, num_train + num_val)
    elif split == "test":
        pos = np.arange(num_train + num_val, num_train + num_val + num_test)
    elif split == "all":
        pos = np.arange(len(indices))
    else:
        raise ValueError(f"Unsupported split: {split}")

    x_time = np.stack([time_series[i : i + spec.seq_len] for i in pos]).astype(np.float32)
    y = labels[pos].astype(np.int64)
    sample_keys = indices[pos]
    sample_ids = [f"{int(i)}_{subset}" for i in sample_keys]
    return SplitData(spec=spec, split=split, sample_ids=sample_ids, sample_keys=sample_keys, x_time=x_time, y=y)


def maybe_slice_split(split_data: SplitData, limit: int | None) -> SplitData:
    if limit is None or limit >= len(split_data.sample_ids):
        return split_data
    return SplitData(
        spec=split_data.spec,
        split=split_data.split,
        sample_ids=split_data.sample_ids[:limit],
        sample_keys=split_data.sample_keys[:limit],
        x_time=split_data.x_time[:limit],
        y=split_data.y[:limit],
    )


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int], prob: np.ndarray | None = None) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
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


def _format_values(values: np.ndarray, digits: int = 2) -> str:
    return "|".join(f"{float(v):.{digits}f}" for v in values)


def build_promptcast_prompt(spec: TaskSpec, sample: np.ndarray) -> Tuple[str, str]:
    if spec.domain == "weather":
        city_name = CITY_NAME[spec.subset]
        temperature = _format_values(sample[:, 2])
        humidity = _format_values(sample[:, 0])
        pressure = _format_values(sample[:, 1])
        wind_speed = _format_values(sample[:, 3])
        wind_direction = _format_values(sample[:, 4])
        user_prompt = (
            f"Your task is to predict whether it will rain or not in {city_name} in the next {spec.seq_len} hours. "
            f"Review the time-series data provided for the last {spec.seq_len} hours. "
            "Each time-series consists of hourly values separated by a '|' token for the following indicators:\n\n"
            f"- Temperature (Kelvin): {temperature}\n"
            f"- Humidity (%): {humidity}\n"
            f"- Air Pressure (hPa): {pressure}\n"
            f"- Wind Speed (m/s): {wind_speed}\n"
            f"- Wind Direction (degrees): {wind_direction}\n\n"
            "Based on this information, respond with either 'rain' or 'not rain'. "
            "Do not provide any other details."
        )
        return spec.system_prompt, user_prompt

    if spec.domain == "finance":
        indicator_name = FINANCE_NAME[spec.subset]
        fields = [_format_values(sample[:, i]) for i in range(sample.shape[1])]
        user_prompt = (
            f"Your task is to predict whether the {indicator_name} price will:\n"
            "(1) Decrease: decrease by more than 1%\n"
            "(2) Increase: increase by more than 1%\n"
            "(3) Neutral: change minimally, between -1% to 1%\n"
            "in the next market day. "
            f"Review the time-series data provided for the last {spec.seq_len} market days. "
            "Each time-series consists of daily values separated by a '|' token for the following indicators:\n\n"
            f"- S&P 500: {fields[0]}\n"
            f"- VIX (Volatility Index): {fields[1]}\n"
            f"- Nikkei 225: {fields[2]}\n"
            f"- FTSE 100: {fields[3]}\n"
            f"- Gold Futures: {fields[4]}\n"
            f"- Crude Oil Futures: {fields[5]}\n"
            f"- Exchange rate for EUR/USD: {fields[6]}\n"
            f"- Exchange rate for USD/JPY: {fields[7]}\n"
            f"- Exchange rate for USD/CNY: {fields[8]}\n\n"
            f"Based on this information, predict whether the {indicator_name} price will decrease by more than 1%, "
            "increase by more than 1%, or otherwise, in the next market day. "
            "Respond with either 'decrease', 'increase', or 'neutral'. Do not provide any other details."
        )
        return spec.system_prompt, user_prompt

    if spec.subset == "positive":
        fields = [
            _format_values(sample[:, 0], digits=0),
            _format_values(sample[:, 1], digits=0),
            _format_values(sample[:, 2], digits=0),
            _format_values(sample[:, 3]),
            _format_values(sample[:, 4]),
            _format_values(sample[:, 5]),
        ]
        user_prompt = (
            "Your task is to predict whether the percentage of respiratory specimens testing positive for influenza will:\n"
            "(1) Exceed its average of 6.26%\n"
            "(2) Not exceed its average of 6.26%\n"
            "in the coming week. "
            f"Review the time-series data provided for the last {spec.seq_len} weeks. "
            "Each time-series consists of weekly values separated by a '|' token for the following indicators:\n"
            f"- Number of specimens tested: {fields[0]}\n"
            f"- Number of positive specimens for Influenza A: {fields[1]}\n"
            f"- Number of positive specimens for Influenza B: {fields[2]}\n"
            f"- Ratio of positive specimens (%): {fields[3]}\n"
            f"- Ratio of positive specimens for Influenza A (%): {fields[4]}\n"
            f"- Ratio of positive specimens for Influenza B (%): {fields[5]}\n\n"
            "Based on this time-series data, predict whether the percentage of respiratory specimens testing positive "
            "for influenza will exceed its average of 6.26% or not in the comming week. "
            "Respond with either 'exceed' or 'not exceed'. Do not provide any other details."
        )
        return spec.system_prompt, user_prompt

    fields = [
        _format_values(sample[:, 2], digits=0),
        _format_values(sample[:, 0], digits=0),
        _format_values(sample[:, 1], digits=0),
        _format_values(sample[:, 3]),
    ]
    user_prompt = (
        "Your task is to predict whether the ratio of mortality from Influenza or Pneumonia to the total number of death will:\n"
        "(1) Exceed its average of 7.84%\n"
        "(2) Does not exceed its average of 7.84%\n"
        "in the coming week. "
        f"Review the time-series data provided for the last {spec.seq_len} weeks. "
        "Each time-series consists of weekly values separated by a '|' token for the following indicators:\n"
        f"- Total number of death: {fields[0]}\n"
        f"- Number of death from influenza: {fields[1]}\n"
        f"- Number of death from pneumonia: {fields[2]}\n"
        f"- Ratio of mortality from Influenza or Pneumonia (%): {fields[3]}\n\n"
        "Based on this time-series data, predict whether the ratio of mortality from Influenza or Pneumonia to the "
        "total number of death will exceed 7.84% or not. "
        "Respond with either 'exceed' or 'not exceed'. Do not provide any other details."
    )
    return spec.system_prompt, user_prompt


def build_llmtime_prompt(spec: TaskSpec, sample: np.ndarray) -> Tuple[str, str]:
    lines = []
    for feature_name, values in zip(spec.feature_names, sample.T):
        digits = 0 if np.allclose(values, np.round(values)) else 2
        lines.append(f"{feature_name}: {_format_values(values, digits=digits)}")

    label_space = ", ".join(spec.class_names)
    system_prompt = (
        "You are an expert time-series forecaster working on an event classification task. "
        "Read the multivariate sequence carefully and answer with one label only."
    )
    user_prompt = (
        f"Dataset task: {spec.task_summary}\n"
        f"Observed sequence length: {spec.seq_len}\n"
        f"Candidate labels: {label_space}\n\n"
        "Past observations:\n"
        + "\n".join(lines)
        + "\n\n"
        "Predict the event label for the next horizon. "
        f"Respond with exactly one label from: {label_space}."
    )
    return system_prompt, user_prompt


def build_prompt(method: str, spec: TaskSpec, sample: np.ndarray) -> Tuple[str, str]:
    if method == "promptcast":
        return build_promptcast_prompt(spec, sample)
    if method == "llmtime":
        return build_llmtime_prompt(spec, sample)
    raise ValueError(f"Unsupported prompt baseline method: {method}")


def parse_label_text(text: str, spec: TaskSpec) -> int | None:
    normalized = " ".join(text.lower().strip().split())
    candidates: List[Tuple[str, int]] = []
    for label_id, phrases in spec.label_aliases.items():
        for phrase in phrases:
            candidates.append((phrase.lower(), label_id))
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    for phrase, label_id in candidates:
        if phrase in normalized:
            return label_id
    return None
