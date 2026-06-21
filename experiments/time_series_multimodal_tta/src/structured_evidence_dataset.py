from __future__ import annotations

import json
import pickle as pkl
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from .evidence_schema import (
        ALLOWED_LEVELS,
        ALLOWED_STRENGTH,
        ALLOWED_TRENDS,
        ALLOWED_UNCERTAINTY,
        features_for_dataset,
        sample_id_for,
        supports_for_dataset,
        validate_state_payload,
    )
except ImportError:
    from evidence_schema import (
        ALLOWED_LEVELS,
        ALLOWED_STRENGTH,
        ALLOWED_TRENDS,
        ALLOWED_UNCERTAINTY,
        features_for_dataset,
        sample_id_for,
        supports_for_dataset,
        validate_state_payload,
    )


REPO_ROOT = Path(__file__).resolve().parents[3]
NUMERIC_FIELDS = ("start", "end", "mean", "delta", "score")
LEVELS = ("low", "mid", "high")
TRENDS = ("falling", "stable", "rising")
STRENGTHS = ("low", "medium", "high")
UNCERTAINTIES = ("low", "medium", "high")


def split_dataset_name(dataset: str) -> tuple[str, str]:
    if "_" not in dataset:
        raise ValueError(f"Expected dataset name like weather_ny, got {dataset!r}")
    return dataset.split("_", 1)


def evidence_vocab(dataset: str) -> dict[str, dict[str, int]]:
    return {
        "feature": {name: idx for idx, name in enumerate(features_for_dataset(dataset))},
        "level": {name: idx for idx, name in enumerate(LEVELS)},
        "trend": {name: idx for idx, name in enumerate(TRENDS)},
        "support": {name: idx for idx, name in enumerate(sorted(supports_for_dataset(dataset)))},
        "strength": {name: idx for idx, name in enumerate(STRENGTHS)},
        "uncertainty": {name: idx for idx, name in enumerate(UNCERTAINTIES)},
    }


def evidence_config_kwargs(dataset: str, top_k: int) -> dict[str, int]:
    vocab = evidence_vocab(dataset)
    return {
        "evidence_top_k": top_k,
        "evidence_num_features": len(vocab["feature"]),
        "evidence_num_levels": len(vocab["level"]),
        "evidence_num_trends": len(vocab["trend"]),
        "evidence_num_supports": len(vocab["support"]),
        "evidence_num_strengths": len(vocab["strength"]),
        "evidence_num_uncertainty": len(vocab["uncertainty"]),
        "evidence_num_numeric": len(NUMERIC_FIELDS),
    }


def _weather_split_indices(data_size: int, seq_len: int, flag: str) -> np.ndarray:
    num_train = int(data_size * 0.6)
    num_test = int(data_size * 0.2)
    num_vali = data_size - num_train - num_test
    seq_len_day = seq_len // 24

    if flag == "TRAIN":
        return np.arange(num_train - seq_len_day)
    if flag == "VAL":
        return np.arange(num_train - seq_len_day, num_train + num_vali - seq_len_day)
    if flag == "TEST":
        return np.arange(num_train + num_vali - seq_len_day, num_train + num_vali + num_test - seq_len_day)
    if flag == "ALL":
        return np.arange(num_train + num_vali + num_test - seq_len_day)
    raise ValueError(f"Unsupported split flag: {flag}")


def _standard_split_indices(data_size: int, flag: str) -> np.ndarray:
    num_train = int(data_size * 0.6)
    num_test = int(data_size * 0.2)
    num_vali = data_size - num_train - num_test

    if flag == "TRAIN":
        return np.arange(num_train)
    if flag == "VAL":
        return np.arange(num_train, num_train + num_vali)
    if flag == "TEST":
        return np.arange(num_train + num_vali, num_train + num_vali + num_test)
    if flag == "ALL":
        return np.arange(num_train + num_vali + num_test)
    raise ValueError(f"Unsupported split flag: {flag}")


class StructuredEvidenceTimeCAPDataset(Dataset):
    """
    Experiment-local TimeCAP dataset that pairs time-series windows with
    structured evidence states.

    The original project files are only read. All new behavior for the
    structured-evidence experiment stays inside experiments/time_series_multimodal_tta.
    """

    def __init__(
        self,
        dataset: str = "weather_ny",
        flag: str = "TRAIN",
        data_root: str | Path | None = None,
        evidence_root: str | Path | None = None,
        evidence_variant: str = "heuristic_v1",
        top_k: int = 4,
        validate_schema: bool = True,
    ):
        self.dataset = dataset
        self.domain, self.subset = split_dataset_name(dataset)
        self.flag = flag.upper()
        self.data_root = Path(data_root) if data_root is not None else REPO_ROOT / "dataset"
        self.evidence_root = Path(evidence_root) if evidence_root is not None else REPO_ROOT / "artifacts" / "evidence_states"
        self.evidence_variant = evidence_variant
        self.top_k = top_k
        self.validate_schema = validate_schema
        self.vocab = evidence_vocab(dataset)

        self._load_arrays()
        self.idx = self._split_indices(self.flag)
        self.numeric_mean, self.numeric_std = self._fit_numeric_stats_on_train()
        self.class_freq = self._class_freq_on_train()

    def _load_arrays(self) -> None:
        if self.domain == "weather":
            root = self.data_root / "weather"
            self.seq_len = 24
            self.pred_len = 1
            self.num_feature = 5
            self.class_names = ["not rain", "rain"]
            self.indices = np.asarray(pkl.load((root / "indices.pkl").open("rb")), dtype=np.int64)
            self.time_series = torch.from_numpy(
                np.asarray(pkl.load((root / f"time_series_{self.subset}.pkl").open("rb")), dtype=np.float32)
            )
            self.labels = torch.tensor(pkl.load((root / f"rain_{self.subset}.pkl").open("rb")), dtype=torch.long)
            return

        if self.domain == "finance":
            root = self.data_root / "finance"
            self.seq_len = 20
            self.pred_len = 1
            self.num_feature = 9
            self.class_names = ["decrease", "neutral", "increase"]
            self.indices = np.asarray(pkl.load((root / "indices.pkl").open("rb")), dtype=np.int64)
            raw_ts = np.asarray(pkl.load((root / "time_series.pkl").open("rb"))[:, 1:], dtype=np.float32)
            self.time_series = torch.from_numpy(raw_ts)
            self.labels = torch.tensor(pkl.load((root / f"labels_{self.subset}.pkl").open("rb")), dtype=torch.long)
            return

        if self.domain == "healthcare":
            root = self.data_root / "healthcare"
            self.seq_len = 20
            self.pred_len = 1
            self.class_names = ["exceed", "not exceed"]
            self.indices = np.asarray(pkl.load((root / f"indices_{self.subset}.pkl").open("rb")), dtype=np.int64)
            raw_ts = np.asarray(pkl.load((root / f"time_series_{self.subset}.pkl").open("rb"))[:, 1:], dtype=np.float32)
            self.time_series = torch.from_numpy(raw_ts)
            self.labels = torch.tensor(pkl.load((root / f"labels_{self.subset}.pkl").open("rb")), dtype=torch.long)
            self.num_feature = raw_ts.shape[1]
            return

        raise ValueError(f"Unsupported dataset domain: {self.domain}")

    def _split_indices(self, flag: str) -> np.ndarray:
        data_size = len(self.indices)
        if self.domain == "weather":
            return _weather_split_indices(data_size, self.seq_len, flag)
        return _standard_split_indices(data_size, flag)

    def _train_positions(self) -> np.ndarray:
        if self.domain == "weather":
            return _weather_split_indices(len(self.indices), self.seq_len, "TRAIN")
        return _standard_split_indices(len(self.indices), "TRAIN")

    def _sample_key_at_position(self, position: int) -> int:
        return int(self.indices[position])

    def _time_start_at_position(self, position: int) -> int:
        if self.domain == "weather":
            return int(self.indices[position])
        return int(position)

    def _label_at_position(self, position: int) -> torch.Tensor:
        if self.domain == "weather":
            return self.labels[position + self.pred_len]
        return self.labels[position]

    def _class_freq_on_train(self) -> np.ndarray:
        counts = Counter()
        for position in self._train_positions():
            label = int(self._label_at_position(int(position)))
            counts[label] += 1
        return np.asarray([counts.get(idx, 0) for idx in range(len(self.class_names))], dtype=np.int64)

    def _state_path(self, sample_key: int) -> Path:
        sample_id = sample_id_for(self.dataset, sample_key)
        return self.evidence_root / self.dataset / self.evidence_variant / f"{sample_id}.json"

    def _load_state(self, sample_key: int) -> dict:
        path = self._state_path(sample_key)
        if not path.exists():
            raise FileNotFoundError(f"Missing evidence state: {path}")
        state = json.loads(path.read_text(encoding="utf-8"))
        if self.validate_schema:
            errors = validate_state_payload(self.dataset, state, expected_top_k=self.top_k)
            if errors:
                raise ValueError(f"Invalid evidence state {path}: {errors}")
        return state

    def _raw_numeric_matrix(self, state: dict) -> np.ndarray:
        rows = state.get("evidence", [])[: self.top_k]
        values = np.zeros((self.top_k, len(NUMERIC_FIELDS)), dtype=np.float32)
        for row_idx, row in enumerate(rows):
            values[row_idx] = np.asarray([row[field] for field in NUMERIC_FIELDS], dtype=np.float32)
        return values

    def _fit_numeric_stats_on_train(self) -> tuple[torch.Tensor, torch.Tensor]:
        matrices = []
        for position in self._train_positions():
            sample_key = self._sample_key_at_position(int(position))
            state = self._load_state(sample_key)
            rows = state.get("evidence", [])[: self.top_k]
            for row in rows:
                matrices.append([row[field] for field in NUMERIC_FIELDS])

        if not matrices:
            mean = np.zeros(len(NUMERIC_FIELDS), dtype=np.float32)
            std = np.ones(len(NUMERIC_FIELDS), dtype=np.float32)
        else:
            values = np.asarray(matrices, dtype=np.float32)
            mean = np.nanmean(values, axis=0).astype(np.float32)
            std = np.nanstd(values, axis=0).astype(np.float32)
            std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return torch.from_numpy(mean), torch.from_numpy(std)

    def encode_state(self, state: dict) -> dict[str, torch.Tensor]:
        rows = state.get("evidence", [])[: self.top_k]
        feature = torch.zeros(self.top_k, dtype=torch.long)
        level = torch.zeros(self.top_k, dtype=torch.long)
        trend = torch.zeros(self.top_k, dtype=torch.long)
        support = torch.zeros(self.top_k, dtype=torch.long)
        strength = torch.zeros(self.top_k, dtype=torch.long)
        rank = torch.arange(self.top_k, dtype=torch.long)
        mask = torch.zeros(self.top_k, dtype=torch.bool)

        for row_idx, row in enumerate(rows):
            feature[row_idx] = self.vocab["feature"][row["feature"]]
            level[row_idx] = self.vocab["level"][row["level"]]
            trend[row_idx] = self.vocab["trend"][row["trend"]]
            support[row_idx] = self.vocab["support"][row["support"]]
            strength[row_idx] = self.vocab["strength"][row["strength"]]
            mask[row_idx] = True

        numeric = torch.from_numpy(self._raw_numeric_matrix(state))
        numeric = (numeric - self.numeric_mean) / self.numeric_std
        uncertainty = torch.tensor(self.vocab["uncertainty"][state["uncertainty"]], dtype=torch.long)

        return {
            "feature": feature,
            "level": level,
            "trend": trend,
            "support": support,
            "strength": strength,
            "rank": rank,
            "numeric": numeric.float(),
            "mask": mask,
            "uncertainty": uncertainty,
        }

    def __getitem__(self, index: int):
        position = int(self.idx[index])
        sample_key = self._sample_key_at_position(position)
        start = self._time_start_at_position(position)
        seq_x_time = self.time_series[start : start + self.seq_len]
        if seq_x_time.shape[0] != self.seq_len:
            raise IndexError(f"Short time window for {self.dataset} position {position}")

        state = self._load_state(sample_key)
        evidence = self.encode_state(state)
        label = self._label_at_position(position)
        return seq_x_time.float(), evidence, label.long()

    def __len__(self) -> int:
        return len(self.idx)
