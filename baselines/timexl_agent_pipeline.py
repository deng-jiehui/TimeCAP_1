from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from baselines.common import (
    DATASET_CHOICES,
    classification_metrics,
    ensure_dir,
    get_task_spec,
    load_timecap_split,
    maybe_slice_split,
    parse_label_text,
    repo_root,
    save_json,
)


DEFAULT_DOTENV_PATH = repo_root() / ".env"
WEATHER_CITY_NAME = {
    "hs": "Houston",
    "ny": "New York",
    "sf": "San Francisco",
}


@dataclass(frozen=True)
class APISettings:
    api_url: str
    api_key: str
    model: str
    timeout_sec: float = 180.0
    max_retries: int = 20
    retry_base_delay_sec: float = 5.0
    retry_max_delay_sec: float = 300.0
    rate_limit_cooldown_sec: float = 60.0
    max_concurrent_requests: int = 1


def utc_now_text() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())


def empty_usage_stats() -> dict[str, int]:
    return {
        "requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


class UsageTracker:
    def __init__(self, path: Path, *, reset: bool = False):
        self.path = path
        self._lock = threading.Lock()
        self._payload = self._load_payload(reset=reset)
        self._save_unlocked()

    def _load_payload(self, *, reset: bool) -> dict[str, Any]:
        if reset or not self.path.exists():
            return {
                "totals": empty_usage_stats(),
                "stages": {},
                "updated_at_utc": utc_now_text(),
            }
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
        totals = self._normalize_stats(payload.get("totals"))
        stages = {}
        raw_stages = payload.get("stages", {})
        if isinstance(raw_stages, dict):
            for stage_name, stats in raw_stages.items():
                if isinstance(stage_name, str):
                    stages[stage_name] = self._normalize_stats(stats)
        return {
            "totals": totals,
            "stages": stages,
            "updated_at_utc": str(payload.get("updated_at_utc") or utc_now_text()),
        }

    def _normalize_stats(self, value: Any) -> dict[str, int]:
        if not isinstance(value, dict):
            return empty_usage_stats()
        prompt_tokens = int(value.get("prompt_tokens") or 0)
        completion_tokens = int(value.get("completion_tokens") or 0)
        total_tokens = int(value.get("total_tokens") or (prompt_tokens + completion_tokens))
        return {
            "requests": int(value.get("requests") or 0),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

    def _save_unlocked(self) -> None:
        ensure_dir(self.path.parent)
        with self.path.open("w", encoding="utf-8") as handle:
            json.dump(self._payload, handle, ensure_ascii=True, indent=2)

    def record(self, stage_name: str, usage: dict[str, Any] | None) -> None:
        usage = usage if isinstance(usage, dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        with self._lock:
            totals = self._payload["totals"]
            totals["requests"] += 1
            totals["prompt_tokens"] += prompt_tokens
            totals["completion_tokens"] += completion_tokens
            totals["total_tokens"] += total_tokens

            stage_stats = self._payload["stages"].setdefault(stage_name, empty_usage_stats())
            stage_stats["requests"] += 1
            stage_stats["prompt_tokens"] += prompt_tokens
            stage_stats["completion_tokens"] += completion_tokens
            stage_stats["total_tokens"] += total_tokens

            self._payload["updated_at_utc"] = utc_now_text()
            self._payload["last_stage"] = stage_name
            self._save_unlocked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._payload))


@dataclass(frozen=True)
class DomainPromptSpec:
    role_name: str
    summary_name: str
    summary_name_plural: str
    horizon_name: str
    current_summary_intro: str


def domain_prompt_spec(dataset: str) -> DomainPromptSpec:
    spec = get_task_spec(dataset)
    if spec.domain == "weather":
        return DomainPromptSpec(
            role_name="professional weather forecaster",
            summary_name="weather summary",
            summary_name_plural="weather summaries",
            horizon_name="the next 24 hours",
            current_summary_intro="the weather situation of the last 24 hours",
        )
    if spec.domain == "finance":
        return DomainPromptSpec(
            role_name="professional financial forecaster",
            summary_name="financial summary",
            summary_name_plural="financial summaries",
            horizon_name="the next market day",
            current_summary_intro="the financial situation of the last 20 market days",
        )
    return DomainPromptSpec(
        role_name="professional healthcare forecaster",
        summary_name="healthcare summary",
        summary_name_plural="healthcare summaries",
        horizon_name="the coming week",
        current_summary_intro="the healthcare situation of the last 20 weeks",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full TimeXL agent pipeline from the command line.")
    parser.add_argument("--dataset", choices=DATASET_CHOICES, required=True)
    parser.add_argument("--expl-dir", type=str, required=True, help="Directory containing train/val/test_expl.json.")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--dotenv-path", type=str, default=str(DEFAULT_DOTENV_PATH))
    parser.add_argument("--api-url", type=str, default="")
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--temperature-predict", type=float, default=0.3)
    parser.add_argument("--temperature-reflect", type=float, default=0.7)
    parser.add_argument("--temperature-refine", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=20)
    parser.add_argument("--retry-base-delay-sec", type=float, default=5.0)
    parser.add_argument("--retry-max-delay-sec", type=float, default=300.0)
    parser.add_argument("--rate-limit-cooldown-sec", type=float, default=60.0)
    parser.add_argument("--max-concurrent-requests", type=int, default=1)
    parser.add_argument("--reflection-batch-size", type=int, default=20)
    parser.add_argument("--prototype-top-k", type=int, default=5)
    parser.add_argument("--prompt-style", choices=("generic", "weather_original"), default="generic")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_dotenv_values(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def resolve_api_settings(args: argparse.Namespace) -> APISettings:
    env_values = {}
    dotenv_path = Path(args.dotenv_path)
    if dotenv_path.exists():
        env_values = load_dotenv_values(dotenv_path)

    api_url = (
        args.api_url
        or os.environ.get("TIMEXL_API_URL", "")
        or os.environ.get("OPENAI_API_URL", "")
        or os.environ.get("OPENAI_BASE_URL", "")
        or env_values.get("url", "")
        or env_values.get("OPENAI_API_URL", "")
        or env_values.get("OPENAI_BASE_URL", "")
    )
    api_key = (
        args.api_key
        or os.environ.get("TIMEXL_API_KEY", "")
        or os.environ.get("OPENAI_API_KEY", "")
        or env_values.get("apikey", "")
        or env_values.get("OPENAI_API_KEY", "")
    )
    model = (
        args.model
        or os.environ.get("TIMEXL_MODEL", "")
        or os.environ.get("OPENAI_MODEL", "")
        or env_values.get("MODEL_ID", "")
        or env_values.get("OPENAI_MODEL", "")
    )

    if not api_url or not api_key or not model:
        raise ValueError(
            "Missing API configuration. Provide --api-url/--api-key/--model or set them in .env "
            "using url/apikey/MODEL_ID."
        )

    if not api_url.rstrip("/").endswith("/chat/completions"):
        api_url = api_url.rstrip("/") + "/chat/completions"

    return APISettings(
        api_url=api_url,
        api_key=api_key,
        model=model,
        timeout_sec=args.timeout_sec,
        max_retries=args.max_retries,
        retry_base_delay_sec=args.retry_base_delay_sec,
        retry_max_delay_sec=args.retry_max_delay_sec,
        rate_limit_cooldown_sec=args.rate_limit_cooldown_sec,
        max_concurrent_requests=max(1, int(args.max_concurrent_requests)),
    )


class ChatClient:
    def __init__(self, settings: APISettings, usage_tracker: UsageTracker | None = None):
        self.settings = settings
        self.usage_tracker = usage_tracker
        self._request_semaphore = threading.Semaphore(settings.max_concurrent_requests)

    def _compute_retry_delay(self, attempt: int, exc: Exception) -> float:
        delay = min(
            self.settings.retry_base_delay_sec * (2 ** (attempt - 1)),
            self.settings.retry_max_delay_sec,
        )
        response = getattr(exc, "response", None)
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
            if response.status_code == 429:
                delay = max(delay, self.settings.rate_limit_cooldown_sec)
        return delay

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        top_p: float,
        stage_name: str,
    ) -> str:
        payload = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                with self._request_semaphore:
                    response = requests.post(
                        self.settings.api_url,
                        headers=headers,
                        json=payload,
                        timeout=self.settings.timeout_sec,
                    )
                response.raise_for_status()
                data = response.json()
                message = data["choices"][0]["message"]["content"]
                if isinstance(message, list):
                    text = "".join(str(item.get("text", "")) for item in message if isinstance(item, dict))
                else:
                    text = str(message)
                text = text.strip()
                if not text:
                    raise ValueError(f"Empty model response: {data}")
                if self.usage_tracker is not None:
                    self.usage_tracker.record(stage_name, data.get("usage"))
                return text
            except Exception as exc:  # pragma: no cover - network paths are hard to unit-test here.
                last_error = exc
                if attempt == self.settings.max_retries:
                    break
                time.sleep(self._compute_retry_delay(attempt, exc))
        raise RuntimeError(f"Chat completion failed after {self.settings.max_retries} attempts: {last_error}")


def load_texts(dataset: str, sample_keys: np.ndarray) -> list[str]:
    root = repo_root()
    domain, subset = dataset.split("_", 1)
    texts = []
    if domain == "weather":
        for key in sample_keys:
            path = root / "dataset" / "weather" / "gpt_summary" / f"{subset}_{int(key)}.txt"
            texts.append(path.read_text(encoding="utf-8"))
        return texts
    if domain == "finance":
        for key in sample_keys:
            path = root / "dataset" / "finance" / "gpt_summary" / f"{int(key)}.txt"
            texts.append(path.read_text(encoding="utf-8"))
        return texts
    suffix = "positive" if subset == "positive" else "mortality"
    for key in sample_keys:
        path = root / "dataset" / "healthcare" / "gpt_summary" / f"{int(key)}_{suffix}.txt"
        texts.append(path.read_text(encoding="utf-8"))
    return texts


def load_explanations(expl_dir: Path, split_name: str) -> dict[str, list[dict[str, Any]]]:
    path = expl_dir / f"{split_name}_expl.json"
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {str(key): value for key, value in payload.items()}


def one_hot_from_predictions(y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    prob = np.zeros((len(y_pred), num_classes), dtype=np.float32)
    prob[np.arange(len(y_pred)), y_pred.astype(int)] = 1.0
    return prob


def hard_prediction_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, float]:
    return classification_metrics(y_true, y_pred, one_hot_from_predictions(y_pred, num_classes))


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json_pretty(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)


def prediction_system_prompt(dataset: str) -> str:
    return prediction_system_prompt_for_style(dataset, prompt_style="generic")


def weather_original_enabled(dataset: str, prompt_style: str) -> bool:
    return prompt_style == "weather_original" and dataset.startswith("weather_")


def weather_city_full_name(dataset: str) -> str:
    return WEATHER_CITY_NAME.get(dataset.split("_", 1)[1], dataset.split("_", 1)[1])


def weather_outcome_sentence(label: str) -> str:
    return "It rained." if label == "rain" else "It did not rain."


def weather_outcome_phrase(label: str) -> str:
    return "rained" if label == "rain" else "not rained"


def prediction_system_prompt_for_style(dataset: str, prompt_style: str) -> str:
    spec = get_task_spec(dataset)
    prompt_spec = domain_prompt_spec(dataset)
    if weather_original_enabled(dataset, prompt_style):
        return (
            "Your job is to act as a professional weather forecaster. "
            "You will be given a summary of the weather from the past 24 hours. "
            "Based on this information, your task is to predict whether it will rain in the next 24 hours."
        )
    return (
        f"Your job is to act as a {prompt_spec.role_name}. "
        f"You will be given a {prompt_spec.summary_name} for a classification task. "
        f"{spec.task_summary}"
    )


def label_space_text(dataset: str) -> str:
    spec = get_task_spec(dataset)
    return ", ".join(f"'{label}'" for label in spec.class_names)


def build_prototype_prediction_prompt(
    dataset: str,
    text: str,
    prototypes: list[dict[str, Any]],
    top_k: int,
    prompt_style: str = "generic",
) -> str:
    spec = get_task_spec(dataset)
    prompt_spec = domain_prompt_spec(dataset)
    k = min(len(prototypes), top_k)
    if weather_original_enabled(dataset, prompt_style):
        city_name = weather_city_full_name(dataset)
        user_prompt = f"Your task is to predict whether it will rain or not in {city_name} in the next 24 hours. "
        user_prompt += f"First, review the following {k} prototype text segments and outcomes, so that you can refer to when making predictions:\n\n"
        for idx, proto in enumerate(prototypes[:k], start=1):
            proto_label = spec.class_names[int(proto["Class"])]
            user_prompt += f"Prototype #{idx}: {proto['Prototype']}"
            user_prompt += f"\nCorresponding Segment#{idx}: {proto['Input Segment']}"
            user_prompt += f"\nRelevance Score #{idx}: {float(proto['Similarity']):.4f}"
            user_prompt += f"\nOutcome #{idx}: {weather_outcome_sentence(proto_label)}\n\n"
        user_prompt += "Next, review the weather summary of the last 24 hours:\n\n"
        user_prompt += f"Summary: {text}\n\n"
        user_prompt += "Outcome:\n\n"
        user_prompt += "Based on your understanding of the provided information of each prototype, "
        user_prompt += "predict the outcome of the current weather summary. "
        user_prompt += "Respond your prediction with either 'rain' or 'not rain'. "
        user_prompt += "Response should not include other terms."
        return user_prompt
    user_prompt = f"Your task is event classification for the following setting: {spec.task_summary} "
    user_prompt += f"First, review the following {k} prototype text segments and outcomes so that you can refer to them when making a prediction.\n\n"
    for idx, proto in enumerate(prototypes[:k], start=1):
        proto_class = int(proto["Class"])
        proto_label = spec.class_names[proto_class]
        user_prompt += f"Prototype #{idx}: {proto['Prototype']}\n"
        user_prompt += f"Corresponding Segment #{idx}: {proto['Input Segment']}\n"
        user_prompt += f"Relevance Score #{idx}: {float(proto['Similarity']):.4f}\n"
        user_prompt += f"Outcome #{idx}: {proto_label}\n\n"

    user_prompt += f"Next, review the {prompt_spec.summary_name} describing {prompt_spec.current_summary_intro}:\n\n"
    user_prompt += f"Summary: {text}\n\n"
    user_prompt += "Based on your understanding of the prototypes and the current summary, "
    user_prompt += f"predict the outcome for the current summary. Respond with exactly one label from: {label_space_text(dataset)}. "
    user_prompt += "Do not provide any other details."
    return user_prompt


def build_summary_prediction_prompt(dataset: str, text: str, prompt_style: str = "generic") -> str:
    spec = get_task_spec(dataset)
    prompt_spec = domain_prompt_spec(dataset)
    if weather_original_enabled(dataset, prompt_style):
        city_name = weather_city_full_name(dataset)
        user_prompt = f"Your task is to predict whether it will rain or not in {city_name} in the next 24 hours. "
        user_prompt += "First, review the weather summary of the last 24 hours:\n\n"
        user_prompt += f"Summary: {text}\n\n"
        user_prompt += "Outcome:\n\n"
        user_prompt += "Based on your understanding, "
        user_prompt += "predict the outcome of the current weather summary. "
        user_prompt += "Respond your prediction with either 'rain' or 'not rain'. "
        user_prompt += "Response should not include other terms."
        return user_prompt
    user_prompt = f"Your task is event classification for the following setting: {spec.task_summary} "
    user_prompt += f"Review the {prompt_spec.summary_name} describing {prompt_spec.current_summary_intro}:\n\n"
    user_prompt += f"Summary: {text}\n\n"
    user_prompt += f"Predict the outcome for the current summary. Respond with exactly one label from: {label_space_text(dataset)}. "
    user_prompt += "Do not provide any other details."
    return user_prompt


def reflection_system_prompt(dataset: str, correct_flag: str, update: bool, prompt_style: str = "generic") -> str:
    prompt_spec = domain_prompt_spec(dataset)
    if weather_original_enabled(dataset, prompt_style):
        city_name = weather_city_full_name(dataset)
        if update:
            return (
                "You are an advanced reasoning agent that can improve the quality of weather summary "
                "based on self reflection. You will receive a reflection report up to this point. "
                "You will also be given new weather summaries, "
                f"and {correct_flag} predictions of whether it will rain or not in {city_name} in the next 24 hours. "
                "Your task is to learn some reflections and update the current report that guides the refinement of weather summaries."
            )
        return (
            "You are an advanced reasoning agent that can improve the quality of weather summary "
            "based on self reflection. You will be given the weather summaries, "
            f"and {correct_flag} predictions of whether it will rain or not in {city_name} in the next 24 hours. "
            "Your task is to learn some reflections that guides the refinement of weather summaries."
        )
    if update:
        return (
            f"You are an advanced reasoning agent that can improve the quality of {prompt_spec.summary_name} "
            "based on self reflection. You will receive a current reflection report, additional summaries, "
            "actual outcomes, and predictions. Your task is to update the report with precise guidance that "
            "helps refine future summaries."
        )
    return (
        f"You are an advanced reasoning agent that can improve the quality of {prompt_spec.summary_name} "
        "based on self reflection. You will be given summaries, actual outcomes, and predictions. "
        f"Your task is to learn reflections from {correct_flag} predictions that guide future refinement."
    )


def build_reflection_prompt(
    dataset: str,
    texts: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    indices: list[int],
    actual_label: str,
    predicted_label: str,
    correct_flag: str,
    previous_reflection: str | None,
    prompt_style: str = "generic",
) -> str:
    prompt_spec = domain_prompt_spec(dataset)
    if weather_original_enabled(dataset, prompt_style):
        city_name = weather_city_full_name(dataset)
        actual_phrase = weather_outcome_phrase(actual_label)
        predicted_phrase = weather_outcome_phrase(predicted_label)
        parts = []
        if previous_reflection is None:
            parts.append(
                f"Your task is to analyze the provided weather summaries with {correct_flag} predictions, so as to generate a reflection report improving its quality for the prediction of whether it will rain or not in {city_name} in the next 24 hours. \n\n"
            )
            parts.append(
                f'Review the following {len(indices)} weather summaries with "{actual_phrase}" actual outcomes and "{predicted_phrase}" predictions.\n'
            )
        else:
            parts.append(
                f"Your task is to analyze the provided weather summaries with {correct_flag} predictions, in order to update the reflection report improving its quality for the prediction of whether it will rain or not in {city_name} in the next 24 hours. \n\n"
            )
            parts.append("First, review the following reflection report up to this point:\n")
            parts.append(previous_reflection)
            parts.append("\n\n")
            parts.append(
                f'Next, review the following {len(indices)} new weather summaries with "{actual_phrase}" actual outcomes and "{predicted_phrase}" predictions.\n'
            )
        for local_idx, sample_idx in enumerate(indices, start=1):
            parts.append(f"Summary #{local_idx}: {texts[sample_idx]}\n")
            parts.append(f"\nActual Outcome #{local_idx}: {weather_outcome_sentence(get_task_spec(dataset).class_names[int(y_true[sample_idx])])}\n")
            parts.append(f"\nPrediction #{local_idx}: {weather_outcome_sentence(get_task_spec(dataset).class_names[int(y_pred[sample_idx])])}\n\n")
        if previous_reflection is None:
            parts.append("Reflection report: [Your Response]\n")
            parts.append("Based on your analysis, write a high-quality reflection report that ")
        else:
            parts.append("Updated Reflection Report: [Your Response]\n")
            parts.append("Based on your analysis, update the current reflection report so that it ")
        if correct_flag == "correct":
            parts.append(f'summarizes key phrases or sentences that led to correct predictions for "{actual_phrase}" outcomes. ')
        else:
            parts.append(
                f'summarizes commonly misinterpreted and overlooked phrases or sentences that led to incorrectly predicting "{predicted_phrase}" for "{actual_phrase}" actual outcomes. '
            )
        parts.append("Use precise terms to convey a clear and professional analysis, ")
        parts.append("and avoid overly general statements. ")
        parts.append("The report should be a comprehensive and informative paragraph, ")
        parts.append("which can be generalized to refine similar weather summaries. ")
        parts.append("Your response should not include other terms.")
        return "".join(parts)
    verb = "update" if previous_reflection else "generate"
    header = (
        f"Your task is to analyze the provided {prompt_spec.summary_name_plural} with {correct_flag} predictions "
        f"and {verb} a reflection report that improves {prompt_spec.summary_name} quality for the task: "
        f"{get_task_spec(dataset).task_summary}\n\n"
    )

    parts = [header]
    if previous_reflection:
        parts.append("First, review the current reflection report:\n")
        parts.append(previous_reflection)
        parts.append("\n\n")

    parts.append(
        f"Review the following {len(indices)} summaries with actual outcome '{actual_label}' "
        f"and prediction '{predicted_label}'.\n"
    )
    for local_idx, sample_idx in enumerate(indices, start=1):
        parts.append(f"Summary #{local_idx}: {texts[sample_idx]}\n")
        parts.append(f"Actual Outcome #{local_idx}: {get_task_spec(dataset).class_names[int(y_true[sample_idx])]}\n")
        parts.append(f"Prediction #{local_idx}: {get_task_spec(dataset).class_names[int(y_pred[sample_idx])]}\n\n")

    if correct_flag == "correct":
        objective = (
            f"summarizes key phrases or sentences that led to correct predictions for the actual outcome '{actual_label}'"
        )
    else:
        objective = (
            f"summarizes commonly misinterpreted or overlooked phrases that led to incorrectly predicting "
            f"'{predicted_label}' when the actual outcome was '{actual_label}'"
        )

    parts.append("Reflection Report: [Your Response]\n")
    parts.append(
        f"Based on your analysis, write or update a high-quality reflection report that {objective}. "
        "Use precise terms, avoid overly general statements, and write one comprehensive paragraph that can "
        "generalize to similar summaries. Your response should not include other terms."
    )
    return "".join(parts)


def build_reflection_summary_prompt(dataset: str, reflection_groups: list[dict[str, Any]], prompt_style: str = "generic") -> tuple[str, str]:
    prompt_spec = domain_prompt_spec(dataset)
    if weather_original_enabled(dataset, prompt_style):
        system_prompt = "You are an advanced summarization agent that can generate high-quality summarization . "
        system_prompt += "You will be given previously generated reflections for text refinement, from the correct "
        system_prompt += "and incorrect predictions of weather texts. "
        system_prompt += "Your current task is to summarize these long reflections to better guide weather text refinement."
        parts = [
            "Your task is to summarize the long reflections derived from previous predictions of weather contents. ",
            "The goal is to generate a high-quality report aimed at improving the weather text quality for better predictive accuracy. ",
            "First, review the reflections from all combinations of possible predictions and actual outcomes.\n\n",
        ]
        for idx, group in enumerate(reflection_groups, start=1):
            message = "key phrases or sentences" if group["correct_flag"] == "correct" else "commonly misinterpreted and overlooked phrases or sentences"
            parts.append(
                f"{idx}. Review the following reflections that identify {message} for '{weather_outcome_phrase(group['predicted_label'])}' predictions and '{weather_outcome_phrase(group['actual_label'])}' actual outcomes.\n\n"
            )
            parts.append(group["final_reflection"])
            parts.append("\n\n")
        parts.append(
            "Based on your analysis, summarize the reflections of different scenarios and write a comprehensive report that provides guidelines to select the most important content in new weather texts where the actual outcome is unknown. "
        )
        parts.append(
            "Your response should keep the enough details, yet effective, to improve the text quality for downstream prediction. "
        )
        parts.append("Your response should not include other terms.")
        return system_prompt, "".join(parts)
    system_prompt = (
        "You are an advanced summarization agent that can generate a high-quality summary of reflections "
        f"for refining {prompt_spec.summary_name_plural}. You will receive reflections extracted from both "
        "correct and incorrect predictions."
    )
    parts = [
        f"Your task is to summarize long reflections derived from previous predictions of {prompt_spec.summary_name_plural}. ",
        f"The goal is to generate a comprehensive report that improves {prompt_spec.summary_name} quality for downstream prediction.\n\n",
    ]
    for idx, group in enumerate(reflection_groups, start=1):
        if group["correct_flag"] == "correct":
            message = "key phrases or sentences"
        else:
            message = "commonly misinterpreted or overlooked phrases"
        parts.append(
            f"{idx}. Reflection for actual outcome '{group['actual_label']}' and prediction "
            f"'{group['predicted_label']}' capturing {message}:\n"
        )
        parts.append(group["final_reflection"])
        parts.append("\n\n")
    parts.append(
        f"Based on your analysis, summarize these reflections into one report that provides actionable guidance "
        f"for selecting the most important content in new {prompt_spec.summary_name_plural} where the true outcome "
        "is unknown. Keep enough detail to improve prediction, and output only the report."
    )
    return system_prompt, "".join(parts)


def refinement_system_prompt(dataset: str, prompt_style: str = "generic") -> str:
    prompt_spec = domain_prompt_spec(dataset)
    if weather_original_enabled(dataset, prompt_style):
        return (
            "You are an advanced refinement agent designed to enhance the quality of weather summary. "
            "You will be provided with reflective thoughts analyzed from other weather summaries, "
            "and a weather summary that requires refinement. "
            "Your task is to generate a refined weather summary, "
            "by examining how reflective thoughts applied to the current summary."
        )
    return (
        f"You are an advanced refinement agent designed to enhance the quality of a {prompt_spec.summary_name}. "
        "You will be provided with reflection guidance and a summary that requires refinement. "
        "Your task is to generate a refined summary that preserves useful information while emphasizing predictive signal."
    )


def build_refinement_prompt(dataset: str, reflection_summary: str, text: str, prompt_style: str = "generic") -> str:
    prompt_spec = domain_prompt_spec(dataset)
    if weather_original_enabled(dataset, prompt_style):
        city_name = weather_city_full_name(dataset)
        return (
            f"Your task is to generate a refined weather summary from the current summary, to improve its predictions of whether it will rain or not in {city_name} in the next 24 hours. "
            "First, review the following reflections that provide guidelines for refinment:\n\n"
            f"{reflection_summary}\n\n"
            "Next, review the current weather summary that describes the weather situation of the last 24 hours:\n\n"
            f"Summary: {text}\n\n"
            "Based on your understanding, generate a new weather summary by selecting relevant content in the current summary, "
            f"which provides insights crucial for understanding the weather situation in {city_name} . "
            "Response should not include other terms."
        )
    return (
        f"Your task is to generate a refined {prompt_spec.summary_name} for the following setting: "
        f"{get_task_spec(dataset).task_summary}\n\n"
        "First, review the reflection guidance:\n\n"
        f"{reflection_summary}\n\n"
        f"Next, review the current {prompt_spec.summary_name} describing {prompt_spec.current_summary_intro}:\n\n"
        f"Summary: {text}\n\n"
        "Generate a refined summary that selects the most relevant content for predicting the unknown outcome. "
        "Output only the refined summary."
    )


def parse_prediction_response(dataset: str, response_text: str) -> int:
    parsed = parse_label_text(response_text, get_task_spec(dataset))
    if parsed is None:
        raise ValueError(f"Could not parse label from response: {response_text!r}")
    return parsed


def maybe_lookup_prototypes(
    explanations: dict[str, list[dict[str, Any]]],
    local_idx: int,
    sample_key: int,
) -> list[dict[str, Any]]:
    local_key = str(local_idx)
    if local_key in explanations:
        return explanations[local_key]
    sample_key_str = str(sample_key)
    if sample_key_str in explanations:
        return explanations[sample_key_str]
    raise KeyError(f"Missing explanations for local index {local_idx} / sample key {sample_key}")


def run_prediction_stage(
    client: ChatClient,
    dataset: str,
    texts: list[str],
    sample_ids: list[str],
    output_path: Path,
    system_prompt: str,
    prompt_builder,
    temperature: float,
    max_tokens: int,
    top_p: float,
    num_workers: int,
    overwrite: bool,
    stage_name: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    payload = load_json(output_path, {"items": {}})
    items = payload.setdefault("items", {})

    pending = []
    for idx, sample_id in enumerate(sample_ids):
        if overwrite:
            items.pop(str(idx), None)
        if str(idx) not in items:
            pending.append((idx, sample_id))

    def _run_single(idx: int, sample_id: str) -> tuple[int, str, str, int]:
        user_prompt = prompt_builder(idx)
        response_text = client.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stage_name=stage_name,
        )
        parsed_label = parse_prediction_response(dataset, response_text)
        return idx, sample_id, response_text, int(parsed_label)

    if num_workers <= 1:
        for idx, sample_id in pending:
            result_idx, result_sample_id, response_text, parsed_label = _run_single(idx, sample_id)
            items[str(result_idx)] = {
                "sample_id": result_sample_id,
                "response_text": response_text,
                "parsed_label": parsed_label,
            }
            save_json_pretty(output_path, payload)
    else:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            future_map = {
                executor.submit(_run_single, idx, sample_id): (idx, sample_id)
                for idx, sample_id in pending
            }
            for future in as_completed(future_map):
                result_idx, result_sample_id, response_text, parsed_label = future.result()
                items[str(result_idx)] = {
                    "sample_id": result_sample_id,
                    "response_text": response_text,
                    "parsed_label": parsed_label,
                }
                save_json_pretty(output_path, payload)

    y_pred = np.array([int(items[str(idx)]["parsed_label"]) for idx in range(len(sample_ids))], dtype=np.int64)
    return y_pred, payload


def split_reflection_groups(y_true: np.ndarray, y_pred: np.ndarray, class_names: tuple[str, ...]) -> list[dict[str, Any]]:
    groups = []
    num_classes = len(class_names)
    for actual in range(num_classes):
        correct_idx = np.where((y_true == actual) & (y_pred == actual))[0].tolist()
        if correct_idx:
            groups.append(
                {
                    "correct_flag": "correct",
                    "actual": actual,
                    "predicted": actual,
                    "actual_label": class_names[actual],
                    "predicted_label": class_names[actual],
                    "indices": correct_idx,
                }
            )
    for actual in range(num_classes):
        for predicted in range(num_classes):
            if actual == predicted:
                continue
            incorrect_idx = np.where((y_true == actual) & (y_pred == predicted))[0].tolist()
            if incorrect_idx:
                groups.append(
                    {
                        "correct_flag": "incorrect",
                        "actual": actual,
                        "predicted": predicted,
                        "actual_label": class_names[actual],
                        "predicted_label": class_names[predicted],
                        "indices": incorrect_idx,
                    }
                )
    return groups


def run_reflection_stage(
    client: ChatClient,
    dataset: str,
    texts: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    batch_size: int,
    temperature: float,
    max_tokens: int,
    top_p: float,
    overwrite: bool,
    prompt_style: str,
) -> list[dict[str, Any]]:
    spec = get_task_spec(dataset)
    payload = load_json(output_path, {"groups": []})
    cached_groups = {f"{g['actual']}->{g['predicted']}": g for g in payload.get("groups", [])}
    result_groups = []

    for group in split_reflection_groups(y_true, y_pred, spec.class_names):
        group_key = f"{group['actual']}->{group['predicted']}"
        cached = cached_groups.get(group_key, {})
        trajectory = list(cached.get("trajectory", []))
        if overwrite:
            trajectory = []
        batches = [group["indices"][i : i + batch_size] for i in range(0, len(group["indices"]), batch_size)]
        previous_reflection = trajectory[-1] if trajectory else None

        start_batch = len(trajectory)
        for batch_id in range(start_batch, len(batches)):
            batch = batches[batch_id]
            system_prompt = reflection_system_prompt(
                dataset=dataset,
                correct_flag=group["correct_flag"],
                update=previous_reflection is not None,
                prompt_style=prompt_style,
            )
            user_prompt = build_reflection_prompt(
                dataset=dataset,
                texts=texts,
                y_true=y_true,
                y_pred=y_pred,
                indices=batch,
                actual_label=group["actual_label"],
                predicted_label=group["predicted_label"],
                correct_flag=group["correct_flag"],
                previous_reflection=previous_reflection,
                prompt_style=prompt_style,
            )
            previous_reflection = client.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                stage_name="reflection_generation",
            )
            trajectory.append(previous_reflection)
            serialized_groups = result_groups + [
                {
                    **group,
                    "trajectory": trajectory,
                    "final_reflection": previous_reflection,
                }
            ]
            save_json_pretty(output_path, {"groups": serialized_groups})

        result_groups.append(
            {
                **group,
                "trajectory": trajectory,
                "final_reflection": trajectory[-1],
            }
        )
        save_json_pretty(output_path, {"groups": result_groups})

    return result_groups


def run_summary_stage(
    client: ChatClient,
    dataset: str,
    reflection_groups: list[dict[str, Any]],
    output_path: Path,
    temperature: float,
    max_tokens: int,
    top_p: float,
    overwrite: bool,
    prompt_style: str,
) -> str:
    if output_path.exists() and not overwrite:
        return output_path.read_text(encoding="utf-8")
    system_prompt, user_prompt = build_reflection_summary_prompt(dataset, reflection_groups, prompt_style=prompt_style)
    reflection_summary = client.complete(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        stage_name="reflection_summary",
    )
    ensure_dir(output_path.parent)
    output_path.write_text(reflection_summary, encoding="utf-8")
    return reflection_summary


def run_refinement_stage(
    client: ChatClient,
    dataset: str,
    texts: list[str],
    sample_ids: list[str],
    reflection_summary: str,
    output_path: Path,
    temperature: float,
    max_tokens: int,
    top_p: float,
    num_workers: int,
    overwrite: bool,
    stage_name: str,
    prompt_style: str,
) -> list[str]:
    payload = load_json(output_path, {"items": {}})
    items = payload.setdefault("items", {})
    system_prompt = refinement_system_prompt(dataset, prompt_style=prompt_style)

    pending = []
    for idx, sample_id in enumerate(sample_ids):
        if overwrite:
            items.pop(str(idx), None)
        if str(idx) not in items:
            pending.append((idx, sample_id))

    def _run_single(idx: int, sample_id: str) -> tuple[int, str, str]:
        user_prompt = build_refinement_prompt(dataset, reflection_summary, texts[idx], prompt_style=prompt_style)
        refined_text = client.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stage_name=stage_name,
        )
        return idx, sample_id, refined_text

    if num_workers <= 1:
        for idx, sample_id in pending:
            result_idx, result_sample_id, refined_text = _run_single(idx, sample_id)
            items[str(result_idx)] = {
                "sample_id": result_sample_id,
                "refined_text": refined_text,
            }
            save_json_pretty(output_path, payload)
    else:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            future_map = {
                executor.submit(_run_single, idx, sample_id): (idx, sample_id)
                for idx, sample_id in pending
            }
            for future in as_completed(future_map):
                result_idx, result_sample_id, refined_text = future.result()
                items[str(result_idx)] = {
                    "sample_id": result_sample_id,
                    "refined_text": refined_text,
                }
                save_json_pretty(output_path, payload)

    return [str(items[str(idx)]["refined_text"]) for idx in range(len(sample_ids))]


def run_agent_pipeline(
    dataset: str,
    expl_dir: Path,
    results_dir: Path,
    api_settings: APISettings,
    *,
    temperature_predict: float = 0.3,
    temperature_reflect: float = 0.7,
    temperature_refine: float = 0.7,
    max_tokens: int = 2048,
    top_p: float = 1.0,
    reflection_batch_size: int = 20,
    prototype_top_k: int = 5,
    prompt_style: str = "generic",
    num_workers: int = 4,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    ensure_dir(results_dir)
    usage_tracker = UsageTracker(results_dir / "token_usage.json", reset=overwrite)
    client = ChatClient(api_settings, usage_tracker=usage_tracker)
    spec = get_task_spec(dataset)

    train_split = maybe_slice_split(load_timecap_split(dataset, "train"), max_train_samples)
    val_split = maybe_slice_split(load_timecap_split(dataset, "val"), max_eval_samples)
    test_split = maybe_slice_split(load_timecap_split(dataset, "test"), max_eval_samples)

    train_texts = load_texts(dataset, train_split.sample_keys)
    val_texts = load_texts(dataset, val_split.sample_keys)
    test_texts = load_texts(dataset, test_split.sample_keys)

    train_expl = load_explanations(expl_dir, "train")
    _ = load_explanations(expl_dir, "val")
    _ = load_explanations(expl_dir, "test")

    system_prompt = prediction_system_prompt_for_style(dataset, prompt_style=prompt_style)
    train_pred, train_payload = run_prediction_stage(
        client=client,
        dataset=dataset,
        texts=train_texts,
        sample_ids=train_split.sample_ids,
        output_path=results_dir / "train_prototype_predictions.json",
        system_prompt=system_prompt,
        prompt_builder=lambda idx: build_prototype_prediction_prompt(
            dataset=dataset,
            text=train_texts[idx],
            prototypes=maybe_lookup_prototypes(train_expl, idx, int(train_split.sample_keys[idx])),
            top_k=prototype_top_k,
            prompt_style=prompt_style,
        ),
        temperature=temperature_predict,
        max_tokens=max_tokens,
        top_p=top_p,
        num_workers=num_workers,
        overwrite=overwrite,
        stage_name="train_prototype_prediction",
    )
    train_metrics = hard_prediction_metrics(train_split.y, train_pred, spec.num_classes)

    reflection_groups = run_reflection_stage(
        client=client,
        dataset=dataset,
        texts=train_texts,
        y_true=train_split.y,
        y_pred=train_pred,
        output_path=results_dir / "reflection_groups.json",
        batch_size=reflection_batch_size,
        temperature=temperature_reflect,
        max_tokens=max_tokens,
        top_p=top_p,
        overwrite=overwrite,
        prompt_style=prompt_style,
    )
    reflection_summary = run_summary_stage(
        client=client,
        dataset=dataset,
        reflection_groups=reflection_groups,
        output_path=results_dir / "reflection_summary.txt",
        temperature=temperature_reflect,
        max_tokens=max_tokens,
        top_p=top_p,
        overwrite=overwrite,
        prompt_style=prompt_style,
    )

    refined_train_texts = run_refinement_stage(
        client=client,
        dataset=dataset,
        texts=train_texts,
        sample_ids=train_split.sample_ids,
        reflection_summary=reflection_summary,
        output_path=results_dir / "refined_train_texts.json",
        temperature=temperature_refine,
        max_tokens=max_tokens,
        top_p=top_p,
        num_workers=num_workers,
        overwrite=overwrite,
        stage_name="refine_train_summaries",
        prompt_style=prompt_style,
    )
    refined_val_texts = run_refinement_stage(
        client=client,
        dataset=dataset,
        texts=val_texts,
        sample_ids=val_split.sample_ids,
        reflection_summary=reflection_summary,
        output_path=results_dir / "refined_val_texts.json",
        temperature=temperature_refine,
        max_tokens=max_tokens,
        top_p=top_p,
        num_workers=num_workers,
        overwrite=overwrite,
        stage_name="refine_val_summaries",
        prompt_style=prompt_style,
    )
    refined_test_texts = run_refinement_stage(
        client=client,
        dataset=dataset,
        texts=test_texts,
        sample_ids=test_split.sample_ids,
        reflection_summary=reflection_summary,
        output_path=results_dir / "refined_test_texts.json",
        temperature=temperature_refine,
        max_tokens=max_tokens,
        top_p=top_p,
        num_workers=num_workers,
        overwrite=overwrite,
        stage_name="refine_test_summaries",
        prompt_style=prompt_style,
    )

    val_pred_original, val_original_payload = run_prediction_stage(
        client=client,
        dataset=dataset,
        texts=val_texts,
        sample_ids=val_split.sample_ids,
        output_path=results_dir / "val_predictions_original.json",
        system_prompt=system_prompt,
        prompt_builder=lambda idx: build_summary_prediction_prompt(dataset, val_texts[idx], prompt_style=prompt_style),
        temperature=temperature_predict,
        max_tokens=max_tokens,
        top_p=top_p,
        num_workers=num_workers,
        overwrite=overwrite,
        stage_name="val_original_prediction",
    )
    val_pred_refined, val_refined_payload = run_prediction_stage(
        client=client,
        dataset=dataset,
        texts=refined_val_texts,
        sample_ids=val_split.sample_ids,
        output_path=results_dir / "val_predictions_refined.json",
        system_prompt=system_prompt,
        prompt_builder=lambda idx: build_summary_prediction_prompt(dataset, refined_val_texts[idx], prompt_style=prompt_style),
        temperature=temperature_predict,
        max_tokens=max_tokens,
        top_p=top_p,
        num_workers=num_workers,
        overwrite=overwrite,
        stage_name="val_refined_prediction",
    )
    test_pred_refined, test_refined_payload = run_prediction_stage(
        client=client,
        dataset=dataset,
        texts=refined_test_texts,
        sample_ids=test_split.sample_ids,
        output_path=results_dir / "test_predictions_refined.json",
        system_prompt=system_prompt,
        prompt_builder=lambda idx: build_summary_prediction_prompt(dataset, refined_test_texts[idx], prompt_style=prompt_style),
        temperature=temperature_predict,
        max_tokens=max_tokens,
        top_p=top_p,
        num_workers=num_workers,
        overwrite=overwrite,
        stage_name="test_refined_prediction",
    )

    val_metrics_original = hard_prediction_metrics(val_split.y, val_pred_original, spec.num_classes)
    val_metrics_refined = hard_prediction_metrics(val_split.y, val_pred_refined, spec.num_classes)
    test_metrics_refined = hard_prediction_metrics(test_split.y, test_pred_refined, spec.num_classes)

    api_summary = asdict(api_settings)
    api_summary["api_key"] = "***"

    summary = {
        "dataset": dataset,
        "prompt_style": prompt_style,
        "api": api_summary,
        "task_summary": spec.task_summary,
        "splits": {
            "train": len(train_split.sample_ids),
            "val": len(val_split.sample_ids),
            "test": len(test_split.sample_ids),
        },
        "train_prototype_metrics": train_metrics,
        "val_original_metrics": val_metrics_original,
        "val_refined_metrics": val_metrics_refined,
        "test_refined_metrics": test_metrics_refined,
        "artifacts": {
            "train_predictions": str(results_dir / "train_prototype_predictions.json"),
            "reflection_groups": str(results_dir / "reflection_groups.json"),
            "reflection_summary": str(results_dir / "reflection_summary.txt"),
            "token_usage": str(results_dir / "token_usage.json"),
            "refined_train_texts": str(results_dir / "refined_train_texts.json"),
            "refined_val_texts": str(results_dir / "refined_val_texts.json"),
            "refined_test_texts": str(results_dir / "refined_test_texts.json"),
            "val_predictions_original": str(results_dir / "val_predictions_original.json"),
            "val_predictions_refined": str(results_dir / "val_predictions_refined.json"),
            "test_predictions_refined": str(results_dir / "test_predictions_refined.json"),
        },
        "token_usage": usage_tracker.snapshot(),
    }
    save_json(results_dir / "metrics.json", summary)
    save_json_pretty(results_dir / "prediction_payload_index.json", {
        "train_prototype_predictions": train_payload,
        "val_predictions_original": val_original_payload,
        "val_predictions_refined": val_refined_payload,
        "test_predictions_refined": test_refined_payload,
        "refined_train_count": len(refined_train_texts),
        "refined_val_count": len(refined_val_texts),
        "refined_test_count": len(refined_test_texts),
    })
    return summary


def main() -> int:
    args = parse_args()
    api_settings = resolve_api_settings(args)
    summary = run_agent_pipeline(
        dataset=args.dataset,
        expl_dir=Path(args.expl_dir),
        results_dir=Path(args.results_dir),
        api_settings=api_settings,
        temperature_predict=args.temperature_predict,
        temperature_reflect=args.temperature_reflect,
        temperature_refine=args.temperature_refine,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
        reflection_batch_size=args.reflection_batch_size,
        prototype_top_k=args.prototype_top_k,
        prompt_style=args.prompt_style,
        num_workers=args.num_workers,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
