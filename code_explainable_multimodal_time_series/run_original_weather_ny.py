#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import pickle as pkl
import shutil
import subprocess
import sys
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests


ROOT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT_DIR.parent
DATASET_DIR = ROOT_DIR / "dataset"
NOTEBOOK_PATH = DATASET_DIR / "timexl_agent.ipynb"
TRAIN_ENCODER_PATH = ROOT_DIR / "train_encoder.py"
GET_TEXT_EMBED_PATH = ROOT_DIR / "get_text_embedding.py"
DEFAULT_DOTENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "baselines" / "original_timexl_weather_ny"
DEFAULT_PYTHON_BIN = Path(sys.executable)
DEFAULT_LOCAL_BERT_DIR = PROJECT_ROOT / "encoder" / "bert-base-cased"


@dataclass
class APISettings:
    api_url: str
    api_key: str
    model: str
    timeout_sec: int
    max_retries: int
    retry_base_delay_sec: float
    retry_max_delay_sec: float
    rate_limit_cooldown_sec: float


@dataclass
class UsageTotals:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0


USAGE_TOTALS = UsageTotals()
AGENT_PROGRESS: dict[str, Any] = {
    "output_dir": None,
    "current_cell": None,
    "cell_calls": 0,
    "started_calls": 0,
    "completed_calls": 0,
    "current_request_total": None,
    "current_request_in_cell": None,
    "current_model": None,
    "current_max_tokens": None,
    "last_event": "idle",
    "last_elapsed_sec": None,
    "last_error": None,
    "updated_at_utc": None,
}


def _agent_progress_timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())


def _write_agent_progress() -> None:
    output_dir = AGENT_PROGRESS.get("output_dir")
    if not isinstance(output_dir, Path):
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {key: value for key, value in AGENT_PROGRESS.items() if key != "output_dir"}
    (output_dir / "agent_progress.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def configure_agent_progress(output_dir: Path) -> None:
    AGENT_PROGRESS.update(
        {
            "output_dir": output_dir,
            "current_cell": None,
            "cell_calls": 0,
            "started_calls": 0,
            "completed_calls": 0,
            "current_request_total": None,
            "current_request_in_cell": None,
            "current_model": None,
            "current_max_tokens": None,
            "last_event": "idle",
            "last_elapsed_sec": None,
            "last_error": None,
            "updated_at_utc": _agent_progress_timestamp(),
        }
    )
    _write_agent_progress()


def note_agent_cell_start(cell_idx: int) -> None:
    AGENT_PROGRESS.update(
        {
            "current_cell": cell_idx,
            "cell_calls": 0,
            "current_request_in_cell": None,
            "last_event": "cell_start",
            "last_error": None,
            "updated_at_utc": _agent_progress_timestamp(),
        }
    )
    _write_agent_progress()


def note_agent_cell_done(cell_idx: int) -> None:
    AGENT_PROGRESS.update(
        {
            "current_cell": cell_idx,
            "current_request_in_cell": None,
            "last_event": "cell_done",
            "last_error": None,
            "updated_at_utc": _agent_progress_timestamp(),
        }
    )
    _write_agent_progress()


def note_agent_cell_failed(cell_idx: int, exc: Exception) -> None:
    AGENT_PROGRESS.update(
        {
            "current_cell": cell_idx,
            "last_event": "cell_failed",
            "last_error": str(exc),
            "updated_at_utc": _agent_progress_timestamp(),
        }
    )
    _write_agent_progress()


def note_agent_request_start(model: str, max_tokens: int) -> tuple[int | None, int, int]:
    current_cell = AGENT_PROGRESS.get("current_cell")
    cell_calls = int(AGENT_PROGRESS.get("cell_calls") or 0) + 1
    started_calls = int(AGENT_PROGRESS.get("started_calls") or 0) + 1
    AGENT_PROGRESS.update(
        {
            "cell_calls": cell_calls,
            "started_calls": started_calls,
            "current_request_total": started_calls,
            "current_request_in_cell": cell_calls,
            "current_model": model,
            "current_max_tokens": max_tokens,
            "last_event": "request_start",
            "last_error": None,
            "updated_at_utc": _agent_progress_timestamp(),
        }
    )
    _write_agent_progress()
    return current_cell, cell_calls, started_calls


def note_agent_request_done(elapsed_sec: float) -> None:
    AGENT_PROGRESS.update(
        {
            "completed_calls": int(AGENT_PROGRESS.get("completed_calls") or 0) + 1,
            "last_event": "request_done",
            "last_elapsed_sec": round(elapsed_sec, 3),
            "last_error": None,
            "updated_at_utc": _agent_progress_timestamp(),
        }
    )
    _write_agent_progress()


def note_agent_request_retry(exc: Exception) -> None:
    AGENT_PROGRESS.update(
        {
            "last_event": "request_retry",
            "last_error": str(exc),
            "updated_at_utc": _agent_progress_timestamp(),
        }
    )
    _write_agent_progress()


def note_agent_request_failed(exc: Exception) -> None:
    AGENT_PROGRESS.update(
        {
            "last_event": "request_failed",
            "last_error": str(exc),
            "updated_at_utc": _agent_progress_timestamp(),
        }
    )
    _write_agent_progress()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the original code_explainable_multimodal_time_series weather_ny pipeline end-to-end."
    )
    parser.add_argument("--dotenv-path", type=str, default=str(DEFAULT_DOTENV_PATH))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--python-bin", type=str, default=str(DEFAULT_PYTHON_BIN))
    parser.add_argument("--lm-model", type=str, default="bert")
    parser.add_argument(
        "--lm-model-path",
        type=str,
        default=str(DEFAULT_LOCAL_BERT_DIR) if DEFAULT_LOCAL_BERT_DIR.exists() else "",
    )
    parser.add_argument("--cuda-visible-devices", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--skip-embedding", action="store_true")
    parser.add_argument("--skip-encoder", action="store_true")
    parser.add_argument("--skip-agent", action="store_true")
    parser.add_argument("--start-cell", type=int, default=None)
    parser.add_argument("--stop-after-cell", type=int, default=None)
    parser.add_argument("--api-url", type=str, default="")
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--timeout-sec", type=int, default=300)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--retry-base-delay-sec", type=float, default=5.0)
    parser.add_argument("--retry-max-delay-sec", type=float, default=120.0)
    parser.add_argument("--rate-limit-cooldown-sec", type=float, default=60.0)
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


def normalize_chat_completion_url(url: str) -> str:
    normalized = url.strip().strip('"').strip("'").rstrip("/")
    if not normalized:
        return ""
    if normalized.endswith("/chat/completions"):
        return normalized
    return normalized + "/chat/completions"


def resolve_api_settings(args: argparse.Namespace) -> APISettings:
    env_values = load_dotenv_values(Path(args.dotenv_path))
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
            "Missing API configuration. Provide --api-url/--api-key/--model or set url/apikey/MODEL_ID in .env."
        )

    return APISettings(
        api_url=normalize_chat_completion_url(api_url),
        api_key=api_key,
        model=model,
        timeout_sec=args.timeout_sec,
        max_retries=max(1, int(args.max_retries)),
        retry_base_delay_sec=max(0.0, float(args.retry_base_delay_sec)),
        retry_max_delay_sec=max(float(args.retry_base_delay_sec), float(args.retry_max_delay_sec)),
        rate_limit_cooldown_sec=max(0.0, float(args.rate_limit_cooldown_sec)),
    )


def build_env(cuda_visible_devices: str) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    return env


def run_subprocess(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    display_cmd = list(cmd)
    if len(display_cmd) >= 3 and display_cmd[1] == "-c":
        display_cmd = [display_cmd[0], "-c", "<inline_python>"] + display_cmd[3:]
    print(f"[run] cwd={cwd}")
    print(f"[run] command={' '.join(display_cmd)}")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def run_train_encoder_with_overridden_cuda(python_bin: str, env: dict[str, str]) -> None:
    source = TRAIN_ENCODER_PATH.read_text(encoding="utf-8")
    source = source.replace(
        "os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'",
        "os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3')",
        1,
    )
    run_subprocess([python_bin, "-c", source], cwd=ROOT_DIR, env=env)


def ensure_notebook_inputs() -> None:
    dates_src = PROJECT_ROOT / "dataset" / "weather" / "dates.pkl"
    dates_dst = DATASET_DIR / "dates.pkl"
    if not dates_dst.exists():
        if not dates_src.exists():
            raise FileNotFoundError(f"Missing notebook dependency: {dates_src}")
        shutil.copy2(dates_src, dates_dst)

    expl_link = DATASET_DIR / "expl_results"
    expl_src = ROOT_DIR / "expl_results"
    if not expl_link.exists():
        if not expl_src.exists():
            raise FileNotFoundError(f"Missing encoder outputs: {expl_src}")
        expl_link.symlink_to(expl_src, target_is_directory=True)

    summary_dir = DATASET_DIR / "weather_summary"
    fallback_summary_dir = PROJECT_ROOT / "dataset" / "weather" / "gpt_summary"
    with (DATASET_DIR / "indices.pkl").open("rb") as f:
        indices = pkl.load(f)
    linked = 0
    missing: list[str] = []
    for idx in indices:
        filename = f"ny_{idx}.txt"
        dst = summary_dir / filename
        if dst.exists():
            continue
        src = fallback_summary_dir / filename
        if not src.exists():
            missing.append(filename)
            continue
        dst.symlink_to(src)
        linked += 1
    if linked:
        print(f"[prepare] linked {linked} missing weather summaries from {fallback_summary_dir}")
    if missing:
        raise FileNotFoundError(
            "Missing weather summaries after fallback sync: "
            + ", ".join(missing[:10])
            + (" ..." if len(missing) > 10 else "")
        )


def extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def normalize_prediction_if_needed(messages: list[dict[str, Any]], text: str) -> str:
    user_text = "\n".join(extract_message_text(msg.get("content", "")) for msg in messages if msg.get("role") == "user")
    if "either 'rain' or 'not rain'" not in user_text:
        return text.strip()
    cleaned = text.strip()
    if not cleaned:
        return ""
    first_line = cleaned.splitlines()[0].strip()
    lowered = first_line.lower().replace(".", " ").replace(":", " ")
    lowered = " ".join(lowered.split())
    if "not rain" in lowered or lowered in {"no rain", "did not rain", "not raining"}:
        return "not rain"
    if lowered in {"rain", "rained", "rainy"} or lowered.startswith("rain "):
        return "rain"
    whole = " ".join(cleaned.lower().replace(".", " ").replace(":", " ").split())
    if "not rain" in whole or "did not rain" in whole:
        return "not rain"
    if " rain" in f" {whole}" or whole == "rain":
        return "rain"
    raise ValueError(f"Unrecognized weather label output: {first_line[:200]}")


def weather_label_prompt_hint() -> str:
    return "Respond your prediction with either 'rain' or 'not rain'."


def normalize_weather_label(text: str) -> str:
    return normalize_prediction_if_needed(
        [{"role": "user", "content": weather_label_prompt_hint()}],
        text,
    )


def is_valid_weather_label(text: str) -> bool:
    try:
        return normalize_weather_label(text) in {"rain", "not rain"}
    except Exception:  # noqa: BLE001
        return False


def weather_label_to_int(text: str) -> int:
    normalized = normalize_weather_label(text)
    if normalized == "not rain":
        return 0
    if normalized == "rain":
        return 1
    raise ValueError(f"Unexpected normalized weather label: {normalized}")


class _FakeMessage:
    def __init__(self, content: str):
        self.content = content


class _FakeChoice:
    def __init__(self, content: str):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content: str, raw: dict[str, Any]):
        self.choices = [_FakeChoice(content)]
        self.raw = raw


class _FakeCompletions:
    def __init__(self, client: "OpenAICompat"):
        self._client = client

    def create(self, *, model: str, messages: list[dict[str, Any]], temperature: float, max_tokens: int, top_p: float) -> _FakeResponse:
        return self._client._create(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p)


class _FakeChat:
    def __init__(self, client: "OpenAICompat"):
        self.completions = _FakeCompletions(client)


class OpenAICompat:
    default_settings: APISettings | None = None

    def __init__(self, api_key: str | None = None, base_url: str | None = None, **_: Any):
        settings = self.default_settings
        if settings is None:
            raise RuntimeError("OpenAICompat.default_settings was not initialized.")
        self._settings = settings
        self._api_key = api_key or settings.api_key
        self._api_url = normalize_chat_completion_url(base_url or settings.api_url)
        self._forced_model = settings.model
        self.chat = _FakeChat(self)

    def _retry_delay(self, attempt: int, response: requests.Response | None) -> float:
        delay = min(self._settings.retry_base_delay_sec * (2 ** (attempt - 1)), self._settings.retry_max_delay_sec)
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
            if response.status_code == 429:
                delay = max(delay, self._settings.rate_limit_cooldown_sec)
        return delay

    def _create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        top_p: float,
    ) -> _FakeResponse:
        payload = {
            "model": self._forced_model or model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
        }
        cell_idx, cell_request_no, total_request_no = note_agent_request_start(str(payload["model"]), int(max_tokens))
        print(
            f"[agent] cell={cell_idx} request={cell_request_no} total={total_request_no} start "
            f"model={payload['model']} max_tokens={max_tokens}",
            flush=True,
        )
        request_started_at = time.monotonic()
        last_error: Exception | None = None
        for attempt in range(1, self._settings.max_retries + 1):
            response: requests.Response | None = None
            try:
                response = requests.post(
                    self._api_url,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self._settings.timeout_sec,
                )
                response.raise_for_status()
                body = response.json()
                choice = body["choices"][0]
                message = choice["message"]
                raw_content = extract_message_text(message.get("content", ""))
                text = normalize_prediction_if_needed(messages, raw_content)
                if not text.strip():
                    finish_reason = choice.get("finish_reason", "unknown")
                    raise ValueError(f"Model returned empty content (finish_reason={finish_reason})")
                usage = body.get("usage", {})
                USAGE_TOTALS.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                USAGE_TOTALS.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
                USAGE_TOTALS.total_tokens += int(usage.get("total_tokens", 0) or 0)
                USAGE_TOTALS.calls += 1
                elapsed_sec = time.monotonic() - request_started_at
                note_agent_request_done(elapsed_sec)
                print(
                    f"[agent] cell={cell_idx} request={cell_request_no} total={total_request_no} done "
                    f"elapsed={elapsed_sec:.2f}s usage_total={usage.get('total_tokens', '-')}",
                    flush=True,
                )
                return _FakeResponse(text, body)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt >= self._settings.max_retries:
                    break
                note_agent_request_retry(exc)
                delay = self._retry_delay(attempt, response)
                print(
                    f"[agent] cell={cell_idx} request={cell_request_no} total={total_request_no} "
                    f"retry {attempt}/{self._settings.max_retries} after {delay:.1f}s: {exc}",
                    flush=True,
                )
                time.sleep(delay)
        if last_error is not None:
            note_agent_request_failed(last_error)
        raise RuntimeError(f"Chat completion failed after {self._settings.max_retries} attempts: {last_error}")


def install_fake_openai_module(settings: APISettings) -> types.ModuleType:
    OpenAICompat.default_settings = settings
    module = types.ModuleType("openai")
    module.OpenAI = OpenAICompat
    return module


def make_jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): make_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_jsonable(v) for v in value]
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def persist_agent_checkpoint(namespace: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, Any] = {}
    for key in [
        "reflection_summary",
        "reflection_all",
        "reflection_all_traj",
        "llm_pred_tr0",
        "llm_pred_va_s0",
        "llm_pred_va1",
    ]:
        if key in namespace:
            artifacts[key] = make_jsonable(namespace[key])
    if artifacts:
        _write_json(output_dir / "agent_artifacts.json", artifacts)

    refined_text = namespace.get("refined_text")
    if isinstance(refined_text, dict):
        refined_payload = {str(int(k)): str(v) for k, v in refined_text.items()}
        _write_json(output_dir / "refined_text.json", refined_payload)
        np.save(output_dir / "refined_text.npy", refined_payload, allow_pickle=True)


def load_agent_checkpoint(namespace: dict[str, Any], output_dir: Path) -> None:
    artifacts_path = output_dir / "agent_artifacts.json"
    if artifacts_path.exists():
        artifacts = json.loads(artifacts_path.read_text(encoding="utf-8"))
        if isinstance(artifacts, dict):
            for key in [
                "reflection_summary",
                "reflection_all",
                "reflection_all_traj",
                "llm_pred_tr0",
                "llm_pred_va_s0",
                "llm_pred_va1",
            ]:
                if key in artifacts:
                    namespace[key] = artifacts[key]

    refined_path = output_dir / "refined_text.json"
    if refined_path.exists():
        refined_payload = json.loads(refined_path.read_text(encoding="utf-8"))
        if isinstance(refined_payload, dict):
            namespace["refined_text"] = {int(k): str(v) for k, v in refined_payload.items()}

    if "reflection_summary" in namespace:
        namespace.setdefault("reflection", namespace["reflection_summary"])
        namespace.setdefault("reflection_best", namespace["reflection_summary"])

    maybe_refresh_weather_metrics(namespace)


def maybe_refresh_weather_metrics(namespace: dict[str, Any]) -> None:
    if "f1_score" not in namespace or "roc_auc_score" not in namespace:
        return

    metric_specs = [
        ("gt_train", "llm_pred_tr0", "pllm_tr0", "f1_mi_tr", "f1_ma_tr", "auc_tr"),
        ("gt_val", "llm_pred_va_s0", "pllm_va_s0", "f1_mi_va", "f1_ma_va", "auc_va"),
        ("gt_val", "llm_pred_va1", "pllm_va1", "f1_mi_va1", "f1_ma_va1", "auc_va1"),
    ]
    for gt_key, pred_key, mapped_key, f1_mi_key, f1_ma_key, auc_key in metric_specs:
        predictions = namespace.get(pred_key)
        gt_values = namespace.get(gt_key)
        if not isinstance(predictions, list) or gt_values is None:
            continue
        try:
            mapped = [weather_label_to_int(text) for text in predictions]
        except Exception:  # noqa: BLE001
            continue
        gt_array = np.array(gt_values)
        pred_array = np.array(mapped)
        namespace[mapped_key] = mapped
        namespace[f1_mi_key] = namespace["f1_score"](gt_array, pred_array, average="micro")
        namespace[f1_ma_key] = namespace["f1_score"](gt_array, pred_array, average="macro")
        namespace[auc_key] = namespace["roc_auc_score"](np.eye(2)[gt_array], np.eye(2)[pred_array])


def _indices_list(values: Any) -> list[int]:
    return [int(v) for v in values]


def weather_forecaster_system_prompt() -> str:
    return (
        "Your job is to act as a professional weather forecaster. "
        "You will be given a summary of the weather from the past 24 hours. "
        "Based on this information, your task is to predict whether it will rain in the next 24 hours."
    )


def weather_refinement_system_prompt() -> str:
    return (
        "You are an advanced refinement agent designed to enhance the quality of weather summary. "
        "You will be provided with reflective thoughts analyzed from other weather summaries, "
        "and a weather summary that requires refinement. "
        "Your task is to generate a refined weather summary, "
        "by examining how reflective thoughts applied to the current summary."
    )


def build_weather_prediction_prompt(summary: str, city: str, city_full_name: dict[str, str], window_size: int) -> str:
    user_prompt = f"Your task is to predict whether it will rain or not in {city_full_name[city]} in the next {window_size} hours. "
    user_prompt += "First, review the weather summary of the last 24 hours:\n\n"
    user_prompt += f"Summary: {summary}\n\n"
    user_prompt += "Outcome:\n\n"
    user_prompt += "Based on your understanding, "
    user_prompt += "predict the outcome of the current weather summary. "
    user_prompt += "Respond your prediction with either 'rain' or 'not rain'. "
    user_prompt += "Response should not include other terms."
    return user_prompt


def build_weather_refinement_prompt(summary: str, reflection: str, city: str, city_full_name: dict[str, str], window_size: int) -> str:
    user_prompt = "Your task is to generate a refined weather summary from the current summary, "
    user_prompt += f"to improve its predictions of whether it will rain or not in {city_full_name[city]} in the next {window_size} hours. "
    user_prompt += "First, review the following reflections that provide guidelines for refinment:\n\n"
    user_prompt += f"{reflection}\n\n"
    user_prompt += "Next, review the current weather summary that describes"
    user_prompt += "the weather situation of the last 24 hours:\n\n"
    user_prompt += f"Summary: {summary}\n\n"
    user_prompt += "Based on your understanding, "
    user_prompt += "generate a new weather summary by selecting relevant content in the current summary, "
    user_prompt += f"which provides insights crucial for understanding the weather situation in {city_full_name[city]} . "
    user_prompt += "Response should not include other terms."
    return user_prompt


def run_weather_refinement_cell(
    namespace: dict[str, Any],
    output_dir: Path,
    *,
    cell_idx: int,
    split_name: str,
    reflection_text: str,
) -> None:
    idx_map = {
        "train": "idx_train",
        "val": "idx_val",
        "test": "idx_test",
    }
    idx_values = _indices_list(namespace[idx_map[split_name]])
    refined_text = namespace.setdefault("refined_text", {})
    pending = [idx for idx in idx_values if not str(refined_text.get(idx, "")).strip()]
    print(f"[agent] cell={cell_idx} split={split_name} refinement pending={len(pending)}/{len(idx_values)}", flush=True)
    if not pending:
        persist_agent_checkpoint(namespace, output_dir)
        return

    client = namespace["client"]
    indices = namespace["indices"]
    texts = namespace["texts"]
    city = namespace["city"]
    city_full_name = namespace["city_full_name"]
    window_size = int(namespace["window_size"])
    system_prompt = weather_refinement_system_prompt()

    for pos, idx in enumerate(pending, start=1):
        summary = texts[indices[idx]]
        user_prompt = build_weather_refinement_prompt(summary, reflection_text, city, city_full_name, window_size)
        response = client.chat.completions.create(
            model="gpt-4o-2024-08-06",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=2048,
            top_p=1,
        )
        refined_text[idx] = response.choices[0].message.content.strip()
        persist_agent_checkpoint(namespace, output_dir)
        print(
            f"[agent] cell={cell_idx} split={split_name} refinement saved {pos}/{len(pending)} idx={idx}",
            flush=True,
        )

    namespace["system_prompt"] = system_prompt


def run_weather_validation_prediction_cell(
    namespace: dict[str, Any],
    output_dir: Path,
    *,
    cell_idx: int,
    refined: bool,
) -> None:
    idx_values = _indices_list(namespace["idx_val"])
    result_key = "llm_pred_va1" if refined else "llm_pred_va_s0"
    result_label = "val_refined" if refined else "val_raw"
    predictions = list(namespace.get(result_key, []))
    if len(predictions) > len(idx_values):
        predictions = predictions[: len(idx_values)]

    if refined:
        reflection_text = namespace.get("reflection") or namespace.get("reflection_summary")
        if not isinstance(reflection_text, str) or not reflection_text.strip():
            raise ValueError("Missing reflection summary required to backfill validation refined texts.")
        run_weather_refinement_cell(
            namespace,
            output_dir,
            cell_idx=17,
            split_name="val",
            reflection_text=reflection_text,
        )

    client = namespace["client"]
    indices = namespace["indices"]
    texts = namespace["texts"]
    city = namespace["city"]
    city_full_name = namespace["city_full_name"]
    window_size = int(namespace["window_size"])
    system_prompt = weather_forecaster_system_prompt()
    refined_text = namespace.get("refined_text", {})

    pending = 0
    for pos, idx in enumerate(idx_values):
        if refined:
            summary = str(refined_text.get(idx, "")).strip()
            if not summary:
                raise ValueError(f"Missing refined validation summary for idx={idx}")
        else:
            summary = texts[indices[idx]]

        existing = predictions[pos] if pos < len(predictions) else None
        if existing is not None and is_valid_weather_label(existing):
            continue

        user_prompt = build_weather_prediction_prompt(summary, city, city_full_name, window_size)
        response = client.chat.completions.create(
            model="gpt-4o-2024-08-06",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=2048,
            top_p=1,
        )
        text = response.choices[0].message.content
        if pos < len(predictions):
            predictions[pos] = text
        else:
            predictions.append(text)
        pending += 1
        namespace[result_key] = predictions
        persist_agent_checkpoint(namespace, output_dir)
        print(
            f"[agent] cell={cell_idx} {result_label} saved {pending} refreshed entries; idx={idx}",
            flush=True,
        )

    namespace[result_key] = predictions
    maybe_refresh_weather_metrics(namespace)
    if refined:
        print(namespace["f1_mi_va1"], namespace["f1_ma_va1"], namespace["auc_va1"], flush=True)
    else:
        print(namespace["f1_mi_va"], namespace["f1_ma_va"], namespace["auc_va"], flush=True)


def run_weather_test_refinement_cell(namespace: dict[str, Any], output_dir: Path, *, cell_idx: int) -> None:
    reflection_text = namespace.get("reflection_best") or namespace.get("reflection_summary")
    if not isinstance(reflection_text, str) or not reflection_text.strip():
        raise ValueError("Missing reflection summary required for test refinement.")
    run_weather_refinement_cell(
        namespace,
        output_dir,
        cell_idx=cell_idx,
        split_name="test",
        reflection_text=reflection_text,
    )


def save_outputs(namespace: dict[str, Any], output_dir: Path, api_settings: APISettings, failed_cell: int | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "status": "partial" if failed_cell is not None else "completed",
        "failed_cell": failed_cell,
        "api": {
            "api_url": api_settings.api_url,
            "model": api_settings.model,
        },
        "usage": asdict(USAGE_TOTALS),
        "metrics": {
            "train_proto_f1_micro": make_jsonable(namespace.get("f1_mi_tr")),
            "train_proto_f1_macro": make_jsonable(namespace.get("f1_ma_tr")),
            "train_proto_auc": make_jsonable(namespace.get("auc_tr")),
            "val_raw_f1_micro": make_jsonable(namespace.get("f1_mi_va")),
            "val_raw_f1_macro": make_jsonable(namespace.get("f1_ma_va")),
            "val_raw_auc": make_jsonable(namespace.get("auc_va")),
            "val_refined_f1_micro": make_jsonable(namespace.get("f1_mi_va1")),
            "val_refined_f1_macro": make_jsonable(namespace.get("f1_ma_va1")),
            "val_refined_auc": make_jsonable(namespace.get("auc_va1")),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    artifacts: dict[str, Any] = {}
    for key in [
        "reflection_summary",
        "reflection_all",
        "reflection_all_traj",
        "llm_pred_tr0",
        "llm_pred_va_s0",
        "llm_pred_va1",
    ]:
        if key in namespace:
            artifacts[key] = make_jsonable(namespace[key])
    if artifacts:
        (output_dir / "agent_artifacts.json").write_text(
            json.dumps(artifacts, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    refined_text = namespace.get("refined_text")
    if isinstance(refined_text, dict):
        (output_dir / "refined_text.json").write_text(
            json.dumps({str(k): v for k, v in refined_text.items()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        np.save(output_dir / "refined_text.npy", refined_text, allow_pickle=True)
    persist_agent_checkpoint(namespace, output_dir)


def execute_notebook(args: argparse.Namespace, api_settings: APISettings, output_dir: Path) -> None:
    ensure_notebook_inputs()
    configure_agent_progress(output_dir)
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    namespace: dict[str, Any] = {"__name__": "__main__"}
    code_cells = [idx for idx, cell in enumerate(notebook["cells"]) if cell.get("cell_type") == "code"]
    print(f"[agent] notebook={NOTEBOOK_PATH}")
    print(f"[agent] code_cells={len(code_cells)}")

    fake_module = install_fake_openai_module(api_settings)
    previous_module = sys.modules.get("openai")
    sys.modules["openai"] = fake_module

    cwd = Path.cwd()
    failed_cell: int | None = None
    resume_setup_cells = {0, 2, 3, 4, 6}
    resume_state_loaded = False
    try:
        os.chdir(DATASET_DIR)
        for cell_idx, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") != "code":
                continue
            if args.start_cell is not None and cell_idx < args.start_cell and cell_idx not in resume_setup_cells:
                print(f"[agent] skip cell={cell_idx} for resume start_cell={args.start_cell}")
                continue
            if args.stop_after_cell is not None and cell_idx > args.stop_after_cell:
                print(f"[agent] stopping after cell {args.stop_after_cell}")
                break
            source = "".join(cell.get("source", []))
            if not source.strip():
                continue
            if args.start_cell is not None and cell_idx >= args.start_cell and not resume_state_loaded:
                load_agent_checkpoint(namespace, output_dir)
                resume_state_loaded = True
            note_agent_cell_start(cell_idx)
            print(f"[agent] start cell={cell_idx}")
            try:
                if cell_idx == 17:
                    reflection_text = namespace.get("reflection") or namespace.get("reflection_summary")
                    if not isinstance(reflection_text, str) or not reflection_text.strip():
                        raise ValueError("Missing reflection summary required for validation refinement.")
                    run_weather_refinement_cell(
                        namespace,
                        output_dir,
                        cell_idx=cell_idx,
                        split_name="val",
                        reflection_text=reflection_text,
                    )
                elif cell_idx == 20:
                    run_weather_validation_prediction_cell(
                        namespace,
                        output_dir,
                        cell_idx=cell_idx,
                        refined=True,
                    )
                elif cell_idx == 23:
                    run_weather_test_refinement_cell(namespace, output_dir, cell_idx=cell_idx)
                else:
                    exec(compile(source, f"{NOTEBOOK_PATH.name}:cell_{cell_idx}", "exec"), namespace)
            except Exception as exc:  # noqa: BLE001
                failed_cell = cell_idx
                note_agent_cell_failed(cell_idx, exc)
                save_outputs(namespace, output_dir, api_settings, failed_cell=failed_cell)
                raise
            note_agent_cell_done(cell_idx)
            print(f"[agent] done cell={cell_idx}")
    finally:
        os.chdir(cwd)
        if previous_module is None:
            sys.modules.pop("openai", None)
        else:
            sys.modules["openai"] = previous_module

    save_outputs(namespace, output_dir, api_settings, failed_cell=failed_cell)


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    env = build_env(args.cuda_visible_devices)

    print(f"[config] root_dir={ROOT_DIR}")
    print(f"[config] python_bin={args.python_bin}")
    print(f"[config] cuda_visible_devices={env['CUDA_VISIBLE_DEVICES']}")
    print(f"[config] output_dir={output_dir}")
    print(f"[config] dotenv_path={args.dotenv_path}")
    if args.lm_model_path:
        print(f"[config] lm_model_path={args.lm_model_path}")
    if args.start_cell is not None:
        print(f"[config] start_cell={args.start_cell}")

    if not args.skip_embedding:
        cmd = [args.python_bin, str(GET_TEXT_EMBED_PATH), "--lm_model", args.lm_model]
        if args.lm_model_path:
            cmd.extend(["--lm_model_path", args.lm_model_path])
        run_subprocess(cmd, cwd=ROOT_DIR, env=env)

    if not args.skip_encoder:
        run_train_encoder_with_overridden_cuda(args.python_bin, env)

    if not args.skip_agent:
        api_settings = resolve_api_settings(args)
        print(f"[config] api_url={api_settings.api_url}")
        print(f"[config] model={api_settings.model}")
        execute_notebook(args, api_settings, output_dir)
        print(f"[done] usage={asdict(USAGE_TOTALS)}")

    print("[done] original weather_ny pipeline finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
