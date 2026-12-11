from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from .evidence_schema import (
        SCHEMA_VERSION,
        features_for_dataset,
        sample_id_for,
        supports_for_dataset,
        task_name_for,
        validate_state_payload,
    )
except ImportError:
    from evidence_schema import (
        SCHEMA_VERSION,
        features_for_dataset,
        sample_id_for,
        supports_for_dataset,
        task_name_for,
        validate_state_payload,
    )


DEFAULT_SYSTEM_PROMPT = (
    "You are a strict evidence-state generator for time-series or news-to-time-series tasks. "
    "Return only one JSON object. Do not add markdown fences, explanation, or extra text."
)


def load_env_file(path: Path, override: bool = False, *, target=None) -> bool:
    """
    Load KEY=VALUE pairs from a dotenv-style file.

    The parser is intentionally small and dependency-free. It supports the common
    format used for local experiment configs.
    """
    if not path.exists() or not path.is_file():
        return False

    target = os.environ if target is None else target
    loaded = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        if not override and key in target:
            continue

        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]

        target[key] = value
        loaded = True
    return loaded


def load_env_files(paths: list[Path], override: bool = False) -> list[Path]:
    loaded_paths: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.expanduser()
        try:
            resolved = resolved.resolve()
        except OSError:
            resolved = resolved.absolute()
        if resolved in seen:
            continue
        seen.add(resolved)
        if load_env_file(resolved, override=override):
            loaded_paths.append(resolved)
    return loaded_paths


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = _strip_code_fences(text)
    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        payload = json.loads(cleaned[start : end + 1])
        if isinstance(payload, dict):
            return payload

    raise ValueError(f"Could not parse a JSON object from model output: {text[:500]!r}")


class OpenAICompatibleLLMClient:
    """
    Minimal OpenAI-compatible chat-completions client.

    The client is intentionally lightweight so experiments can point at any
    compatible endpoint without pulling in extra dependencies.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        top_p: float = 1.0,
        extra_headers: dict[str, str] | None = None,
        extra_payload: dict[str, Any] | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.getenv(api_key_env)
        if not self.api_key:
            raise ValueError(
                f"Missing API key. Set {api_key_env} or pass api_key explicitly."
            )
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.extra_headers = extra_headers or {}
        self.extra_payload = extra_payload or {}

    def _chat_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def chat(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if seed is not None:
            payload["seed"] = seed
        payload.update(self.extra_payload)

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self.extra_headers)
        request = urllib.request.Request(
            self._chat_url(),
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise RuntimeError(
                f"LLM request failed with HTTP {exc.code}: {error_body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

        return json.loads(raw)

    def chat_content(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> str:
        response = self.chat(messages, response_format=response_format, seed=seed)
        choices = response.get("choices", [])
        if not choices:
            raise ValueError(f"Empty response choices: {response}")
        message = choices[0].get("message", {})
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError(f"Missing textual content in response: {response}")
        return content

    def chat_json(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        content = self.chat_content(messages, response_format=response_format, seed=seed)
        return _extract_json_object(content)


def build_evidence_messages(
    dataset: str,
    sample_id: str,
    context_text: str,
    top_k: int,
    task: str | None = None,
    extra_context: str | None = None,
) -> list[dict[str, str]]:
    task_name = task or task_name_for(dataset)
    feature_list = ", ".join(features_for_dataset(dataset))
    support_list = ", ".join(sorted(supports_for_dataset(dataset)))
    user_lines = [
        f"dataset: {dataset}",
        f"task: {task_name}",
        f"sample_id: {sample_id}",
        f"top_k: {top_k}",
        f"allowed_features: {feature_list}",
        f"allowed_supports: {support_list}",
        "schema:",
        "{",
        f'  "schema_version": "{SCHEMA_VERSION}",',
        '  "dataset": "<dataset>",',
        '  "sample_id": "<sample_id>",',
        '  "task": "<task>",',
        '  "evidence": [',
        "    {",
        '      "feature": "<one allowed feature>",',
        '      "time_span": "t-23:t0",',
        '      "level": "low|mid|high",',
        '      "trend": "rising|falling|stable",',
        '      "start": 0.0,',
        '      "end": 0.0,',
        '      "mean": 0.0,',
        '      "delta": 0.0,',
        '      "support": "one allowed support",',
        '      "strength": "low|medium|high",',
        '      "score": 0.0',
        "    }",
        "  ],",
        '  "counter_evidence": [],',
        '  "uncertainty": "low|medium|high"',
        "}",
        "",
        "requirements:",
        f"- return exactly {top_k} evidence items",
        "- use only the allowed feature and support values",
        "- keep numeric fields numeric, not strings",
        "- make evidence temporally grounded and specific",
        "- keep counter_evidence as an empty list unless you are confident it helps",
        "",
        "context:",
        context_text.strip(),
    ]
    if extra_context:
        user_lines.extend(["", "extra_context:", extra_context.strip()])
    return [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(user_lines)},
    ]


def fill_deterministic_fields(dataset: str, sample_id: str, state: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(state)
    normalized["schema_version"] = SCHEMA_VERSION
    normalized["dataset"] = dataset
    normalized["sample_id"] = sample_id
    normalized["task"] = task_name_for(dataset)
    normalized.setdefault("counter_evidence", [])
    normalized.setdefault("uncertainty", "medium")
    return normalized


def generate_structured_evidence_state(
    client: OpenAICompatibleLLMClient,
    dataset: str,
    sample_id: str,
    context_text: str,
    top_k: int,
    task: str | None = None,
    extra_context: str | None = None,
    retries: int = 2,
    seed: int | None = None,
) -> dict[str, Any]:
    messages = build_evidence_messages(
        dataset=dataset,
        sample_id=sample_id,
        context_text=context_text,
        top_k=top_k,
        task=task,
        extra_context=extra_context,
    )

    last_text = ""
    last_errors: list[str] = []
    for attempt in range(retries + 1):
        if attempt == 0:
            response_format = {"type": "json_object"}
        else:
            repair_prompt = [
                {
                    "role": "system",
                    "content": (
                        "Fix the previous output so it becomes a valid evidence-state JSON object. "
                        "Return only JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Previous output:\n"
                        f"{last_text}\n\n"
                        "Validation errors:\n"
                        + "\n".join(last_errors)
                    ),
                },
            ]
            response_format = {"type": "json_object"}
            messages = repair_prompt

        raw_state = client.chat_json(messages, response_format=response_format, seed=seed)
        normalized = fill_deterministic_fields(dataset, sample_id, raw_state)
        errors = validate_state_payload(dataset, normalized, expected_top_k=top_k)
        if not errors:
            return normalized

        last_text = json.dumps(raw_state, ensure_ascii=False, indent=2)
        last_errors = errors

    raise ValueError(
        "Failed to generate a valid evidence state after retries.\n"
        f"errors: {last_errors}\n"
        f"last_output: {last_text}"
    )


def sample_id_from_record(dataset: str, record: dict[str, Any]) -> str:
    if "sample_id" in record and record["sample_id"]:
        return str(record["sample_id"])
    if "sample_key" in record and record["sample_key"] is not None:
        return sample_id_for(dataset, int(record["sample_key"]))
    raise ValueError("Each record must contain either sample_id or sample_key.")
