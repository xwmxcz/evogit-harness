"""Zero-dependency OpenAI/ModelScope-compatible LLM client and resilient JSON parser."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class LLMResponse:
    """Standardized response envelope returned by any LLMBackend."""

    content: str
    latency_ms: float = 0.0
    tokens_used: int = 0
    model_name: str = "unknown"
    raw: dict[str, Any] = field(default_factory=dict)


class LLMBackend(Protocol):
    """Protocol implemented by live API clients and offline test simulators."""

    model_name: str

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse: ...


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any]:
    """Resiliently parse a JSON object from small/medium/large model output."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty LLM output when expecting JSON object.")

    # 1. Direct parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fence extraction
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        candidate = fence_match.group(1)
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # 3. Balanced brace scan for outputs wrapped in natural-language thoughts
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = cleaned[start : idx + 1]
                        # Tolerate trailing commas produced by smaller models
                        repaired = re.sub(r",\s*([}\]])", r"\1", snippet)
                        try:
                            parsed = json.loads(repaired)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break
        start = cleaned.find("{", start + 1)

    raise ValueError(f"Could not extract valid JSON object from output: {cleaned[:200]}")


class OpenAICompatibleClient:
    """Zero-dependency HTTP client compatible with ModelScope, vLLM, SGLang, and OpenAI."""

    def __init__(
        self,
        model_name: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self.model_name = model_name or os.environ.get(
            "EVOGIT_MODEL", "Qwen/Qwen4-35B-A3B"
        )
        base = api_base or os.environ.get(
            "EVOGIT_API_BASE", "https://api-inference.modelscope.cn/v1"
        )
        self.api_base = base.rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("EVOGIT_API_KEY")
            or os.environ.get("MODELSCOPE_API_TOKEN")
            or ""
        )
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError(
                "EVOGIT_API_KEY is not set. Provide an API key for ModelScope / "
                "OpenAI-compatible inference, or run with --provider simulated."
            )

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if "modelscope.cn" in self.api_base:
            payload["enable_thinking"] = False

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "EvoGit-Harness/0.1.0",
        }
        url = f"{self.api_base}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw_bytes = resp.read()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                data = json.loads(raw_bytes.decode("utf-8"))
                choice = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {}).get("total_tokens", 0)
                return LLMResponse(
                    content=choice or "",
                    latency_ms=elapsed_ms,
                    tokens_used=int(usage),
                    model_name=self.model_name,
                    raw=data,
                )
            except (urllib.error.URLError, urllib.error.HTTPError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                # Fallback if endpoint rejects response_format=json_object
                if json_mode and isinstance(exc, urllib.error.HTTPError) and exc.code == 400:
                    payload.pop("response_format", None)
                    body = json.dumps(payload).encode("utf-8")
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))

        raise RuntimeError(f"LLM completion failed after retries: {last_err}")
