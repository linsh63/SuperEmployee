"""Zero-dependency OpenAI-compatible JSON LLM client for the PPT Author agent."""

from __future__ import annotations

import json
import os
import re
from time import sleep
from typing import Any
import urllib.error
import urllib.parse
import urllib.request


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)
_DEEPSEEK_DISABLE_THINKING_MODELS = frozenset({"deepseek-flash", "deepseek-v4-pro"})


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        raise ValueError("Empty LLM response")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    m = _FENCE_RE.search(text)
    if m:
        obj = json.loads(m.group(1))
        if isinstance(obj, dict):
            return obj
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(text[start:end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("LLM response did not contain a valid JSON object")


class OpenAICompatLLMClient:
    """Minimal Chat Completions client supporting DeepSeek (incl. deepseek-flash) & OpenAI endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 90.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))

    def _endpoint_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/chat/completions"

    def _build_request_body(
        self,
        system_prompt: str,
        user_payload: dict[str, Any],
        *,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        }
        host = (urllib.parse.urlparse(self._endpoint_url()).hostname or "").lower()
        if host == "api.deepseek.com" and self.model.strip().lower() in _DEEPSEEK_DISABLE_THINKING_MODELS:
            body["thinking"] = {"type": "disabled"}
        return body

    def complete_json(
        self,
        system_prompt: str,
        user_payload: dict[str, Any],
        *,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        endpoint = self._endpoint_url()
        body = self._build_request_body(
            system_prompt, user_payload, max_tokens=max_tokens, temperature=temperature
        )
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                sleep(min(2.0, 0.6 * attempt))
            req = urllib.request.Request(
                endpoint,
                data=encoded,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
                last_err = RuntimeError(f"LLM HTTP {exc.code}: {err_body}")
                if exc.code in (429, 500, 502, 503, 504):
                    continue
                raise last_err from exc
            except urllib.error.URLError as exc:
                last_err = RuntimeError(f"LLM network error: {exc.reason}")
                continue

            choices = parsed.get("choices") or []
            if not choices:
                last_err = ValueError("LLM returned empty choices")
                continue
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            try:
                return _extract_json_object(content)
            except ValueError as exc:
                last_err = exc
                continue

        assert last_err is not None
        raise last_err


def configured_collab_llm(*, model_override: str | None = None) -> OpenAICompatLLMClient | None:
    """Resolve OpenAI-compatible LLM credentials from existing shell environment variables."""
    ds_key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if ds_key:
        model = (model_override or os.environ.get("DEEPSEEK_MODEL") or "deepseek-chat").strip()
        base = (os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip()
        return OpenAICompatLLMClient(base, ds_key, model)
    oa_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if oa_key:
        model = (model_override or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini").strip()
        base = (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip()
        return OpenAICompatLLMClient(base, oa_key, model)
    return None
