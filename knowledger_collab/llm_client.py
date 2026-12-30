"""Zero-dependency OpenAI-compatible JSON LLM client for the PPT Author agent."""

from __future__ import annotations

import json
import os
import re
from typing import Any
import urllib.error
import urllib.request


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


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
    """Minimal Chat Completions client supporting DeepSeek and OpenAI-compatible endpoints."""

    def __init__(self, base_url: str, api_key: str, model: str, *, timeout: float = 90.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = float(timeout)

    def complete_json(
        self,
        system_prompt: str,
        user_payload: dict[str, Any],
        *,
        max_tokens: int = 3200,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else (
                f"{self.base_url}/chat/completions"
                if self.base_url.endswith("/v1")
                else f"{self.base_url}/v1/chat/completions"
            )
        )
        body = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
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
            raise RuntimeError(f"LLM HTTP {exc.code}: {err_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM network error: {exc.reason}") from exc

        choices = parsed.get("choices") or []
        if not choices:
            raise ValueError("LLM returned empty choices")
        content = ((choices[0].get("message") or {}).get("content")) or ""
        return _extract_json_object(content)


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
