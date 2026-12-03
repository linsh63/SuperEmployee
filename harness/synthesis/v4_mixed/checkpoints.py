"""Bounded, durable checkpoints for validated synthesis and review calls."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from time import sleep

from pydantic import ValidationError

from harness.backend.store import StoreError
from harness.synthesis.pipeline import write_json

from .authoring import PROMPT_VERSION


class CallBudgetExceeded(RuntimeError):
    pass


class Checkpoints:
    def __init__(self, folder: Path, limit: int):
        self.folder = folder
        self.limit = limit
        self.calls = 0
        self.hits = 0
        self.usage = Counter()
        self.stages = Counter()
        self._lock = Lock()

    def path_for(self, chain, stage, label, model, instructions, payload, max_tokens) -> Path:
        config = [PROMPT_VERSION, stage, label, model.endpoint, model.name, instructions, payload, max_tokens]
        digest = sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return self.folder / chain / f"{label}-{digest[:20]}.json"

    @staticmethod
    def invalidate(path: Path) -> None:
        path.unlink(missing_ok=True)

    def approved_path(self, chain, stage, label, model, reviewer, instructions, payload, max_tokens) -> Path:
        config = [PROMPT_VERSION, stage, label, model.endpoint, model.name,
                  reviewer.endpoint, reviewer.name, instructions, payload, max_tokens]
        digest = sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return self.folder / chain / f"{label}-approved-{digest[:20]}.json"

    def load_approved(self, path: Path, validate):
        if not path.is_file():
            return None
        saved = json.loads(path.read_text(encoding="utf-8"))
        parsed = validate(saved["output"])
        with self._lock:
            self.hits += 2
        return parsed, saved["verdicts"]

    @staticmethod
    def save_approved(path: Path, output, verdicts) -> None:
        write_json(path, {"output": output, "verdicts": verdicts})

    def run(self, chain, stage, label, model, instructions, payload, validate, *, max_tokens, cache_if=None,
            retry_invalid_cache=False):
        path = self.path_for(chain, stage, label, model, instructions, payload, max_tokens)
        if path.is_file():
            try:
                output = validate(json.loads(path.read_text(encoding="utf-8"))["output"])
            except ValueError:
                if not retry_invalid_cache:
                    raise
                self.invalidate(path)
            else:
                with self._lock:
                    self.hits += 1
                return output

        base_payload = payload
        current_payload = payload
        for attempt in range(4):
            with self._lock:
                if self.calls >= self.limit:
                    raise CallBudgetExceeded("per-invocation model call limit reached; rerun to resume")
                self.calls += 1
                count = self.calls
                self.stages[stage] += 1
            print(f"[{chain}] {label} model call {count}/{self.limit}", flush=True)
            output = None
            try:
                output, usage = model.complete_json(stage, instructions, current_payload, max_tokens=max_tokens)
                with self._lock:
                    for token_key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        value = (usage or {}).get(token_key)
                        if isinstance(value, int) and value >= 0:
                            self.usage[token_key] += value
                parsed = validate(output)
            except (ValueError, StoreError) as error:
                retryable_store = isinstance(error, StoreError) and error.code in {
                    "invalid_model_output", "model_unavailable",
                }
                if attempt >= 3 or (isinstance(error, StoreError) and not retryable_store):
                    raise
                if isinstance(error, ValidationError):
                    reason = ", ".join(f"{entry['loc']} {entry['type']}"
                                       for entry in error.errors(include_input=False))
                elif isinstance(error, StoreError):
                    reason = str(error)
                else:
                    reason = str(error)
                print(f"[{chain}] {label} validation/provider retry ({attempt + 1}/4): {reason[:240]}", flush=True)
                if isinstance(error, StoreError) and error.code == "model_unavailable":
                    sleep(3 * (attempt + 1))
                    current_payload = base_payload
                elif isinstance(output, dict):
                    current_payload = {
                        **base_payload,
                        "previous_invalid_draft": output,
                        "repair_reason": reason[:1200],
                    }
                else:
                    current_payload = {**base_payload, "repair_reason": reason[:1200]}
                continue
            if cache_if is None or cache_if(parsed):
                write_json(path, {"output": output})
            return parsed
