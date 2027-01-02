"""Evaluation-only, metadata-only diagnostics around the unchanged production parser."""

import json
import os
from threading import local

from harness.backend import create_app  # noqa: F401; preserve provider import order
from harness.qa.providers import ChatModel


def _usage(body):
    raw = body.get('usage') if isinstance(body, dict) else None
    if not isinstance(raw, dict):
        return None
    result = {}
    for name, alias in (('prompt_tokens', 'input_tokens'), ('completion_tokens', 'output_tokens'),
                        ('total_tokens', 'total_tokens')):
        value = raw.get(name, raw.get(alias))
        if type(value) is int and value >= 0:
            result[name] = value
    details = raw.get('completion_tokens_details', raw.get('output_tokens_details'))
    if isinstance(details, dict) and type(details.get('reasoning_tokens')) is int and details['reasoning_tokens'] >= 0:
        result['reasoning_tokens'] = details['reasoning_tokens']
    return result or None


class DiagnosticChatModel(ChatModel):
    """Observe a response without persisting text, exception messages, URLs or keys.

    Requests, retries, prompts and parsing are inherited unchanged. Failure metadata
    is stored thread-locally so concurrent window extractions cannot clobber each other.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._diag_local = local()

    def _get_failure_metadata(self):
        return getattr(self._diag_local, 'failure_metadata', {})

    def _set_failure_metadata(self, metadata):
        self._diag_local.failure_metadata = metadata

    @property
    def _benchmark_failure_metadata(self):
        return self._get_failure_metadata()

    @_benchmark_failure_metadata.setter
    def _benchmark_failure_metadata(self, metadata):
        self._set_failure_metadata(metadata)

    def complete_json(self, *args, **kwargs):
        self._set_failure_metadata({})
        try:
            return super().complete_json(*args, **kwargs)
        except Exception as error:
            meta = self._get_failure_metadata()
            if meta:
                error.benchmark_failure_metadata = meta
            raise

    def _request(self, *args, **kwargs):
        response = super()._request(*args, **kwargs)
        try:
            body = response.json()
        except (ValueError, TypeError):
            self._set_failure_metadata({'diagnostic': {'finish_reason': None,
                'classification': 'invalid_http_json', 'completion_tokens': None}})
            return response
        usage = _usage(body)
        finish, content, classification = None, None, 'invalid_response_shape'
        if isinstance(body, dict):
            if self.api_style == 'responses':
                status = body.get('status')
                if status == 'incomplete':
                    finish, classification = 'incomplete', 'truncated'
                else:
                    finish = 'completed' if status == 'completed' else 'other'
                    try:
                        content, _ = self._extract_responses_output(body)
                    except Exception:
                        pass
            else:
                choices = body.get('choices')
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    raw = choices[0].get('finish_reason')
                    finish = raw if raw in ('stop', 'length', 'content_filter', 'tool_calls', 'function_call', None) else 'other'
                    message = choices[0].get('message')
                    if isinstance(message, dict):
                        content = message.get('content')
                    if finish == 'length':
                        classification = 'truncated'
            if classification != 'truncated':
                if not isinstance(content, str) or not content.strip():
                    classification = 'empty_or_nontext_output'
                else:
                    try:
                        self._parse_json_text(content)
                        classification = 'json_object'
                    except (ValueError, TypeError):
                        classification = 'non_json'
        self._set_failure_metadata({'diagnostic': {'finish_reason': finish,
            'classification': classification, 'completion_tokens': (usage or {}).get('completion_tokens')},
            'usage': usage})
        return response


def configured_reader():
    key, name = os.environ.get('DEEPSEEK_API_KEY'), os.environ.get('DEEPSEEK_MODEL')
    return DiagnosticChatModel(os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com'), key, name) if key and name else None
