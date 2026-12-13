"""SiliconFlow retrieval transports; credentials and source text never enter errors."""

from hashlib import sha256
import math
import os
from threading import Lock, local
from time import perf_counter, sleep
from urllib.parse import urlsplit

import httpx

from .providers import EmbeddingUnavailable, RerankingUnavailable


BASE_URL = 'https://api.siliconflow.cn/v1'
DIMENSIONS = {'BAAI/bge-m3': 1024, 'BAAI/bge-large-zh-v1.5': 1024,
              'BAAI/bge-large-en-v1.5': 1024}
TRANSIENT = {408, 429, 500, 502, 503, 504}


class _Transport:
    _rate_lock = Lock()
    _next_request = {}

    def __init__(self, api_key, *, base_url=BASE_URL, model, timeout=20, max_attempts=3,
                 transport=None, cache_dir=None):
        parsed = urlsplit(base_url)
        is_local = parsed.hostname in {'127.0.0.1', 'localhost', '::1'}
        if (not isinstance(api_key, str) or not api_key.strip() or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.scheme not in {'http', 'https'} or (parsed.scheme != 'https' and not is_local)):
            raise ValueError('Invalid retrieval credentials or base URL')
        if not isinstance(model, str) or not model.strip():
            raise ValueError('Retrieval model is required')
        if timeout <= 0 or not 1 <= max_attempts <= 3:
            raise ValueError('Invalid retrieval request limits')
        try:
            self.min_interval = float(os.environ.get('SILICONFLOW_MIN_INTERVAL_SECONDS', '0'))
        except ValueError:
            raise ValueError('Invalid retrieval request interval') from None
        if not math.isfinite(self.min_interval) or self.min_interval < 0:
            raise ValueError('Invalid retrieval request interval')
        self.base_url, self.model = base_url.rstrip('/'), model
        self.cache_dir = str(cache_dir or '.local/models')
        self._key = api_key.strip()
        self._rate_key = sha256((self.base_url + '\0' + model + '\0' + self._key).encode()).hexdigest()
        self.max_attempts = max_attempts
        self._state = local()
        self.last_error = None
        self.metrics = []
        self._lock = Lock()
        self._client = httpx.Client(timeout=httpx.Timeout(timeout, connect=min(timeout, 5)),
                                    transport=transport, follow_redirects=False, trust_env=True)

    @property
    def last_error(self):
        return getattr(self._state, 'last_error', None)

    @last_error.setter
    def last_error(self, value):
        self._state.last_error = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._client.close()

    def is_available(self):
        # Configuration only; upstream availability is observed on real requests.
        return not self._client.is_closed and bool(self._key)

    def _fail(self, error_type, reason):
        self.last_error = reason
        raise error_type(reason) from None

    def _pace(self):
        if not self.min_interval:
            return
        # Share pacing across clients in this process, including clients recreated for a new workspace.
        with self._rate_lock:
            delay = self._next_request.get(self._rate_key, 0) - perf_counter()
            if delay > 0:
                sleep(delay)
            self._next_request[self._rate_key] = perf_counter() + self.min_interval
            if len(self._next_request) > 256:
                oldest = min(self._next_request, key=self._next_request.get)
                self._next_request.pop(oldest)

    def _post(self, endpoint, payload, error_type):
        started = perf_counter()
        reason = 'retrieval_unavailable'
        for attempt in range(1, self.max_attempts + 1):
            delay = min(2 ** (attempt - 1), 4)
            try:
                self._pace()
                response = self._client.post(self.base_url + endpoint,
                    headers={'Authorization': 'Bearer ' + self._key}, json=payload)
                if response.status_code >= 300:
                    reason = 'siliconflow_http_' + str(response.status_code)
                    if response.status_code not in TRANSIENT or attempt == self.max_attempts:
                        self._fail(error_type, reason)
                    after = response.headers.get('Retry-After', '')
                    if after in {'0', '1', '2', '3', '4', '5'}:
                        delay = int(after)
                else:
                    try:
                        body = response.json()
                    except (ValueError, UnicodeError):
                        self._fail(error_type, 'siliconflow_invalid_json')
                    if not isinstance(body, dict):
                        self._fail(error_type, 'siliconflow_invalid_envelope')
                    self.metrics.append({'seconds': round(perf_counter() - started, 6),
                                         'attempts': attempt, 'status': 'success',
                                         'items': len(payload.get('input', payload.get('documents', [])))})
                    del self.metrics[:-256]
                    self.last_error = None
                    return body
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
                reason = 'siliconflow_transport_unavailable'
                if attempt == self.max_attempts:
                    self._fail(error_type, reason)
            except httpx.HTTPError:
                self._fail(error_type, 'siliconflow_transport_unavailable')
            sleep(delay)
        self._fail(error_type, reason)

    def _text(self, values, error_type):
        if not all(isinstance(value, str) and value.strip() for value in values):
            self._fail(error_type, 'siliconflow_invalid_text')


class SiliconFlowEmbedding(_Transport):
    provider = 'siliconflow'

    def __init__(self, api_key, *, model='BAAI/bge-m3', expected_dimensions=None,
                 batch_size=32, **kwargs):
        super().__init__(api_key, model=model, **kwargs)
        self.dimensions = expected_dimensions if expected_dimensions is not None else DIMENSIONS.get(model)
        if type(self.dimensions) is not int or self.dimensions < 1 or not 1 <= batch_size <= 128:
            self.close()
            raise ValueError('Unknown embedding dimensions or invalid batch size')
        self.batch_size = batch_size
        identity = f'{self.base_url}\0{model}\0{self.dimensions}\0float-v1'
        self.name = f'siliconflow:{model}:{sha256(identity.encode()).hexdigest()[:16]}'

    def embed(self, texts):
        texts = list(texts)
        if not texts:
            return []
        self._text(texts, EmbeddingUnavailable)
        output = []
        with self._lock:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                body = self._post('/embeddings', {'model': self.model, 'input': batch,
                                   'encoding_format': 'float'}, EmbeddingUnavailable)
                if body.get('model', self.model) != self.model:
                    self._fail(EmbeddingUnavailable, 'siliconflow_embedding_model_mismatch')
                data = body.get('data')
                if not isinstance(data, list) or len(data) != len(batch):
                    self._fail(EmbeddingUnavailable, 'siliconflow_embedding_count_mismatch')
                vectors = [None] * len(batch)
                for item in data:
                    index = item.get('index') if isinstance(item, dict) else None
                    vector = item.get('embedding') if isinstance(item, dict) else None
                    if (type(index) is not int or not 0 <= index < len(batch) or vectors[index] is not None
                            or not isinstance(vector, list) or len(vector) != self.dimensions
                            or not all(type(v) in {int, float} and math.isfinite(v) for v in vector)
                            or not any(vector)):
                        self._fail(EmbeddingUnavailable, 'siliconflow_invalid_embedding')
                    vectors[index] = [float(v) for v in vector]
                if any(vector is None for vector in vectors):
                    self._fail(EmbeddingUnavailable, 'siliconflow_missing_embedding')
                output.extend(vectors)
        return output


class SiliconFlowReranker(_Transport):
    provider = 'siliconflow'
    score_kind = 'probability'
    device = 'api'

    def __init__(self, api_key, *, model='BAAI/bge-reranker-v2-m3', **kwargs):
        super().__init__(api_key, model=model, **kwargs)
        self.name = 'siliconflow:' + model

    def rerank(self, query, documents):
        documents = list(documents)
        if not documents:
            return []
        self._text([query, *documents], RerankingUnavailable)
        with self._lock:
            body = self._post('/rerank', {'model': self.model, 'query': query,
                'documents': documents, 'top_n': len(documents), 'return_documents': False}, RerankingUnavailable)
            results = body.get('results')
            if not isinstance(results, list) or len(results) != len(documents):
                self._fail(RerankingUnavailable, 'siliconflow_rerank_count_mismatch')
            scores = [None] * len(documents)
            for item in results:
                index = item.get('index') if isinstance(item, dict) else None
                score = item.get('relevance_score') if isinstance(item, dict) else None
                if (type(index) is not int or not 0 <= index < len(documents) or scores[index] is not None
                        or type(score) not in {float, int} or not math.isfinite(score) or not 0 <= score <= 1):
                    self._fail(RerankingUnavailable, 'siliconflow_invalid_rerank_score')
                scores[index] = float(score)
            return scores
