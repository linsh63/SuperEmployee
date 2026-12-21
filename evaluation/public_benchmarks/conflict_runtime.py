"""Execution guards for the frozen K0 baseline; no changes to retrieval or prompts."""


def failure_metadata(error):
    """Persist only a safe status/retry classification, never exception text or URLs."""
    import httpx
    metadata = getattr(error, 'benchmark_failure_metadata', {})
    current = error
    for _ in range(4):
        if isinstance(current, httpx.HTTPStatusError):
            status = current.response.status_code
            return {**metadata, 'http_status': status, 'transient': status in {408, 429, 500, 502, 503, 504}}
        if isinstance(current, (TimeoutError, httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)):
            return {**metadata, 'transient': True}
        current = getattr(current, '__cause__', None)
        if current is None: break
    return {**metadata, 'transient': False}


class RequireCuda:
    """Fail before the Reader if an existing provider falls back to CPU."""

    require_cuda = True

    def __init__(self, provider):
        self.provider = provider

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def _check(self):
        if self.provider.device != 'cuda':
            raise RuntimeError('K0 requires actual CUDA inference; CPU fallback forbidden')

    def embed(self, texts):
        result = self.provider.embed(texts)
        self._check()
        return result

    def rerank(self, question, texts):
        result = list(self.provider.rerank(question, texts))
        self._check()
        return result


def local_cuda_providers(cache):
    """Warm up both real providers with local synthetic text; never call an LLM.

    This also establishes an actual embedding device on vector-cache-only resumes.
    Process LD_LIBRARY_PATH/CUDA_VISIBLE_DEVICES must be set before Python starts.
    """
    from harness.backend import create_app  # noqa: F401
    from harness.qa.providers import LocalEnglishBGE, LocalReranker
    embedding, reranker = RequireCuda(LocalEnglishBGE(cache)), RequireCuda(LocalReranker(cache))
    embedding.embed(['CUDA execution check.'])
    reranker.rerank('CUDA check', ['Local CUDA execution check.'])
    return embedding, reranker
