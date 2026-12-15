"""Explicit opt-in to the official SDK; optional dependency and credentials stay server-side."""

from importlib.metadata import version
import os
from urllib.parse import urlsplit


def configured_memory(store):
    if os.environ.get('HARNESS_PROJECT_MEMORY_ENABLED', '0') != '1':
        return None
    from hindsight_client import Hindsight
    from .service import ProjectMemory
    from .transport import ThreadBoundHindsight
    if version('hindsight-client') != '1.3.2':
        raise ValueError('Install pinned hindsight-client==1.3.2 in the memory-enabled environment')
    endpoint = os.environ.get('HINDSIGHT_URL', 'http://127.0.0.1:8888').rstrip('/')
    url = urlsplit(endpoint)
    if (url.scheme not in {'http','https'} or not url.hostname or url.username or url.password
            or url.query or url.fragment):
        raise ValueError('Hindsight endpoint must not embed credentials')
    timeout = int(os.environ.get('HINDSIGHT_TIMEOUT', '120'))
    if not 1 <= timeout <= 600:
        raise ValueError('Invalid Hindsight timeout')
    key=os.environ.get('HINDSIGHT_API_KEY') or None
    def factory(request_timeout):
        return Hindsight(base_url=endpoint,api_key=key,timeout=request_timeout,max_attempts=1,
                         user_agent='superemployee-project-memory/0.1')
    client=ThreadBoundHindsight(lambda: factory(timeout),wait_timeout=timeout+1)
    read_client=ThreadBoundHindsight(lambda: factory(5),wait_timeout=6)
    return ProjectMemory(store, client, read_client=read_client, timeout=timeout)
