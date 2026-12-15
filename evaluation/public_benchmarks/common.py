"""Small shared invariants for reproducible, resumable public experiments."""

from contextlib import AbstractContextManager
import fcntl
from hashlib import file_digest, sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile


PROTOCOL = 'public-benchmarks-v1'
SEED = 'superemployee-public-v1'


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def freeze(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError('Frozen plan/configuration changed; use a new output directory')
    else:
        atomic_json(path, value)


def select_ids(ids, *, count=None, partition='all', seed=SEED):
    ids = list(ids)
    if not ids or len(set(ids)) != len(ids) or not all(isinstance(x, str) and x for x in ids):
        raise ValueError('Empty, duplicate or invalid task IDs')
    if partition not in {'all', 'dev', 'holdout'}:
        raise ValueError('Unknown partition')
    ordered = sorted(ids, key=lambda x: digest([seed, x]))
    boundary = len(ordered) // 2
    pool = ordered if partition == 'all' else ordered[:boundary] if partition == 'dev' else ordered[boundary:]
    if count is not None:
        if isinstance(count, bool) or not 1 <= count <= len(pool):
            raise ValueError('Invalid sample size')
        pool = pool[:count]
    if not pool:
        raise ValueError('Empty partition')
    return pool


def implementation_fingerprint():
    root = Path(__file__).resolve().parents[2]
    files = sorted(Path(__file__).parent.glob('*.py'))
    files += [root / 'harness/qa/providers.py', root / 'harness/qa/chunking.py']
    return digest([(str(p.relative_to(root)), file_hash(p)) for p in files])


def environment():
    versions = {}
    for name in ('numpy', 'pyarrow', 'pytrec-eval-terrier', 'fastembed', 'onnxruntime-gpu', 'httpx'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'python': platform.python_version(), 'packages': versions,
            'implementation_sha256': implementation_fingerprint()}


class RunStore(AbstractContextManager):
    """Exclusive writer, frozen metadata, atomic per-case checkpoints and preserved retries."""

    def __init__(self, path, metadata):
        self.path, self.metadata = Path(path), metadata
        self.ids = set(metadata['ids'])
        if len(self.ids) != len(metadata['ids']) or not self.ids:
            raise ValueError('Invalid run task IDs')
        self.lock = None

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=True)
        self.lock = (self.path / '.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            freeze(self.path / 'run.json', self.metadata)
            (self.path / 'checkpoints').mkdir(exist_ok=True)
        except BaseException:
            self.lock.close()
            self.lock = None
            raise
        return self

    def __exit__(self, *args):
        if self.lock is not None:
            self.lock.close()
            self.lock = None

    def _file(self, key):
        if key not in self.ids:
            raise ValueError('Checkpoint ID outside frozen plan')
        return self.path / 'checkpoints' / (digest(key) + '.json')

    def load(self, key):
        path = self._file(key)
        return json.loads(path.read_text()) if path.exists() else None

    def save(self, key, value):
        path = self._file(key)
        if value.get('status') not in {'completed', 'failed'}:
            raise ValueError('Unknown checkpoint status')
        if path.exists():
            previous = json.loads(path.read_text())
            history = self.path / 'attempts' / digest(key)
            history.mkdir(parents=True, exist_ok=True)
            atomic_json(history / (str(len(list(history.glob('*.json')))) + '.json'), previous)
        atomic_json(path, value)
