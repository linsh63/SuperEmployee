"""Fetch immutable public assets with upstream SHA256 and byte-length validation."""

from pathlib import Path, PurePosixPath
import json

from .common import atomic_json, file_hash


SOURCES = json.loads(Path(__file__).with_name('sources.json').read_text())


def fetch_file(entry, folder, client):
    folder = Path(folder)
    name = entry['file']
    if PurePosixPath(name).name != name or name in {'', '.', '..'}:
        raise ValueError('Unsafe asset filename')
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    def valid(p):
        return p.is_file() and p.stat().st_size == entry['bytes'] and file_hash(p) == entry['sha256']
    if valid(path):
        return path
    url = entry.get('url') or (f"https://huggingface.co/datasets/{entry['repo']}/resolve/"
                               f"{entry['revision']}/{entry['remote']}")
    temporary = folder / (name + '.part')
    try:
        with client.stream('GET', url) as response, temporary.open('wb') as stream:
            response.raise_for_status()
            size = 0
            for block in response.iter_bytes():
                size += len(block)
                if size > entry['bytes']:
                    raise ValueError('Asset exceeds pinned size')
                stream.write(block)
        if not valid(temporary):
            raise ValueError('Dataset checksum/length mismatch: ' + name)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def fetch(benchmark, root):
    import httpx
    spec = SOURCES[benchmark]
    folder = Path(root) / benchmark
    with httpx.Client(timeout=httpx.Timeout(120, connect=20), follow_redirects=True) as client:
        for entry in spec['files']:
            fetch_file(entry, folder, client)
            print('verified ' + benchmark + '/' + entry['file'], flush=True)
    atomic_json(folder / 'download-manifest.json', {'benchmark': benchmark, **spec})
    return folder


def verify(benchmark, root):
    folder = Path(root) / benchmark
    spec = SOURCES[benchmark]
    manifest = json.loads((folder / 'download-manifest.json').read_text())
    if manifest != {'benchmark': benchmark, **spec}:
        raise ValueError('Download manifest differs from pinned source lock')
    for entry in spec['files']:
        path = folder / entry['file']
        if path.stat().st_size != entry['bytes'] or file_hash(path) != entry['sha256']:
            raise ValueError('Dataset checksum mismatch: ' + entry['file'])
    return folder, manifest
