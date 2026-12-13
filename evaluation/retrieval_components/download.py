"""Download a pinned public benchmark with upstream content checks, without credentials."""
import argparse
from hashlib import file_digest
from pathlib import Path

import httpx

from .protocol import atomic_json

REVISION = 'a34fe6bc0dff185af1228e49a0f6fb1de1565627'
FILES = {
    'corpus': ('corpus', '7cb0589caa94fd106ed188e1b41164013e4992cd30119a7ec21a6cf03924d894'),
    'queries': ('queries', '6ebc9e8299c289a66ab993d6e7f52196bc6fd8ef4886a52e95c9a9858299e260'),
    'qrels': ('data', 'cebf4ef515cd6231b86b085d7b008bff53392172cdd7aacc987665ddf4c104fb'),
    'candidates': ('top_ranked', '9564bb031c4a90beea0e2a9bd2f141427b454aa84aa97da5bde8e0a8ed9b8d4d'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    entries = []
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for name, (folder, expected) in FILES.items():
            path = args.data / ('t2-' + name + '.parquet')
            url = f'https://huggingface.co/datasets/mteb/T2Reranking/resolve/{REVISION}/{folder}/dev-00000-of-00001.parquet'
            valid = path.exists() and file_digest(path.open('rb'), 'sha256').hexdigest() == expected
            if not valid:
                temporary = path.with_suffix('.part')
                with client.stream('GET', url) as response, temporary.open('wb') as stream:
                    response.raise_for_status()
                    for block in response.iter_bytes():
                        stream.write(block)
                if file_digest(temporary.open('rb'), 'sha256').hexdigest() != expected:
                    raise ValueError('Incomplete benchmark download; retry: ' + name)
                temporary.replace(path)
            entries.append({'file': path.name, 'url': url, 'bytes': path.stat().st_size, 'sha256': expected})
    atomic_json(args.data / 'download-manifest.json', {'dataset': 'mteb/T2Reranking',
                'revision': REVISION, 'split': 'dev', 'files': entries})


if __name__ == '__main__':
    main()
