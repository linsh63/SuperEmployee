"""Pinned τ-bench 2.0 text/retail environment and native reference-agent launcher."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .common import RunStore, atomic_json, digest, file_hash
from .datasets import fetch_file


LOCK = json.loads(Path(__file__).with_name('tau-assets.json').read_text())


def fetch(data):
    import httpx
    root = Path(data) / 'tau-text-retail'
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        for entry in LOCK['files']:
            relative = Path(entry['file'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Invalid native benchmark asset path')
            fetch_file({**entry, 'file': relative.name}, root / relative.parent, client)
    atomic_json(root / 'download-manifest.json', LOCK)
    return root


def verify(data):
    root = Path(data) / 'tau-text-retail'
    for entry in LOCK['files']:
        path = root / entry['file']
        if not path.is_file() or path.stat().st_size != entry['bytes'] or file_hash(path) != entry['sha256']:
            raise ValueError('Missing/changed native benchmark data')
    return root.resolve()


def check(python, data):
    root = verify(data)
    # Separate interpreter: τ's Python/dependencies do not modify the application environment.
    script = '''
import importlib.metadata,importlib.util,json,sys
from pathlib import Path
from hashlib import sha256
root=Path(importlib.util.find_spec('tau2').origin).parent
rows=[(str(p.relative_to(root)),sha256(p.read_bytes()).hexdigest()) for p in sorted(root.rglob('*.py'))]
tree=sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
from tau2.domains.retail.environment import get_environment,get_tasks
env=get_environment()
print(json.dumps({'python':list(sys.version_info[:2]),'package_version':importlib.metadata.version('tau2'),
 'package_tree_sha256':tree,'retail_tools':len(env.get_tools()),'retail_base_tasks':len(get_tasks())}))
'''
    env = {**os.environ, 'TAU2_DATA_DIR': str(root), 'PYTHON_DOTENV_DISABLED': '1',
           'LITELLM_LOCAL_MODEL_COST_MAP': 'True'}
    # Preserve the venv executable path: resolving its symlink loses the virtual environment.
    result = subprocess.run([str(Path(python).absolute()), '-c', script], env=env,
                            capture_output=True, text=True, timeout=90)
    if result.returncode:
        raise ValueError('Native τ environment check failed; verify its isolated dependencies')
    row = json.loads(result.stdout.strip().splitlines()[-1])
    if (tuple(row['python']) not in {(3, 12), (3, 13)} or row['package_version'] != LOCK['package_version']
            or row['package_tree_sha256'] != LOCK['package_tree_sha256']):
        raise ValueError('Native τ package differs from the pinned upstream snapshot')
    return {**row, 'data': str(root), 'upstream_revision': LOCK['revision'],
            'scope': LOCK['scope'], 'superemployee_tool_agent': 'not_supported',
            'reference_tool_agent': 'ready'}


def launch(python, data, output, *, agent_model, user_model, count=2, trials=1, execute=False):
    if count < 1 or count > 50 or trials < 1:
        raise ValueError('Invalid retail frame size or number of trials')
    status = check(python, data)
    root = Path(status['data'])
    frame = json.loads((root / 'tau2/task_subsets/retail_50.json').read_text())
    command = [str(Path(python).absolute()), '-c', 'from tau2.cli import main; main()', 'run',
               '--benchmark', 'text', '--domain', 'retail', '--language', 'en',
               '--agent', 'llm_agent', '--agent-llm', agent_model, '--user-llm', user_model,
               '--num-tasks', str(count), '--num-trials', str(trials), '--max-concurrency', '1',
               '--max-steps', '100', '--max-errors', '3',
               '--save-to', str((Path(output).resolve() / 'native').resolve())]
    if not execute:
        command.append('--dry-run')
    # IDs describe the declared frame. The native planner owns actual capped task selection.
    metadata = {'ids': ['native-frame'], 'frame_digest': digest(frame), 'frame_tasks': 50,
                'requested_tasks': count, 'trials': trials, 'environment': status,
                'agent_model': agent_model, 'user_model': user_model,
                'agent': 'upstream llm_agent reference, not SuperEmployee', 'mode': 'execute' if execute else 'dry-run'}
    env = {**os.environ, 'TAU2_DATA_DIR': str(root), 'PYTHON_DOTENV_DISABLED': '1',
           'LITELLM_LOCAL_MODEL_COST_MAP': 'True'}
    output = Path(output)
    with RunStore(output, metadata):
        atomic_json(output / 'command.json', {'argv': command, 'credentials': 'inherited process environment only'})
        with (output / 'native.log').open('a') as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        atomic_json(output / 'status.json', {'exit_code': result.returncode, 'mode': metadata['mode'],
                                             'scope': metadata['agent'],
                                             'scores': 'Read native result artifacts; dry-run does not produce a score'})
    return result.returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fetch', 'check', 'run'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--python', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--agent-model', default='deepseek/deepseek-flash')
    parser.add_argument('--user-model', default='openai/gpt-4o-mini')
    parser.add_argument('--count', type=int, default=2)
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--execute', action='store_true', help='Run real models; default is native dry-run only')
    args = parser.parse_args(argv)
    try:
        if args.command == 'fetch':
            print(fetch(args.data))
        elif args.python is None:
            raise ValueError('Supply the isolated Python 3.12/3.13 interpreter')
        elif args.command == 'check':
            print(json.dumps(check(args.python, args.data), indent=2))
        elif args.output is None:
            raise ValueError('Run requires an output directory')
        else:
            return launch(args.python, args.data, args.output, agent_model=args.agent_model,
                          user_model=args.user_model, count=args.count, trials=args.trials, execute=args.execute)
        return 0
    except (ValueError, OSError, ImportError, subprocess.SubprocessError):
        print('Native τ setup/run failed; inspect the isolated environment and native.log. No score reported.')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
