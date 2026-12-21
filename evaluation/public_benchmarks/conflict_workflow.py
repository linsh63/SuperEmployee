"""K0-2 controlled launcher: local CUDA check -> smoke gate -> core runs -> offline report."""

import argparse
import fcntl
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from .common import atomic_json, digest, freeze


ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path('/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python')
CACHE = Path('/media/data2/linsih/compose_ref/rag/m2-runtime/models')
LIBRARIES = Path('/media/data10/linsih/miniconda3/envs/mars-infer/lib/python3.11/site-packages/nvidia')
PROXY = Path('/media/data10/linsih/clash/terminal-cn2/env.sh')
VARIABLES = tuple(prefix + name for prefix in ('DEEPSEEK_', 'JUDGE_') for name in ('BASE_URL', 'MODEL', 'API_KEY'))


def check_credentials(env):
    missing = []
    for key in VARIABLES:
        value = env.get(key, '').strip()
        print(key + ': ' + (value if key.endswith('_MODEL') and value else str(bool(value))), flush=True)
        if not value:
            missing.append(key)
    return missing


def gpu_inventory():
    r = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True, check=True)
    return [{'index': int(parts[0]), 'free_mib': int(parts[1])}
            for line in r.stdout.splitlines() if (parts := line.split(',')) and len(parts) == 2]


def gpu_environment(parent, *, gpu=None, libraries=LIBRARIES):
    env = dict(parent)
    available = [r for r in gpu_inventory() if r['free_mib'] >= 8192]
    if gpu is not None:
        available = [r for r in available if r['index'] == gpu]
    if not available:
        raise ValueError('No selected GPU has at least 8 GiB free memory')
    selected = next((r for r in available if r['index'] == 6), max(available, key=lambda r: r['free_mib']))
    paths = sorted(str(p) for p in Path(libraries).glob('*/lib') if p.is_dir())
    if not paths:
        raise ValueError('CUDA shared-library directories are missing')
    env['CUDA_VISIBLE_DEVICES'] = str(selected['index'])
    env['LD_LIBRARY_PATH'] = ':'.join(paths + ([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else []))
    deps = [ROOT, ROOT/'.local/rerank-perf/ort-cuda12', ROOT/'.local/t2-interpretation-20261214/deps',
            ROOT/'.local/retrieval-components-20261213/eval-deps', ROOT/'.local/memory-upgrade-20261215/sdk-deps']
    env['PYTHONPATH'] = ':'.join(map(str, deps)) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env.update(HARNESS_EMBEDDING_DEVICE='cuda', HARNESS_RERANK_DEVICE='cuda',
               HARNESS_EMBEDDING_CACHE=str(CACHE), HARNESS_RERANK_CACHE=str(CACHE))
    return env


def _proxy_environment(env):
    # Capture environment only in memory; never print it or persist credentials.
    result = subprocess.run(['bash', '-c', 'source "$1" >/dev/null 2>&1 && env -0', 'k0-proxy', str(PROXY)],
                            env=env, capture_output=True, check=True)
    return dict(part.decode().split('=', 1) for part in result.stdout.split(b'\0') if b'=' in part)


def validate_run(output, benchmark, expected, *, complete=True):
    output = Path(output)
    plan = json.loads((output/'plan.json').read_text())
    summary = json.loads((output/'summary.json').read_text())
    if plan['benchmark'] != benchmark or len(plan['ids']) != expected or summary['planned'] != expected:
        raise ValueError('Unexpected frozen sample count/benchmark')
    devices, rerank = set(), set()
    for key in {c['context_sha256'] for c in plan['contexts']}:
        stats = json.loads((output/'indexes'/key/'index.json').read_text())
        devices.add(stats.get('embedding_device'))
        if stats.get('embedding_device') != 'cuda':
            raise ValueError('Embedding CUDA gate failed')
    for key in plan['ids']:
        path = output/'predictions/checkpoints'/(digest(key)+'.json')
        row = json.loads(path.read_text()) if path.exists() else {}
        if row.get('status') != 'completed':
            if row.get('status') == 'failed' and row.get('llm_called') is False:
                raise ValueError('Embedding/retrieval failed before Reader; further paid stages blocked')
            if complete:
                raise ValueError('Missing/failed Reader checkpoint')
            continue
        device = row.get('retrieval', {}).get('rerank_device')
        rerank.add(device)
        if device != 'cuda':
            raise ValueError('Reranker CUDA gate failed')
    if complete and any(summary.get(k, 0) for k in ('failed', 'missing', 'judge_errors')):
        raise ValueError('Smoke error/missing count is nonzero')
    if benchmark == 'stale' and complete:
        if summary.get('judged') != expected or summary.get('judged_scenarios') != expected // 3:
            raise ValueError('Incomplete STALE judgments')
        for scene in plan['contexts']:
            row = json.loads((output/'judgments/checkpoints'/(digest(scene['id'])+'.json')).read_text())
            if (row.get('status') != 'completed' or set(row.get('verdicts', {})) != {'SR', 'PR', 'IPA'}
                    or any(type(v) is not bool for v in row['verdicts'].values())):
                raise ValueError('Invalid STALE judgment coverage')
    return {'planned': expected, 'embedding_devices': sorted(devices), 'rerank_devices': sorted(rerank),
            'failed': summary['failed'], 'missing': summary['missing'], 'judge_errors': summary['judge_errors']}


def retry_count(output, command):
    folder = Path(output)/('predictions' if command == 'run' else 'judgments')
    manifest = json.loads((folder/'run.json').read_text())
    count = 0
    for key in manifest['ids']:
        if command == 'score' and (Path(output)/'plan.json').exists():
            question_files = [Path(output)/'predictions/checkpoints'/(digest(key+'-dim'+str(i))+'.json')
                              for i in (1, 2, 3)]
            if any(not p.exists() or json.loads(p.read_text()).get('status') != 'completed' for p in question_files):
                continue  # Reader failures cannot consume a Judge retry budget.
        path = folder/'checkpoints'/(digest(key)+'.json')
        if not path.exists() or json.loads(path.read_text()).get('status') != 'completed':
            count += 1
    return count


def reserve_retry(state, stage, path):
    if stage in state.setdefault('retry_used', []):
        raise ValueError('This stage already used its one permitted retry')
    state['retry_used'].append(stage)
    atomic_json(path, state)  # reserve before starting; a crash cannot silently buy another retry


def _transient_only(output, command):
    folder = Path(output)/('predictions' if command == 'run' else 'judgments')
    failed = [json.loads(p.read_text()) for p in (folder/'checkpoints').glob('*.json')]
    failed = [r for r in failed if r.get('status') == 'failed']
    return bool(failed) and all(r.get('llm_called') and r.get('transient') is True for r in failed)


def _invoke(arguments, env, log):
    with Path(log).open('a') as stream:
        return subprocess.run([str(PYTHON), '-B', '-m', 'evaluation.public_benchmarks.conflicts', *arguments],
                              cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode


def _stage(name, benchmark, command, budget, selectors, *, env, output, work, state, resume):
    began = perf_counter()
    arguments = [command, benchmark, '--output', str(output), '--max-calls', str(budget), '--timeout', '90']
    if command == 'run':
        arguments += ['--require-cuda', *selectors]
        if benchmark == 'stale':
            arguments += ['--max-output-tokens', '1536']
    folder = output/('predictions' if command == 'run' else 'judgments')
    if (folder/'run.json').exists() and resume:
        arguments += ['--resume']
    print('Starting ' + name + '; logical call cap=' + str(budget), flush=True)
    code = _invoke(arguments, env, work/(name+'.log'))
    if code and (folder/'run.json').exists() and _transient_only(output, command):
        remaining = retry_count(output, command)
        if remaining and name not in state.get('retry_used', []):
            reserve_retry(state, name, work/'state.json')
            retry = [command, benchmark, '--output', str(output), '--retry-failed',
                     '--max-calls', str(remaining), '--timeout', '90']
            if command == 'run':
                retry += ['--require-cuda', *selectors]
                if benchmark == 'stale': retry += ['--max-output-tokens', '1536']
            print('Retrying ' + name + ' once; remaining records=' + str(remaining), flush=True)
            code = _invoke(retry, env, work/(name+'.log'))
    stages = state.setdefault('stages', {})
    durations = stages.get(name, {}).get('invocation_seconds', []) + [perf_counter() - began]
    stages[name] = {'exit_code': code, 'output': str(output), 'invocation_seconds': durations,
                    'wall_seconds': sum(durations)}
    atomic_json(work/'state.json', state)
    if not (output/'summary.json').exists():
        raise ValueError('Stage failed before checkpointing; inspect its log')
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('check', 'smoke', 'core', 'all', 'gpu-check'))
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--prompt', action='store_true', help='Read missing credentials securely, keep only in this process')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--no-proxy', action='store_true')
    parser.add_argument('--output-root', type=Path, default=ROOT/'.local/evaluation')
    parser.add_argument('--cr-smoke-output', type=Path, help='Reuse a completed unchanged CR smoke run, validated read-only')
    parser.add_argument('--stale-smoke-output', type=Path, help='Reuse the completed 1536-token STALE smoke run')
    args = parser.parse_args(argv)
    try:
        if args.stage == 'gpu-check':
            from .conflict_runtime import local_cuda_providers
            e, r = local_cuda_providers(CACHE)
            print(json.dumps({'embedding_device': e.device, 'rerank_device': r.device}))
            return 0
        env = dict(os.environ)
        if args.prompt:
            for key in VARIABLES:
                if not env.get(key, '').strip():
                    env[key] = getpass.getpass(key + ' (hidden): ') if key.endswith('_API_KEY') else input(key + ': ').strip()
        missing = check_credentials(env)
        if missing:
            print('Missing variables: ' + ', '.join(missing), flush=True)
            return 1
        if not args.no_proxy:
            env = _proxy_environment(env)
        env = gpu_environment(env, gpu=args.gpu)
        print('Selected physical GPU ' + env['CUDA_VISIBLE_DEVICES'] + '; CUDA library paths=' + str(len(list(LIBRARIES.glob('*/lib')))), flush=True)
        code = subprocess.run([str(PYTHON), '-B', '-m', 'evaluation.public_benchmarks.conflict_workflow', 'gpu-check'],
                              env=env, cwd=ROOT).returncode
        if code or args.stage == 'check':
            return code
        sha = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, text=True).strip()
        base = args.output_root.resolve()
        if not base.is_relative_to(ROOT/'.local/evaluation'):
            raise ValueError('All K0 artifacts must stay under .local/evaluation')
        work = base/('k0-2-workflow-'+sha); work.mkdir(parents=True, exist_ok=True)
        with (work/'.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            freeze(work/'manifest.json', {'sha': sha, 'gpu': env['CUDA_VISIBLE_DEVICES'],
                'model_names': {k: env[k] for k in VARIABLES if k.endswith('_MODEL')},
                'endpoint_hashes': {k: digest(env[k]) for k in VARIABLES if k.endswith('_BASE_URL')},
                'budgets': {'cr-quick': 32, 'stale-quick': 12, 'stale-quick-score': 4,
                            'cr-262k': 200, 'stale-40': 120, 'stale-40-score': 40}})
            state = json.loads((work/'state.json').read_text()) if (work/'state.json').exists() else {}
            def path(name):
                existing = {'cr-quick': args.cr_smoke_output, 'stale-quick': args.stale_smoke_output}.get(name)
                target = existing.resolve() if existing else base/('k0-2-'+name+'-'+sha)
                if not target.is_relative_to(ROOT/'.local/evaluation'):
                    raise ValueError('Reused smoke outputs must be in .local/evaluation')
                return target
            if args.stage in ('smoke', 'all'):
                stages = [('cr-quick', 'memoryagentbench-cr', 'run', 32, ['--max-questions', '32']),
                          ('stale-quick', 'stale', 'run', 12, ['--limit', '4']),
                          ('stale-quick-score', 'stale', 'score', 4, [])]
                for name, benchmark, command, cap, selection in stages:
                    if benchmark == 'memoryagentbench-cr' and args.cr_smoke_output:
                        continue
                    if benchmark == 'stale' and args.stale_smoke_output:
                        continue
                    directory = path('stale-quick' if command == 'score' else name)
                    if _stage(name, benchmark, command, cap, selection, env=env, output=directory, work=work,
                              state=state, resume=args.resume):
                        raise ValueError('Smoke failed: core remains blocked; inspect logs')
            gate = {'cr': validate_run(path('cr-quick'), 'memoryagentbench-cr', 32),
                    'stale': validate_run(path('stale-quick'), 'stale', 12)}
            stale_config = json.loads((path('stale-quick')/'predictions/run.json').read_text())
            if stale_config['reader_max_tokens'] != 1536:
                raise ValueError('STALE smoke must use the authorized 1536-token configuration')
            gate['reused_smoke_outputs'] = {'cr': str(path('cr-quick')), 'stale': str(path('stale-quick'))}
            atomic_json(work/'smoke-gate.json', gate)
            print('Smoke gate PASS: all checkpoints CUDA, zero Reader/Judge errors.', flush=True)
            if args.stage == 'smoke': return 0
            stages = [('cr-262k', 'memoryagentbench-cr', 'run', 200, ['--subset', '262k']),
                      ('stale-40', 'stale', 'run', 120, ['--limit', '40']),
                      ('stale-40-score', 'stale', 'score', 40, [])]
            for name, benchmark, command, cap, selection in stages:
                directory = path('stale-40' if command == 'score' else name)
                _stage(name, benchmark, command, cap, selection, env=env, output=directory,
                       work=work, state=state, resume=args.resume)
                if command == 'run':
                    validate_run(directory, benchmark, cap, complete=False)
            # Reporting revalidates the frozen public dataset and never instantiates models.
            report_code = subprocess.run([str(PYTHON), '-B', '-m', 'evaluation.public_benchmarks.conflict_badcases',
                '--cr-output', str(path('cr-262k')), '--stale-output', str(path('stale-40')),
                '--workflow-state', str(work/'state.json'),
                '--output', str(base/('k0-2-badcase-report-'+sha+'.md'))], env=env, cwd=ROOT).returncode
            incomplete = any(v['exit_code'] for v in state.get('stages', {}).values())
            print('Finished; preserved remaining failures=' + str(bool(incomplete)), flush=True)
            return report_code or int(bool(incomplete))
    except (Exception, KeyboardInterrupt) as error:
        print('K0 workflow stopped: ' + type(error).__name__ + '. See stage logs; no credentials printed.', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
