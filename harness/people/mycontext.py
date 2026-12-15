"""Thin Python host for original MyContext pure functions, with explicit team safeguards.

This module does not authorize sources, access a database, extract using a model,
or publish knowledge. Those responsibilities stay with the application services.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'vendor/mycontext-distill'
FACETS = {'role', 'tasks', 'workflow', 'artifacts', 'knowhow', 'routines'}


def verify_upstream():
    manifest = json.loads((VENDOR / 'upstream.json').read_text())
    if sha256((VENDOR / 'LICENSE').read_bytes()).hexdigest() != manifest['license_sha256']:
        raise ValueError('Upstream people licence changed')
    for name, expected in manifest['files'].items():
        if sha256((VENDOR / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Upstream people module changed')
    return len(manifest['files'])


def native(operation, **data):
    """Low-level diagnostic interface. Callers must not treat its output as authorization."""
    if operation not in {'merge', 'attribution', 'distillable', 'parse'}:
        raise ValueError('Unknown people-context operation')
    verify_upstream()
    node = shutil.which('node')
    if node is None:
        raise RuntimeError('people_node_unavailable')
    payload = json.dumps({'operation': operation, **data}, ensure_ascii=False, allow_nan=False)
    if len(payload.encode()) > 1048576:
        raise ValueError('people_input_limit')
    # Do not inherit model credentials, proxy secrets or NODE_OPTIONS into this pure-function child.
    env = {key: os.environ[key] for key in ('PATH', 'LANG', 'LC_ALL', 'SYSTEMROOT') if key in os.environ}
    env['NODE_NO_WARNINGS'] = '1'
    result = subprocess.run([node, '--experimental-strip-types', '--max-old-space-size=128',
                             str(Path(__file__).with_name('bridge.mjs'))], input=payload,
                            text=True, capture_output=True, env=env, timeout=5, check=False)
    try:
        response = json.loads(result.stdout)
    except (ValueError, TypeError):
        raise RuntimeError('people_bridge_unavailable') from None
    if result.returncode or response.get('ok') is not True:
        # Whitelist codes; never echo the original error, model text or conversation.
        code = response.get('code')
        allowed = {'DISTILL_NO_EVIDENCE', 'PARSE_FAILED', 'CONFIG_INVALID', 'BRIDGE_INVALID_INPUT'}
        raise ValueError(code if code in allowed else 'people_bridge_failed')
    return response['result']


def _candidate(candidate):
    if (not isinstance(candidate, dict) or candidate.get('facet') not in FACETS
            or candidate.get('scope') not in {'contact', 'conversation'}
            or not all(isinstance(candidate.get(key), str) and candidate[key].strip()
                       for key in ('scopeRef', 'key'))
            or candidate.get('source') not in {'llm', 'stat', 'user'}
            or type(candidate.get('confidence')) not in (float, int)
            or not 0 <= candidate['confidence'] <= 1
            or 'value' not in candidate or not isinstance(candidate.get('evidence'), list)
            or not candidate['evidence']
            or not all(isinstance(key, str) and key for key in candidate['evidence'])
            or len(candidate['evidence']) != len(set(candidate['evidence']))):
        raise ValueError('Invalid scoped people candidate')


def validate_candidate(candidate, authorship, *, scope_ref):
    _candidate(candidate)
    if candidate['scopeRef'] != scope_ref:
        return {'ok': False, 'reason': 'wrong_scope'}
    if not authorship:
        return {'ok': False, 'reason': 'missing_authorship'}
    if any(type(value) is not bool and value is not None for value in authorship.values()):
        raise ValueError('Authorship must be independently resolved')
    return native('attribution', candidate=candidate, authorship=authorship)


def merge_candidate(existing, candidate):
    _candidate(candidate)
    if existing is not None:
        if any(existing.get(key) != candidate[key] for key in ('facet', 'scope', 'scopeRef', 'key')):
            raise ValueError('Cannot merge different people/project scopes or facets')
        # Integration idempotency: repeated evidence is not independent confirmation.
        # Do not change upstream's merge formula; skip a replay before invoking it.
        if (candidate['source'] != 'user' and existing['source'] == candidate['source']
                and json.loads(existing['valueJson']) == candidate['value']
                and set(candidate['evidence']) <= set(json.loads(existing['evidenceJson']))):
            return {'action': 'skip', 'reason': 'replayed_evidence'}
    return native('merge', existing=existing, candidate=candidate)
