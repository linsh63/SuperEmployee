"""Prepare/run pinned public component baselines; scoring is an explicit separate stage."""

import argparse
from collections import Counter
import importlib
import json
import os
from pathlib import Path
from time import perf_counter

from .common import PROTOCOL, RunStore, atomic_json, digest, environment, file_hash, freeze, select_ids
from .datasets import SOURCES, fetch, verify


def prepare(benchmark, data, output, *, count=10, partition='dev', plan_file=None):
    folder, manifest = verify(benchmark, data)
    plan_file_meta = {}
    if benchmark == 'duretrieval':
        if plan_file is not None:
            raise ValueError('--plan-file is only supported for LongMemEval benchmarks')
        from .retrieval import load_data
        corpus, queries, qrels = load_data(folder)
        ids = select_ids(queries, count=count, partition=partition)
        population = len(queries)
        extra = {'corpus_documents': len(corpus), 'full_corpus': True}
    else:
        from .longmemeval import load_data
        rows = load_data(folder / 'longmemeval.json')
        all_ids = [r['question_id'] for r in rows]
        if plan_file is not None:
            plan_path = Path(plan_file)
            spec = json.loads(plan_path.read_text(encoding='utf-8'))
            expected_data_sha = next(
                f['sha256'] for f in manifest['files'] if f['file'] == 'longmemeval.json'
            )
            if spec.get('dataset_sha256') and spec['dataset_sha256'] != expected_data_sha:
                raise ValueError('Stratified plan dataset_sha256 does not match verified dataset')
            ids = [c['id'] for c in spec.get('cases') or []]
            if not ids or len(ids) != len(set(ids)):
                raise ValueError('Stratified plan contains empty or duplicate task IDs')
            allowed_ids = set(select_ids(all_ids, count=None, partition=partition))
            if not set(ids) <= allowed_ids:
                raise ValueError(f'Stratified plan contains IDs outside the {partition} partition')
            plan_file_meta = {
                'plan_file': str(plan_path),
                'plan_file_sha256': file_hash(plan_path),
                'plan_protocol': spec.get('protocol'),
            }
        else:
            ids = select_ids(all_ids, count=count, partition=partition)
        population = len(rows)
        extra = {'categories': dict(Counter(r['question_type'] for r in rows if r['question_id'] in ids))}
    plan = {'protocol': PROTOCOL, 'benchmark': benchmark, 'sources': manifest,
            'ids': ids, 'partition': partition, 'sample_count': len(ids),
            'sample_note': ('Full original task population' if len(ids) == population and partition == 'all'
                            else 'Preselected stratified subset of the Dev partition; not a new official split' if plan_file is not None
                            else 'Deterministic subset of the original public task population; not a new official split'),
            **plan_file_meta, **extra}
    freeze(Path(output) / 'plan.json', plan)
    return plan


def read_plan(output, data):
    plan = json.loads((Path(output) / 'plan.json').read_text())
    if plan['protocol'] != PROTOCOL:
        raise ValueError('Unknown public evaluation protocol')
    folder, manifest = verify(plan['benchmark'], data)
    if manifest != plan['sources']:
        raise ValueError('Prepared data changed')
    # Recompute sampling from the original population; fail before any model call.
    plan_file = plan.get('plan_file')
    expected = prepare(plan['benchmark'], data, output, count=plan['sample_count'],
                       partition=plan['partition'], plan_file=plan_file)
    if expected != plan:
        raise ValueError('Plan changed')
    return plan, folder


def models(cache, *, judge=False, timeout=60):
    from harness.backend import create_app  # noqa: F401
    from harness.qa.providers import ChatModel, configured_embedder, configured_model
    if judge:
        settings = [os.environ.get('JUDGE_' + name) for name in ('BASE_URL', 'API_KEY', 'MODEL')]
        if not all(settings):
            raise ValueError('Configure JUDGE_BASE_URL, JUDGE_MODEL and JUDGE_API_KEY in the process environment')
        endpoint, key, name = settings
        return ChatModel(endpoint, key, name, timeout=timeout)
    reader = configured_model()
    if reader is not None:
        reader.timeout = timeout
    return configured_embedder(cache), reader


def model_key(model):
    return {'name': model.name, 'endpoint_sha256': digest(getattr(model, 'endpoint', 'local')),
            'requested_device': getattr(model, 'requested_device', None)}


def run_memory(plan, folder, output, *, cache, top_k, max_chars, timeout, retry_failed=False,
               adapter=None, reader_profile='v0', replay_contexts=None):
    from .longmemeval import answer_case, load_data, read_context, reader_prompt, runtime_view
    prompt = reader_prompt(reader_profile)
    if adapter and replay_contexts:
        raise ValueError('Choose either an adapter or frozen-context replay')
    embedder, reader = models(cache, timeout=timeout)
    if reader is None:
        raise ValueError('Configure DEEPSEEK_MODEL and DEEPSEEK_API_KEY in the process environment')
    output = Path(output)
    refs = {r['question_id']: r for r in load_data(folder / 'longmemeval.json')}
    name = adapter or ('history-context-replay' if replay_contexts else 'history')
    extra = None
    adapter_hash = None
    replay = None
    if replay_contexts:
        replay = frozen_contexts(replay_contexts, plan, top_k=top_k, max_chars=max_chars)
        if replay['metadata'].get('reader') is not None and replay['metadata']['reader'] != model_key(reader):
            reader.close()
            raise ValueError('Context replay requires the same Reader model and endpoint')
    if adapter:
        module, factory = adapter.split(':', 1)
        implementation = importlib.import_module(module)
        adapter_hash = file_hash(Path(implementation.__file__))
        extra = getattr(implementation, factory)(embedder=embedder, reader=reader,
                                                top_k=top_k, max_chars=max_chars,
                                                **({'reader_profile': reader_profile} if reader_profile != 'v0' else {}))
    metadata = {'ids': plan['ids'], 'plan_digest': digest(plan), 'scope': 'memory component; not full production Chat',
                'reader': model_key(reader),
                'embedding': (None if getattr(extra, 'uses_client_embedder', True) is False else
                              replay['metadata'].get('embedding', model_key(embedder)) if replay else model_key(embedder)),
                'adapter': name,
                'adapter_source_sha256': adapter_hash,
                'adapter_configuration': getattr(extra, 'metadata', None),
                'reader_profile': reader_profile, 'reader_prompt': prompt,
                'replayed_context_digest': replay['digest'] if replay else None,
                'top_k': top_k, 'max_context_chars': max_chars,
                'timeout': timeout, 'environment': environment()}
    try:
        with RunStore(output / 'predictions', metadata) as run:
            for i, key in enumerate(plan['ids'], 1):
                previous = run.load(key)
                if previous and not (retry_failed and previous['status'] == 'failed'):
                    continue
                began = perf_counter()
                try:
                    view, mapping = runtime_view(refs[key])
                    if replay is not None:
                        result = read_context(view, replay['contexts'][key], reader,
                                              reader_profile=reader_profile, max_chars=max_chars)
                        result['performance']['replayed_context'] = True
                    elif extra is not None:
                        result = extra.answer(view)
                    else:
                        result = answer_case(view, embedder, reader, top_k=top_k, max_chars=max_chars,
                                             reader_profile=reader_profile)
                    if result.get('status') != 'completed' or not isinstance(result.get('hypothesis'), str):
                        raise ValueError('Memory adapter returned no completed hypothesis')
                    # The original session IDs/Gold only re-enter AFTER inference, for scoring diagnostics.
                    contexts = result.get('contexts', [])
                    recovered = {mapping[c['session_id']] for c in contexts if c.get('session_id') in mapping}
                    target = set(refs[key]['answer_session_ids'])
                    result['session_recall'] = len(recovered & target) / len(target) if target else None
                except Exception as error:
                    result = {'status': 'failed', 'error_type': type(error).__name__}
                result['elapsed_seconds'] = perf_counter() - began
                run.save(key, result)
                print(f'memory {i}/{len(plan["ids"])} {result["status"]}', flush=True)
            predictions = {key: run.load(key) for key in plan['ids'] if run.load(key) is not None}
            # Original upstream prediction format; failures stay in checkpoints and summary denominator.
            lines = [json.dumps({'question_id': key, 'hypothesis': row['hypothesis']}, ensure_ascii=False)
                     for key, row in predictions.items() if row['status'] == 'completed']
            path = output / 'hypotheses.jsonl'
            path.write_text('\n'.join(lines) + ('\n' if lines else ''))
        return predictions
    finally:
        reader.close()
        if extra is not None and callable(getattr(extra, 'close', None)):
            extra.close()


def frozen_contexts(path, plan, *, top_k, max_chars):
    """Replay only a completed matching run, retaining hashes instead of copying Gold/answers."""
    path = Path(path)
    kind = 'contexts' if (path / 'contexts/run.json').exists() else 'predictions'
    metadata = json.loads((path / kind / 'run.json').read_text())
    if (metadata['plan_digest'] != digest(plan) or metadata['ids'] != plan['ids']
            or metadata['top_k'] != top_k or metadata['max_context_chars'] != max_chars):
        raise ValueError('Replay plan or context budget differs from source run')
    contexts = {}
    for key in plan['ids']:
        row = json.loads((path / kind / 'checkpoints' / (digest(key) + '.json')).read_text())
        if row.get('status') != 'completed' or not isinstance(row.get('contexts'), list):
            raise ValueError('Missing completed source context')
        # These are the original Reader inputs, not Gold, hypotheses or diagnostic labels.
        contexts[key] = row['contexts']
    return {'contexts': contexts, 'metadata': metadata,
            'digest': digest({'metadata': metadata, 'contexts': contexts})}


def score_memory(plan, folder, output, *, timeout=60, retry_failed=False, judgement_output=None):
    from .longmemeval import judge_case, load_data, official_prompt_function, summarize
    output = Path(output)
    prediction_dir = output / 'predictions'
    metadata = json.loads((prediction_dir / 'run.json').read_text())
    if metadata['plan_digest'] != digest(plan):
        raise ValueError('Predictions belong to another plan')
    refs_by_id = {r['question_id']: r for r in load_data(folder / 'longmemeval.json')}
    refs = [refs_by_id[key] for key in plan['ids']]
    predictions = {}
    for key in plan['ids']:
        path = prediction_dir / 'checkpoints' / (digest(key) + '.json')
        if path.exists():
            predictions[key] = json.loads(path.read_text())
    asset = next(f for f in SOURCES[plan['benchmark']]['files'] if f['file'] == 'evaluate_qa.py')
    prompt = official_prompt_function(folder / 'evaluate_qa.py', asset['sha256'])
    judge = models(None, judge=True, timeout=timeout)
    judge_metadata = {'ids': plan['ids'], 'plan_digest': digest(plan), 'judge': model_key(judge),
                      'prediction_digest': digest(predictions), 'prompt_sha256': asset['sha256'],
                      'parser': 'strict-yes-no-v1', 'timeout': timeout, 'environment': environment()}
    try:
        judgement_output = Path(judgement_output) if judgement_output else output / 'judgements'
        with RunStore(judgement_output, judge_metadata) as run:
            for key in plan['ids']:
                previous = run.load(key)
                if previous and not (retry_failed and previous['status'] == 'failed'):
                    continue
                if predictions.get(key, {}).get('status') != 'completed':
                    continue
                try:
                    verdict = judge_case(refs_by_id[key], predictions[key], judge, prompt)
                except Exception as error:
                    verdict = {'status': 'failed', 'error_type': type(error).__name__}
                run.save(key, verdict)
            verdicts = {key: run.load(key) for key in plan['ids'] if run.load(key) is not None}
        report = summarize(refs, predictions, verdicts)
        report.update(plan_digest=digest(plan), judge=model_key(judge), scope=plan['sources']['scope'])
        atomic_json(judgement_output / 'results.json', report)
        atomic_json(output / 'results.json', report)
        return report
    finally:
        judge.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list')
    download = commands.add_parser('fetch')
    download.add_argument('benchmark', choices=SOURCES)
    download.add_argument('--data', type=Path, required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('benchmark', choices=SOURCES)
    prep.add_argument('--data', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--count', type=int)
    prep.add_argument('--partition', choices=('all', 'dev', 'holdout'), default='dev')
    prep.add_argument('--plan-file', type=Path, help='Optional preselected stratified Dev plan JSON (e.g. next-memory-dev-plan.json)')
    for name in ('run-retrieval', 'run-memory', 'score-memory'):
        p = commands.add_parser(name)
        p.add_argument('--data', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--cache', type=Path, default=Path('.local/models'))
        p.add_argument('--top-k', type=int, default=100 if name == 'run-retrieval' else 16)
        p.add_argument('--max-context-chars', type=int, default=24000)
        p.add_argument('--timeout', type=int, default=60)
        p.add_argument('--retry-failed', action='store_true')
        if name == 'run-retrieval':
            p.add_argument('--rerank', action='store_true')
            p.add_argument('--batch-size', type=int, default=32)
        if name == 'run-memory':
            p.add_argument('--adapter', help='Trusted local module:factory; factory returns answer(sanitized_view)')
            p.add_argument('--reader-profile', choices=('v0', 'v0.1'), default='v0')
            p.add_argument('--replay-contexts', type=Path, help='Existing completed run; compare Readers on identical contexts')
        if name == 'score-memory':
            p.add_argument('--judgement-output', type=Path, help='Use a new directory when changing judge or predictions')
    comparison = commands.add_parser('compare')
    comparison.add_argument('--reference', type=Path, required=True)
    comparison.add_argument('--candidate', type=Path, required=True)
    comparison.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'list':
            print(json.dumps({'datasets': SOURCES, 'tau': 'python -m evaluation.public_benchmarks.tau --help',
                              'harness2': 'compare outcomes after controlled runs; automatic refinement not implemented'}, indent=2))
        elif args.command == 'fetch':
            fetch(args.benchmark, args.data)
        elif args.command == 'prepare':
            plan = prepare(args.benchmark, args.data, args.output, count=args.count,
                           partition=args.partition, plan_file=args.plan_file)
            print(json.dumps({k: v for k, v in plan.items() if k != 'ids' and k != 'sources'}, ensure_ascii=False))
        elif args.command == 'compare':
            from .comparison import compare
            report = compare(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text()))
            atomic_json(args.output, report)
        else:
            if args.top_k < 1 or args.max_context_chars < 1 or args.timeout < 1:
                raise ValueError('Budgets must be positive')
            plan, folder = read_plan(args.output, args.data)
            if args.command == 'run-retrieval':
                if plan['benchmark'] != 'duretrieval' or args.batch_size < 1:
                    raise ValueError('Retrieval requires a DuRetrieval plan and positive batch size')
                from .retrieval import run
                from harness.backend import create_app  # noqa: F401
                from harness.qa.providers import configured_reranker
                embedder, reader = models(args.cache)
                if reader is not None:
                    reader.close()
                reranker = configured_reranker(embedder) if args.rerank else None
                metadata = {'ids': plan['ids'], 'plan_digest': digest(plan), 'embedding': model_key(embedder),
                            'reranker': model_key(reranker) if reranker is not None else None,
                            'top_k': args.top_k, 'batch_size': args.batch_size, 'environment': environment(),
                            'input_policy': 'original documents, no character truncation or re-chunking; provider token limit applies'}
                with RunStore(args.output / 'retrieval', metadata):
                    run(folder, plan, args.output / 'retrieval', embedder, reranker=reranker,
                        top_k=args.top_k, batch_size=args.batch_size)
            elif plan['benchmark'] == 'duretrieval':
                raise ValueError('Memory requires a LongMemEval plan')
            elif args.command == 'run-memory':
                predictions = run_memory(plan, folder, args.output, cache=args.cache, top_k=args.top_k,
                                         max_chars=args.max_context_chars, timeout=args.timeout,
                                         retry_failed=args.retry_failed, adapter=args.adapter,
                                         reader_profile=args.reader_profile, replay_contexts=args.replay_contexts)
                if any(row['status'] != 'completed' for row in predictions.values()):
                    return 1
            else:
                report = score_memory(plan, folder, args.output, timeout=args.timeout,
                                      retry_failed=args.retry_failed, judgement_output=args.judgement_output)
                print(json.dumps(report, indent=2))
                if report['status'] != 'completed':
                    return 1
        return 0
    except Exception as error:
        # Do not print arbitrary transport/plugin exception objects containing credentials.
        print('Public evaluation stopped: ' + type(error).__name__ + '. Check configuration and verified input files.')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
