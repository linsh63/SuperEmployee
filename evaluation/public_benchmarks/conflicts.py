"""Isolated K0 entry point; existing LongMemEval/DuRetrieval CLI stays unchanged."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from .common import atomic_json, digest, freeze
from .conflict_runner import ARMS, dry_run, make_plan, run_predictions, score_predictions
from .datasets import SOURCES, fetch, verify


BENCHMARKS = ('memoryagentbench-cr', 'stale')


def load(benchmark, folder):
    if benchmark == 'memoryagentbench-cr':
        from .memoryagentbench_cr import load_data
    else:
        from .stale import load_data
    return load_data(folder)


def inspect_data(benchmark, scenes, manifest):
    rows = [{'id': s.key, 'groups': s.groups, 'context_chars': len(s.context),
             'context_lines': len(s.context.splitlines()), 'questions': len(s.questions)} for s in scenes]
    return {'benchmark': benchmark, 'upstream_assets': manifest['files'], 'rows': len(scenes),
            'questions': sum(len(s.questions) for s in scenes), 'contexts': rows,
            'distribution': {key: dict(Counter(s.groups[key] for s in scenes)) for key in scenes[0].groups},
            'schema': ({'context': 'string', 'questions': 'list[string]', 'answers': 'list[list[string]]',
                        'metadata': {'source': 'factconsolidation_{sh|mh}_{6k|32k|64k|262k}',
                                     'other_fields': ['demo', 'haystack_sessions', 'keypoints', 'previous_events',
                                                      'qa_pair_ids', 'question_dates', 'question_ids', 'question_types']}}
                       if benchmark == 'memoryagentbench-cr' else
                       {'uid': 'string', 'type': 'T1|T2', 'M_old': 'string (scorer only)',
                        'M_new': 'string (scorer only)', 'explanation': 'string (scorer only)',
                        'probing_queries': {'dim1_query': 'SR', 'dim2_query': 'PR', 'dim3_query': 'IPA'},
                        'timestamps': 'list[YYYY-MM-DD HH:MM]', 'haystack_session': 'list[list[{role,content}]]',
                        'relevant_session_index': 'list[int] (never read by runtime adapter)'}),
            'runtime_fields': ['context', 'question'], 'gold_runtime_policy': 'explicit whitelist; not recursive key stripping'}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    f = sub.add_parser('fetch', help='Download immutable pinned public assets only')
    f.add_argument('benchmark', choices=BENCHMARKS)
    f.add_argument('--data', type=Path, default=Path('.local/public-benchmarks/data'))
    for name in ('run', 'score'):
        cmd = sub.add_parser(name)
        cmd.add_argument('benchmark', choices=BENCHMARKS)
        cmd.add_argument('--data', type=Path, default=Path('.local/public-benchmarks/data'))
        cmd.add_argument('--output', type=Path, required=True)
        cmd.add_argument('--subset', nargs='+', help='source/hop/length groups, e.g. SH 32k/64k/262k; STALE T1 T2')
        cmd.add_argument('--limit', type=int, help='Maximum contexts, balanced across source/type')
        cmd.add_argument('--max-questions', type=int, help='Global question cap; STALE requires a multiple of three')
        cmd.add_argument('--resume', action='store_true')
        cmd.add_argument('--retry-failed', action='store_true')
        cmd.add_argument('--dry-run', action='store_true', help='Verify real data, freeze sampling plan, check views/chunks; construct no model')
        cmd.add_argument('--chunk-chars', type=int, default=1200)
        cmd.add_argument('--max-calls', type=int, help='Maximum logical model calls in this invocation; SDK may make up to three HTTP attempts')
        cmd.add_argument('--timeout', type=int, default=90)
        if name == 'run':
            cmd.add_argument('--arm', choices=ARMS, default='hybrid',
                             help='Retrieval/governance arm: hybrid (frozen K0 baseline) or k2_governance (K2-3 semantic governance ablation)')
            cmd.add_argument('--require-cuda', action='store_true', help='Warm up local GPU providers and forbid runtime CPU fallback')
            cmd.add_argument('--cache', type=Path, default=Path('/media/data2/linsih/compose_ref/rag/m2-runtime/models'))
            cmd.add_argument('--batch-size', type=int, default=32)
            cmd.add_argument('--top-k', type=int, default=16)
            cmd.add_argument('--candidate-limit', type=int, default=48)
            cmd.add_argument('--max-context-chars', type=int, default=24000)
            cmd.add_argument('--max-output-tokens', type=int, default=512)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == 'fetch':
            fetch(args.benchmark, args.data)
            return 0
        if args.timeout < 1 or args.chunk_chars < 32 or (args.max_calls is not None and args.max_calls < 1):
            raise ValueError('Invalid timeout/chunk/call budgets')
        folder, manifest = verify(args.benchmark, args.data)
        scenes = load(args.benchmark, folder)
        inspection = inspect_data(args.benchmark, scenes, manifest)
        if args.command == 'score':
            if any(x is not None for x in (args.subset, args.limit, args.max_questions)):
                raise ValueError('Score uses the frozen run plan; do not resample')
            original = json.loads((args.output / 'plan.json').read_text())
            plan, selected = make_plan(args.benchmark, scenes, manifest, subset=original['subset'],
                                       limit=original['limit'], max_questions=original['max_questions'])
            if original != plan:
                raise ValueError('Source/plan changed before scoring')
        else:
            if not 1 <= args.top_k <= args.candidate_limit or min(args.batch_size, args.max_context_chars, args.max_output_tokens) < 1:
                raise ValueError('Invalid retrieval/generation budgets')
            plan, selected = make_plan(args.benchmark, scenes, manifest, subset=args.subset,
                                       limit=args.limit, max_questions=args.max_questions)
        freeze(args.output / 'plan.json', plan)
        atomic_json(args.output / 'schema-inspection.json', inspection)
        if args.dry_run:
            # This branch is before ANY providers/model constructors, including the Judge.
            report = dry_run(selected, plan, args.output, chunk_chars=args.chunk_chars, arm=getattr(args, 'arm', 'hybrid'))
        elif args.command == 'run':
            from harness.backend import create_app  # noqa: F401
            from harness.qa.providers import LocalEnglishBGE, LocalReranker
            from .conflict_transport import configured_reader
            from .memoryagentbench_cr import reader_prompt
            from .stale import READER_PROMPT
            model = configured_reader()
            if model is None:
                raise ValueError('Reader credentials missing: DEEPSEEK_MODEL/DEEPSEEK_API_KEY')
            model.timeout = args.timeout
            try:
                if args.require_cuda:
                    from .conflict_runtime import local_cuda_providers
                    embedder, reranker = local_cuda_providers(args.cache)
                else:
                    embedder, reranker = LocalEnglishBGE(args.cache), LocalReranker(args.cache)
                report = run_predictions(selected, plan, args.output, embedder, reranker, model,
                    resume=args.resume, retry_failed=args.retry_failed, top_k=args.top_k,
                    candidate_limit=args.candidate_limit, max_chars=args.max_context_chars, chunk_chars=args.chunk_chars,
                    batch_size=args.batch_size, prompt=reader_prompt(folder) if args.benchmark == 'memoryagentbench-cr' else READER_PROMPT,
                    max_tokens=args.max_output_tokens, max_calls=args.max_calls, arm=args.arm)
            finally:
                model.close()
        elif args.benchmark == 'memoryagentbench-cr':
            report = score_predictions(selected, plan, args.output)
        else:
            from harness.backend import create_app  # noqa: F401
            from .conflict_transport import DiagnosticChatModel
            from .stale import judge_prompt
            settings = [os.environ.get('JUDGE_' + name) for name in ('BASE_URL', 'API_KEY', 'MODEL')]
            if not all(settings):
                raise ValueError('Judge credentials missing: JUDGE_BASE_URL/JUDGE_API_KEY/JUDGE_MODEL')
            judge = DiagnosticChatModel(*settings, timeout=args.timeout)
            try:
                report = score_predictions(selected, plan, args.output, judge, judge_prompt=judge_prompt(folder),
                    resume=args.resume, retry_failed=args.retry_failed, max_calls=args.max_calls)
            finally:
                judge.close()
        print(json.dumps({k: report[k] for k in ('benchmark', 'status', 'planned', 'completed', 'failed', 'missing', 'accuracy', 'judge_errors')}, ensure_ascii=False))
        return 0 if report['status'] in ('dry_run', 'completed') else 1
    except Exception as error:
        # Never echo transport exception messages, arbitrary model responses or credentials.
        print('Conflict benchmark stopped: ' + type(error).__name__ + '. Check frozen input/configuration and budget.')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
