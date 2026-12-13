import argparse
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter, sleep

import numpy as np

from harness.backend import create_app  # Initialize shared backend/QA modules in their supported order.
from harness.qa.providers import LocalBGE, LocalReranker
from harness.qa.siliconflow import SiliconFlowEmbedding, SiliconFlowReranker
from .protocol import atomic_json, digest, evaluate, prepare, ranking


def timing(samples):
    return {'n': len(samples), 'total_seconds': sum(samples),
            'p50_seconds': float(np.percentile(samples, 50)) if samples else None,
            'p95_seconds': float(np.percentile(samples, 95)) if samples else None}


def encode(model, texts, output, batch_size=32):
    vectors, durations, cache_hits = [], [], 0
    namespace = output / 'embeddings' / sha256(model.name.encode()).hexdigest()[:16]
    namespace.mkdir(parents=True, exist_ok=True)
    dimensions = None
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        identity = digest([model.name, batch])
        path = namespace / (identity + '.npz')
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                matrix = saved['vectors']
                elapsed = float(saved['seconds'])
            cache_hits += 1
        else:
            began = perf_counter()
            matrix = np.asarray(model.embed(batch), dtype=np.float32)
            elapsed = perf_counter() - began
            with path.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream, vectors=matrix, seconds=elapsed)
            path.with_suffix('.tmp').replace(path)
        if (matrix.ndim != 2 or len(matrix) != len(batch) or not np.isfinite(matrix).all()
                or np.any(np.linalg.norm(matrix, axis=1) == 0)
                or (dimensions is not None and dimensions != matrix.shape[1])):
            raise ValueError('Invalid embedding checkpoint')
        dimensions = matrix.shape[1]
        vectors.extend(matrix)
        durations.append(elapsed)
        print(f'encoding {model.name}: {min(start + len(batch), len(texts))}/{len(texts)}', flush=True)
    return np.asarray(vectors), {'batches': timing(durations), 'batch_size': batch_size,
                                'cache_hits': cache_hits, 'items': len(texts)}


def embedding_run(model, queries, corpus, candidates, output):
    query_ids, doc_ids = list(queries), sorted(corpus)
    began = perf_counter()
    matrix, stats = encode(model, [queries[q] for q in query_ids] + [corpus[d] for d in doc_ids], output)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    qmatrix, dmatrix = matrix[:len(query_ids)], matrix[len(query_ids):]
    index = {d: i for i, d in enumerate(doc_ids)}
    runs = {q: ranking(candidates[q], dmatrix[[index[d] for d in candidates[q]]] @ qmatrix[i])
            for i, q in enumerate(query_ids)}
    stats.update(dimensions=matrix.shape[1], elapsed_this_invocation_seconds=perf_counter() - began,
                 name=model.name, device='cpu' if isinstance(model, LocalBGE) else 'api',
                 request_metrics=getattr(model, 'metrics', []))
    # Separately measure warm single-query encoding, excluding cache hits and model load.
    latencies = []
    for query in list(queries.values())[:10]:
        began = perf_counter()
        model.embed([query])
        latencies.append(perf_counter() - began)
    stats['warm_query_encoding'] = timing(latencies)
    return runs, stats


def reranking_run(model, queries, corpus, candidates, output, *, api_cooldown=2.0):
    namespace = output / 'reranking' / sha256(model.name.encode()).hexdigest()[:16]
    namespace.mkdir(parents=True, exist_ok=True)
    runs, durations, cache_hits = {}, [], 0
    for i, q in enumerate(queries):
        ids = candidates[q]
        texts = [corpus[d] for d in ids]
        path = namespace / (digest([model.name, queries[q], ids, texts]) + '.json')
        if path.exists():
            row = json.loads(path.read_text())
            cache_hits += 1
        else:
            if getattr(model, 'provider', None) == 'siliconflow':
                # Free-account quotas are shared per model; pace evaluation separately from request latency.
                sleep(api_cooldown)
            began = perf_counter()
            scores = list(map(float, model.rerank(queries[q], texts)))
            row = {'scores': scores, 'seconds': perf_counter() - began,
                   'device': getattr(model, 'device', None)}
            # Do not cache CPU fallback as a valid GPU comparison.
            if isinstance(model, LocalReranker) and row['device'] != 'cuda':
                raise RuntimeError('GPU reranker fell back to CPU; benchmark stopped')
            ranking(ids, scores)
            atomic_json(path, row)
        runs[q] = ranking(ids, row['scores'])
        durations.append(row['seconds'])
        print(f'reranking {model.name}: {i + 1}/{len(queries)}', flush=True)
    return runs, {'name': model.name, 'device': row['device'],
                  'effective_model': model._cuda_name if isinstance(model, LocalReranker) and row['device'] == 'cuda' else model.name,
                  'api_cooldown_seconds': api_cooldown if getattr(model, 'provider', None) == 'siliconflow' else 0,
                  'queries': timing(durations),
                  'warm_queries': timing(durations[1:]), 'cache_hits': cache_hits,
                  'request_metrics': getattr(model, 'metrics', [])}


def main():
    parser = argparse.ArgumentParser(description='Public labeled retrieval-component evaluation, independent of application Dev')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--stage', choices=('prepare', 'local', 'all'), default='all')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plan, queries, corpus, candidates, qrels = prepare(args.data, args.output, count=args.count)
    print(f'Frozen plan: {len(queries)} queries, {len(corpus)} documents, {sum(map(len, candidates.values()))} pairs', flush=True)
    if args.stage == 'prepare':
        return
    report_path = args.output / 'results.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {
        'plan_digest': digest(plan), 'scope': plan['scope'], 'results': {},
        'python': platform.python_version(), 'versions': {n: importlib.metadata.version(n)
            for n in ('fastembed', 'onnxruntime-gpu', 'httpx', 'pytrec-eval-terrier')},
        'gpu': subprocess.check_output(['nvidia-smi', '--id=' + os.environ.get('CUDA_VISIBLE_DEVICES', '0'),
             '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True).strip()}
    if report['plan_digest'] != digest(plan):
        raise ValueError('Checkpoint belongs to another frozen plan')
    if 'rerank_local_gpu' in report['results']:
        stats = report['results']['rerank_local_gpu']['performance']
        if stats['device'] != 'cuda':
            raise ValueError('Cached local rerank result did not use the GPU')
        # LocalReranker.name retains its legacy registry label even when CUDA loads FP16.
        stats['effective_model'] = LocalReranker._cuda_name
        stats['model_file'] = LocalReranker._cuda_model_file
        atomic_json(report_path, report)
    local = LocalBGE(args.output / 'models')
    configurations = [('embedding_local_small', local)]
    if args.stage == 'all':
        key = os.environ.get('SILICONFLOW_API_KEY', '')
        if not key:
            raise ValueError('SILICONFLOW_API_KEY must be supplied through the process environment')
        configurations.extend((label, SiliconFlowEmbedding(key, model=model)) for label, model in (
            ('embedding_api_m3', 'BAAI/bge-m3'), ('embedding_api_large_zh', 'BAAI/bge-large-zh-v1.5')))
    configurations.append(('rerank_local_gpu', LocalReranker(local.cache_dir)))
    if args.stage == 'all':
        configurations.append(('rerank_api', SiliconFlowReranker(key)))
    for label, model in configurations:
        try:
            if label in report['results']:
                continue
            function = embedding_run if label.startswith('embedding_') else reranking_run
            runs, stats = function(model, queries, corpus, candidates, args.output)
            metrics = evaluate(qrels, runs)
            report['results'][label] = {'metrics': metrics, 'performance': stats}
            atomic_json(args.output / (label + '-rankings.json'), runs)
            atomic_json(report_path, report)
            print(label + ' ' + json.dumps(metrics['mean']), flush=True)
        except Exception as error:
            # Transport exceptions are already sanitized; do not print arbitrary request/response objects.
            atomic_json(args.output / 'failure.json', {'stage': label, 'error_type': type(error).__name__,
                                                     'safe_reason': getattr(model, 'last_error', None)})
            print('Evaluation stopped at ' + label + ': ' + type(error).__name__, flush=True)
            return 1
        finally:
            close = getattr(model, 'close', None)
            if callable(close):
                close()
    print('Completed: ' + str(report_path), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
