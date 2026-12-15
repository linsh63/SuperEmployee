"""Full-corpus exact dense baseline, using production embedding and reranking providers."""

import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import atomic_json, digest, file_hash, freeze


def load_data(folder):
    import pyarrow.parquet as pq
    folder = Path(folder)
    def rows(name):
        return pq.read_table(folder / (name + '.parquet')).to_pylist()
    def text_map(name):
        data = rows(name)
        result = {}
        for row in data:
            key = row.get('id', row.get('_id'))
            text = row.get('text')
            if not isinstance(key, str) or key in result or not isinstance(text, str):
                raise ValueError('Invalid or duplicate ' + name + ' row')
            result[key] = text
        return result
    corpus, queries = text_map('corpus'), text_map('queries')
    qrels = {q: {} for q in queries}
    for row in rows('qrels'):
        q, d, score = row.get('qid', row.get('query-id')), row.get('pid', row.get('corpus-id')), row['score']
        if q not in queries or d not in corpus or d in qrels[q] or isinstance(score, bool) or int(score) != score:
            raise ValueError('Invalid qrels reference/score')
        qrels[q][d] = int(score)
    if not corpus or not queries or any(not any(s > 0 for s in labels.values()) for labels in qrels.values()):
        raise ValueError('Empty corpus or query without relevant documents')
    return corpus, queries, qrels


def normalized(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError('Invalid embedding matrix')
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError('Zero/non-finite embedding')
    return matrix / norms


def exact_search(queries, documents, ids, *, top_k=100, block_size=4096):
    """No qrels/candidate labels are accepted. All corpus vectors participate."""
    queries = normalized(queries)
    if (len(ids) != len(documents) or len(set(ids)) != len(ids) or top_k < 1 or block_size < 1
            or len(documents.shape) != 2 or documents.shape[1] != queries.shape[1]):
        raise ValueError('Invalid search dimensions or IDs')
    selected = [[] for _ in queries]
    for start in range(0, len(ids), block_size):
        block = normalized(documents[start:start + block_size])
        scores = queries @ block.T
        for i, row in enumerate(scores):
            candidates = selected[i] + [(ids[start + j], float(s)) for j, s in enumerate(row)]
            selected[i] = sorted(candidates, key=lambda x: (-x[1], x[0]))[:top_k]
    return [dict(row) for row in selected]


def encode(model, ids, texts, folder, *, batch_size=32):
    """Content-validated atomic batch cache; original timing is distinct from resume time."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    freeze(folder / 'model.json', {'model': model.name, 'ids_digest': digest(ids),
                                 'texts_digest': digest(texts), 'batch_size': batch_size,
                                 'requested_device': getattr(model, 'requested_device', None)})
    blocks, durations, reused, devices = [], [], 0, set()
    dimensions = None
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        path = folder / (str(start) + '.npz')
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                vectors, seconds = data['vectors'], float(data['seconds'])
                device = str(data['device'])
            reused += 1
        else:
            began = perf_counter()
            vectors = np.asarray(model.embed(batch), dtype=np.float32)
            seconds = perf_counter() - began
            device = getattr(model, 'device', None) or getattr(model, 'provider', 'unknown')
        normalized(vectors)
        if len(vectors) != len(batch) or (dimensions is not None and dimensions != vectors.shape[1]):
            raise ValueError('Invalid embedding batch')
        dimensions = vectors.shape[1]
        if getattr(model, 'requested_device', None) == 'cuda' and device != 'cuda':
            raise ValueError('CUDA baseline did not use CUDA')
        devices.add(device)
        if not path.exists():
            temporary = path.with_suffix('.part')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, vectors=vectors, seconds=seconds, device=device)
            temporary.replace(path)
        blocks.append(vectors)
        durations.append(seconds)
        print(f'encoded {start + len(batch)}/{len(texts)}', flush=True)
    return np.concatenate(blocks), {'batch_seconds': durations, 'cache_hits': reused,
                                   'dimensions': dimensions, 'actual_devices_including_cache': sorted(devices),
                                   'actual_device_this_process': getattr(model, 'device', None)}


def run(data, plan, output, model, *, reranker=None, top_k=100, batch_size=32):
    from evaluation.retrieval_components.protocol import evaluate
    corpus, all_queries, qrels = load_data(data)
    ids = sorted(corpus)
    query_ids = plan['ids']
    began = perf_counter()
    # Query/corpus vectors are kept separate so a query subset cannot change corpus inputs.
    docs, doc_stats = encode(model, ids, [corpus[d] for d in ids], output / 'corpus-vectors', batch_size=batch_size)
    vectors, query_stats = encode(model, query_ids, [all_queries[q] for q in query_ids],
                                 output / 'query-vectors', batch_size=batch_size)
    rankings, search_seconds, traces = {}, [], {}
    for i, q in enumerate(query_ids):
        started = perf_counter()
        initial = exact_search(vectors[i:i + 1], docs, ids, top_k=top_k)[0]
        search_seconds.append(perf_counter() - started)
        rankings[q] = initial
        traces[q] = {'dense_top_ids': list(initial)}
        if reranker is not None:
            candidates = list(initial)
            started = perf_counter()
            scores = list(reranker.rerank(all_queries[q], [corpus[d] for d in candidates]))
            if len(scores) != len(candidates) or not all(math.isfinite(x) for x in scores):
                raise ValueError('Invalid reranker scores')
            rankings[q] = dict(sorted(zip(candidates, map(float, scores)), key=lambda x: (-x[1], x[0])))
            traces[q]['rerank_seconds'] = perf_counter() - started
    metrics = evaluate({q: qrels[q] for q in query_ids}, rankings)
    atomic_json(output / 'rankings.json', rankings)
    atomic_json(output / 'retrieval-trace.json', traces)
    report = {'status': 'completed', 'scope': 'full-corpus dense component, not production hybrid/ACL evaluation',
              'plan_digest': digest(plan), 'corpus_documents': len(ids), 'metrics': metrics,
              'corpus_encoding': doc_stats, 'query_encoding': query_stats,
              'search_seconds': search_seconds,
              'search_p95_seconds': float(np.percentile(search_seconds, 95)),
              'reranker_actual_device': getattr(reranker, 'device', None),
              'elapsed_this_invocation_seconds': perf_counter() - began}
    atomic_json(output / 'results.json', report)
    return report
