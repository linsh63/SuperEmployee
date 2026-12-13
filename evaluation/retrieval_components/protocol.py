from hashlib import sha256
import json
import math
from pathlib import Path

SEED = 'superemployee-retrieval-components-v1'
MEASURES = {'map_cut_1000', 'ndcg_cut_10', 'recall_10', 'recall_100', 'recip_rank'}


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':')).encode()).hexdigest()


def select_queries(ids, count):
    ids = list(ids)
    if len(ids) != len(set(ids)) or not 1 <= count <= len(ids):
        raise ValueError('Invalid query population or sample size')
    return sorted(ids, key=lambda q: sha256((SEED + '\0' + q).encode()).hexdigest())[:count]


def ranking(ids, scores):
    scores = list(scores)
    if len(ids) != len(scores) or len(set(ids)) != len(ids) or not all(math.isfinite(s) for s in scores):
        raise ValueError('Incomplete or invalid ranking')
    return dict(sorted(zip(ids, map(float, scores)), key=lambda pair: (-pair[1], pair[0])))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def freeze(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError('Frozen evaluation plan changed; use a new output directory')
    else:
        atomic_json(path, value)


def evaluate(qrels, runs, *, evaluator=None):
    if set(qrels) != set(runs) or any(not runs[qid] for qid in qrels):
        raise ValueError('Missing queries; failed requests must not disappear from metrics')
    if evaluator is None:
        import pytrec_eval
        evaluator = pytrec_eval.RelevanceEvaluator
    per_query = evaluator(qrels, MEASURES).evaluate(runs)
    if set(per_query) != set(qrels):
        raise ValueError('Official evaluator omitted queries')
    names = sorted(next(iter(per_query.values())))
    return {'queries': len(qrels), 'mean': {name: sum(row[name] for row in per_query.values()) / len(qrels)
                                          for name in names}, 'per_query': per_query}


def prepare(data, output, *, count=100):
    """Read pinned MTEB parquet files; never select candidates using relevance labels."""
    import pyarrow.parquet as pq
    data, output = Path(data), Path(output)
    manifest = json.loads((data / 'download-manifest.json').read_text())
    for entry in manifest['files']:
        with (data / entry['file']).open('rb') as stream:
            from hashlib import file_digest
            actual = file_digest(stream, 'sha256').hexdigest()
        if actual != entry['sha256']:
            raise ValueError('Dataset checksum mismatch: ' + entry['file'])
    queries = {r['_id']: r['text'] for r in pq.read_table(data / 't2-queries.parquet').to_pylist()}
    ids = select_queries(queries, count)
    selected = set(ids)
    candidates = {r['query-id']: r['corpus-ids'] for r in
                  pq.read_table(data / 't2-candidates.parquet').to_pylist() if r['query-id'] in selected}
    # Upstream IDs encode positive/negative classes; shuffle independently before inference.
    candidates = {q: sorted(candidates[q], key=lambda d: digest([SEED, q, d])) for q in ids}
    wanted = {d for docs in candidates.values() for d in docs}
    corpus = {}
    for batch in pq.ParquetFile(data / 't2-corpus.parquet').iter_batches(batch_size=4096):
        for r in batch.to_pylist():
            if r['_id'] in wanted:
                corpus[r['_id']] = '\n'.join(s.strip() for s in (r.get('title') or '', r['text']) if s.strip())
    if set(corpus) != wanted:
        raise ValueError('Missing candidate documents')
    qrels = {q: {} for q in ids}
    for r in pq.read_table(data / 't2-qrels.parquet').to_pylist():
        q = r['query-id']
        if q in selected:
            qrels[q][r['corpus-id']] = int(r['score'])
    if any(set(qrels[q]) != set(candidates[q]) or not any(qrels[q].values()) for q in ids):
        raise ValueError('Official candidates and complete relevance labels do not match')
    # Common input view for all models. No model-specific prefix or label is sent.
    truncated = sum(len(s) > 256 for s in corpus.values())
    corpus = {d: s[:256] for d, s in corpus.items()}
    queries = {q: queries[q][:64] for q in ids}
    plan = {'protocol': SEED, 'dataset': manifest, 'query_ids': ids, 'candidates': candidates,
            'input_digest': digest([queries, corpus]), 'qrels_digest': digest(qrels),
            'query_char_limit': 64, 'document_char_limit': 256,
            'truncated_documents': truncated, 'documents': len(corpus),
            'scope': 'T2Reranking dev deterministic subset, official per-query candidate pools',
            'models': ['local:BAAI/bge-small-zh-v1.5', 'siliconflow:BAAI/bge-m3',
                       'siliconflow:BAAI/bge-large-zh-v1.5', 'local:BAAI/bge-reranker-v2-m3-fp16',
                       'siliconflow:BAAI/bge-reranker-v2-m3'],
            'measures': sorted(MEASURES), 'license': 'Not specified by upstream dataset; raw data not redistributed'}
    freeze(output / 'plan.json', plan)
    return plan, queries, corpus, candidates, qrels
