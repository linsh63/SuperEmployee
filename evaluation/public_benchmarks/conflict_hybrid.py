"""Inject once, query many: label-blind line chunks, BM25+dense RRF and reranking."""

import math
from pathlib import Path
import re
from time import perf_counter

from .common import digest


def chunk_context(context, chunk_chars=1200):
    """Lossless contiguous ranges; complete numbered facts keep their original serials.

    Long individual lines are split into bounded ranges without dropping characters.
    No fact extraction, rewriting, recency filtering, Gold or metadata is used.
    """
    if not isinstance(context, str) or not context.strip() or type(chunk_chars) is not int or chunk_chars < 32:
        raise ValueError('Invalid context/chunk budget')
    chunks, start, end = [], 0, 0
    for line in context.splitlines(keepends=True):
        if end > start and end - start + len(line) > chunk_chars:
            chunks.append({'text': context[start:end], 'char_start': start, 'char_end': end})
            start = end
        while len(line) > chunk_chars:
            end += chunk_chars
            chunks.append({'text': context[start:end], 'char_start': start, 'char_end': end})
            start = end
            line = line[chunk_chars:]
        end += len(line)
    if end > start:
        chunks.append({'text': context[start:end], 'char_start': start, 'char_end': end})
    if ''.join(c['text'] for c in chunks) != context:
        raise ValueError('Chunking lost original context')
    return [{'id': f'c-{i:08d}', **chunk} for i, chunk in enumerate(chunks)]


def tokenize(text):
    return re.findall(r'[a-z0-9]+', text.casefold()) or ['empty']


class HybridIndex:
    """One corpus embedding/BM25 construction per context, shared by every question.

    Optional on-disk vector batches are content/model-validated by the existing encoder
    cache, so a resumed query never re-embeds a completed 262K context.
    """

    def __init__(self, context, embedder, reranker, *, chunk_chars=1200, batch_size=32, cache=None):
        import numpy as np
        from rank_bm25 import BM25Okapi
        from .retrieval import encode, normalized
        if type(batch_size) is not int or batch_size < 1 or reranker is None:
            raise ValueError('Local embedding, reranking and a positive batch size are required')
        began = perf_counter()
        self.embedder, self.reranker = embedder, reranker
        self.chunks = chunk_context(context, chunk_chars)
        self.ids = [c['id'] for c in self.chunks]
        texts = [c['text'] for c in self.chunks]
        self.lexical = BM25Okapi([tokenize(t) for t in texts], k1=1.5, b=.75, epsilon=.25)
        if cache is not None:
            vectors, cached = encode(embedder, self.ids, texts, Path(cache) / digest(context), batch_size=batch_size)
        else:
            vectors = []
            for start in range(0, len(texts), batch_size):
                batch = np.asarray(embedder.embed(texts[start:start + batch_size]), dtype=np.float32)
                normalized(batch)
                if len(batch) != len(texts[start:start + batch_size]):
                    raise ValueError('Wrong embedding batch length')
                vectors.extend(batch)
            vectors, cached = np.asarray(vectors, dtype=np.float32), None
        self.vectors = normalized(vectors)
        self.stats = {'context_chars': len(context), 'chunks': len(self.chunks),
                      'index_seconds': perf_counter() - began, 'vector_cache': cached,
                      'embedding_device': getattr(embedder, 'device', None)}

    def search(self, question, *, top_k=16, candidate_limit=48, max_chars=24000):
        import numpy as np
        from harness.backend import create_app  # noqa: F401; retain package import order
        from harness.qa.retrieval import reciprocal_rank_fusion
        from .retrieval import exact_search
        if not isinstance(question, str) or not question.strip() or not 1 <= top_k <= candidate_limit or max_chars < 1:
            raise ValueError('Invalid query/search budgets')
        began = perf_counter()
        q = np.asarray(self.embedder.embed([question]), dtype=np.float32)
        if len(q) != 1:
            raise ValueError('Wrong query embedding count')
        dense = exact_search(q, self.vectors, self.ids, top_k=candidate_limit)[0]
        lexical = self.lexical.get_scores(tokenize(question))
        if not np.isfinite(lexical).all():
            raise ValueError('Nonfinite BM25 scores')
        order = sorted(range(len(self.ids)), key=lambda i: (-float(lexical[i]), self.ids[i]))[:candidate_limit]
        lexical_ids = [self.ids[i] for i in order]
        candidates = reciprocal_rank_fusion([list(dense), lexical_ids], candidate_limit)
        by_id = dict(zip(self.ids, self.chunks))
        cross = list(self.reranker.rerank(question, [by_id[key]['text'] for key in candidates]))
        if len(cross) != len(candidates) or any(not math.isfinite(s) for s in cross):
            raise ValueError('Invalid cross encoder scores')
        ranked = sorted(zip(candidates, cross), key=lambda x: (-x[1], x[0]))
        selected, used = [], 0
        for key, score in ranked[:top_k]:
            chunk = by_id[key]
            # Do not cut a numbered fact to fill the final few characters of a budget.
            separator_chars = 2 if selected else 0
            if used + separator_chars + len(chunk['text']) > max_chars:
                continue
            selected.append({**chunk, 'score': float(score)})
            used += separator_chars + len(chunk['text'])
        if not selected:
            raise ValueError('No whole chunk fits the context budget')
        index = {key: i for i, key in enumerate(self.ids)}
        diagnostics = {'dense_top': [{'id': k, 'score': v} for k, v in dense.items()],
                       'bm25_top': [{'id': k, 'score': float(lexical[index[k]])} for k in lexical_ids],
                       'rrf_top_ids': candidates,
                       'rerank_top': [{'id': k, 'score': float(v)} for k, v in ranked],
                       'retrieval_seconds': perf_counter() - began, 'context_chars': used,
                       'rerank_device': getattr(self.reranker, 'device', None)}
        return selected, diagnostics
