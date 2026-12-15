"""Shared history baseline and resumable accounting for controlled memory experiments."""

import json
import math
from pathlib import Path
import re
from time import perf_counter
from types import SimpleNamespace

from .common import atomic_json, digest, freeze


def history_chunks(view):
    from harness.backend import create_app  # noqa: F401
    from harness.qa.chunking import chunk_document
    chunks=[]
    for session in view['sessions']:
        text='# Conversation\nDate: '+session['date']+'\n\n'+'\n\n'.join(
            message['role']+': '+message['content'] for message in session['messages'])
        chunks.extend({'session_id':session['id'],'date':session['date'],'text':part.body}
                      for part in chunk_document(text,filename='history.md'))
    if not chunks:
        raise ValueError('No history chunks')
    return chunks


def hybrid_context(view,embedder,reranker,*,top_k=16,max_chars=24000,candidate_limit=48):
    import numpy as np
    from rank_bm25 import BM25Okapi
    from harness.qa.retrieval import reciprocal_rank_fusion
    from .retrieval import exact_search
    if not 1<=top_k<=candidate_limit or max_chars<1:
        raise ValueError('Invalid shared retrieval budget')
    began=perf_counter()
    chunks=history_chunks(view)
    texts=[chunk['text'] for chunk in chunks]
    vectors=[]
    for start in range(0,len(texts),32):
        vectors.extend(embedder.embed(texts[start:start+32]))
    query=embedder.embed([view['question']])
    ids=[f'c-{i:08d}' for i in range(len(chunks))]
    dense=exact_search(np.asarray(query),np.asarray(vectors),ids,top_k=candidate_limit)[0]
    tokenize=lambda value: re.findall(r'[a-z0-9]+',value.casefold())
    corpus=[tokenize(text) or ['empty'] for text in texts]
    bm25=BM25Okapi(corpus,k1=1.5,b=.75,epsilon=.25)
    scores=bm25.get_scores(tokenize(view['question']))
    lexical=[ids[i] for i in sorted(range(len(ids)),key=lambda i:(-float(scores[i]),ids[i]))[:candidate_limit]]
    candidates=reciprocal_rank_fusion([list(dense),lexical],candidate_limit)
    index=dict(zip(ids,chunks))
    before_rerank=perf_counter()
    cross=list(reranker.rerank(view['question'],[index[key]['text'] for key in candidates]))
    if len(cross)!=len(candidates) or not all(math.isfinite(value) for value in cross):
        raise ValueError('Invalid common reranker output')
    ranked=sorted(zip(candidates,cross),key=lambda item:(-item[1],item[0]))[:top_k]
    result,used=[],0
    for key,score in ranked:
        if used>=max_chars: break
        part=index[key]
        text=part['text'][:max_chars-used]
        result.append({**part,'text':text,'score':float(score),'truncated':len(text)!=len(part['text'])})
        used+=len(text)
    return result,{'history_chunks':len(chunks),'candidate_count':len(candidates),
                  'history_retrieval_seconds':perf_counter()-began,'common_rerank_seconds':perf_counter()-before_rerank,
                  'context_chars':used,'actual_embedding_device':getattr(embedder,'device',None),
                  'actual_rerank_device':getattr(reranker,'device',None),
                  'scope':'Original chunks, BM25+dense RRF, shared cross-encoder; no Gold-guided indexing'}


def retention_budget_tokens(usage):
    """Pinned Hindsight total excludes thoughts; cached tokens are already input.

    None means usage is unknown or malformed, never zero-cost ingestion. This
    normalizes the official SDK response without changing that response or SDK.
    """
    if not isinstance(usage, dict):
        return None
    total, thoughts = usage.get('total_tokens'), usage.get('thoughts_tokens', 0)
    if any(type(value) is not int or value < 0 for value in (total, thoughts)):
        return None
    for key in ('input_tokens', 'output_tokens', 'cached_tokens'):
        if key in usage and (type(usage[key]) is not int or usage[key] < 0):
            return None
    if ('input_tokens' in usage and 'output_tokens' in usage
            and total != usage['input_tokens'] + usage['output_tokens']):
        return None
    if ('cached_tokens' in usage and 'input_tokens' in usage
            and usage['cached_tokens'] > usage['input_tokens']):
        return None
    return total + thoughts


class RetentionLedger:
    """Session-by-session official retains, with input/cost hashes and no hidden write retry.

    Durable successes skip re-ingestion only within the same frozen server/database experiment.
    A failed/uncertain native write stops the experiment and requires explicit review.
    The token cap includes thoughts and is checked between sessions; a single
    in-flight session may exceed it. Unknown usage blocks further paid writes.
    """
    def __init__(self,client,root,*,max_total_tokens):
        if type(max_total_tokens) is not int or max_total_tokens < 1:
            raise ValueError('Retention token budget must be a positive integer')
        self.client,self.root,self.cap=client,Path(root),max_total_tokens
        self.root.mkdir(parents=True,exist_ok=True)
        self.total_tokens=0
        self.unknown_usage=False
        self.uncertain_write=False
        for path in self.root.glob('*/*.json'):
            row=json.loads(path.read_text())
            accounted=retention_budget_tokens(row.get('usage'))
            if accounted is None:
                self.unknown_usage=True
            else:
                self.total_tokens+=accounted
            if row.get('status')!='completed':
                self.uncertain_write=True

    def retain_batch(self,*,bank_id,items,retain_async=False,**kw):
        if retain_async or kw:
            raise ValueError('The frozen experiment uses only synchronous per-document retains')
        folder=self.root/digest(bank_id)
        folder.mkdir(exist_ok=True)
        self.client.create_bank(bank_id=bank_id,enable_observations=False)
        usages=[]
        cached=0
        for number,item in enumerate(items,1):
            doc=item['document_id']
            path=folder/(digest(doc)+'.json')
            fingerprint=digest(item)
            if path.exists():
                row=json.loads(path.read_text())
                if row['input_digest']!=fingerprint or row['status']!='completed':
                    raise RuntimeError('Retention record changed or earlier write uncertain; review before retry')
                cached+=1
            else:
                if self.unknown_usage or self.uncertain_write:
                    raise RuntimeError('Retention cost or remote write uncertain; review before more paid writes')
                if self.total_tokens>=self.cap:
                    raise RuntimeError('Frozen total retention token budget reached')
                began=perf_counter()
                try:
                    response=self.client.retain_batch(bank_id=bank_id,items=[item],retain_async=False)
                    if not response.success or response.var_async or response.items_count!=1:
                        raise ValueError('Native retain incomplete')
                    usage=response.usage.model_dump() if response.usage is not None else None
                    row={'status':'completed','document_id':doc,'bank_id':bank_id,'input_digest':fingerprint,
                         'usage':usage,'seconds':perf_counter()-began}
                except Exception as error:
                    self.uncertain_write=True
                    self.unknown_usage=True
                    atomic_json(path,{'status':'failed','document_id':doc,'bank_id':bank_id,
                        'input_digest':fingerprint,'error_type':type(error).__name__,'seconds':perf_counter()-began})
                    raise RuntimeError('Native retention failed; recorded without credentials') from None
                atomic_json(path,row)
                accounted=retention_budget_tokens(usage)
                if accounted is None:
                    self.unknown_usage=True
                    raise RuntimeError('Native retain succeeded but usage is unknown; preserved and stopped for review')
                self.total_tokens+=accounted
                print(f'retained session {number}/{len(items)}; cumulative known tokens including thoughts {self.total_tokens}',flush=True)
            if retention_budget_tokens(row.get('usage')) is None:
                raise RuntimeError('Completed retention usage unknown; review before continuing')
            usages.append(row['usage'])
        known=all(usage is not None and type(usage.get('total_tokens')) is int for usage in usages)
        aggregate=({key:sum(usage.get(key,0) for usage in usages) for key in
                    ('input_tokens','output_tokens','total_tokens','cached_tokens','thoughts_tokens')}
                   if known else None)
        return SimpleNamespace(success=True,var_async=False,items_count=len(items),cached_documents=cached,
            usage=SimpleNamespace(model_dump=lambda:aggregate) if aggregate is not None else None)

    def recall(self,**kw):
        return self.client.recall(**kw)

    def close(self):
        # The orchestrator owns the native SDK connection and its lifetime.
        pass
