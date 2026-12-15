"""Optional Hindsight component adapter using the unmodified official Python SDK.

This evaluates public histories. It is NOT a production authorization adapter.
Each namespace/history has an isolated bank; never point it at a shared business bank.
"""

import importlib.metadata
import math
import os
import re
from time import perf_counter
from urllib.parse import urlsplit

from .common import digest
from .longmemeval import parse_date, read_context


SDK_VERSION = '1.3.2'


def bank_id(namespace, view):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,48}', namespace):
        raise ValueError('Set an explicit experiment namespace')
    return 'se-eval-' + namespace + '-' + digest(view['sessions'])[:32]


class HindsightMemory:
    uses_client_embedder = False
    def __init__(self, client, reader, *, namespace, top_k=16, max_chars=24000,
                 reader_profile='v0', max_tokens=8192, budget='mid',reranker=None,candidate_limit=48,
                 future_policy='reject'):
        if top_k < 1 or max_chars < 1 or max_tokens < 1 or budget not in {'low', 'mid', 'high'}:
            raise ValueError('Invalid Hindsight budget')
        bank_id(namespace, {'sessions': []})
        self.client, self.reader, self.namespace = client, reader, namespace
        self.top_k, self.max_chars = top_k, max_chars
        self.reader_profile, self.max_tokens, self.budget = reader_profile, max_tokens, budget
        self.reranker,self.candidate_limit=reranker,candidate_limit
        if future_policy not in {'reject','official-history'}:
            raise ValueError('Unknown public history time policy')
        self.future_policy=future_policy
        if candidate_limit<top_k:
            raise ValueError('Candidate budget smaller than final memory context')
        self.metadata = {'sdk': 'hindsight-client', 'sdk_version': SDK_VERSION,
                         'namespace': namespace, 'recall_budget': budget, 'recall_max_tokens': max_tokens,
                         'types': ['world', 'experience'], 'mode': 'retain-recall-shared-reader',
                         'scope': 'isolated public history; no production ACL claims',
                         'embedding_role': 'Native server embedding configuration; not the outer benchmark embedder',
                         'consolidation': 'not awaited; observations and reflect excluded',
                         'retry': 'stable document IDs with replace; no exactly-once or free-retry claim'}
        self.metadata['common_reranker']=getattr(reranker,'name',None)
        self.metadata['candidate_limit']=candidate_limit if reranker is not None else None
        self.metadata['history_time_policy']=future_policy

    def answer(self, view):
        bank = bank_id(self.namespace, view)
        cutoff = parse_date(view['question_date'])
        if not view['sessions'] or (self.future_policy=='reject' and
                                   any(parse_date(s['date']) > cutoff for s in view['sessions'])):
            raise ValueError('Missing history or future session')
        documents, items = {}, []
        for session in view['sessions']:
            doc = 'session-' + digest(session)
            documents[doc] = session
            content = '\n\n'.join(m['role'] + ': ' + m['content'] for m in session['messages'])
            items.append({'content': content, 'timestamp': parse_date(session['date']).isoformat(),
                          'document_id': doc, 'update_mode': 'replace',
                          'context': 'Conversation transcript: preserve speaker attribution; assistant suggestions are not user actions.',
                          'metadata': {'session_id': session['id'], 'date': session['date']}})
        began = perf_counter()
        retained = self.client.retain_batch(bank_id=bank, items=items, retain_async=False)
        retain_seconds = perf_counter() - began
        if not retained.success or retained.var_async or retained.items_count != len(items):
            raise ValueError('Retain did not synchronously complete all history items')
        began = perf_counter()
        recalled = self.client.recall(bank_id=bank, query=view['question'],
            query_timestamp=cutoff.isoformat(), types=['world', 'experience'],
            max_tokens=self.max_tokens, budget=self.budget)
        recall_seconds = perf_counter() - began
        facts=list(recalled.results)
        for fact in facts:
            if (fact.document_id not in documents or fact.type not in {'world','experience'}
                    or not isinstance(fact.text,str) or not fact.text.strip()):
                raise ValueError('Recall returned invalid or unattributed evidence')
        rerank_seconds=0
        if self.reranker is not None and facts:
            facts=facts[:self.candidate_limit]
            began=perf_counter()
            scores=list(self.reranker.rerank(view['question'],[fact.text for fact in facts]))
            if len(scores)!=len(facts) or not all(math.isfinite(score) for score in scores):
                raise ValueError('Invalid common memory reranker output')
            facts=[fact for _,fact in sorted(zip(scores,facts),key=lambda pair:(-pair[0],pair[1].id))]
            rerank_seconds=perf_counter()-began
        contexts, used = [], 0
        for fact in facts:
            if fact.document_id not in documents or fact.type not in {'world', 'experience'}:
                raise ValueError('Recall returned unattributed or out-of-bank evidence')
            if not isinstance(fact.text, str) or not fact.text.strip():
                raise ValueError('Empty recalled memory')
            session = documents[fact.document_id]
            if len(contexts) >= self.top_k or used >= self.max_chars:
                continue
            text = ('Derived memory (' + fact.type + '; source date ' + session['date'] + '): ' + fact.text)
            truncated = len(text) > self.max_chars - used
            text = text[:self.max_chars - used]
            contexts.append({'session_id': session['id'], 'date': session['date'], 'text': text,
                             'memory_id': fact.id, 'document_id': fact.document_id,
                             'truncated': truncated})
            used += len(text)
        result = read_context(view, contexts, self.reader, reader_profile=self.reader_profile,
                              max_chars=self.max_chars)
        result['memory'] = {'bank_id': bank, 'retained_sessions': len(items),
                            'recalled_facts': len(recalled.results), 'injected_facts': len(contexts),
                            'retain_usage': (retained.usage.model_dump() if retained.usage is not None else None),
                            'cost_note': 'SDK retain usage plus Reader usage; recall/consolidation server costs require server-side accounting'}
        result['performance'].update(retain_seconds=retain_seconds, recall_seconds=recall_seconds,
                                     common_rerank_seconds=rerank_seconds,context_chars=used)
        return result

    def close(self):
        self.client.close()


def create(*, embedder, reader, top_k, max_chars, reader_profile='v0'):
    # The public adapter does not replace Hindsight's embedding, extraction or retrieval code.
    # Its internal model/configuration must be frozen separately when starting the server.
    from hindsight_client import Hindsight
    if importlib.metadata.version('hindsight-client') != SDK_VERSION:
        raise ValueError('Install the pinned Hindsight SDK')
    endpoint = os.environ.get('HINDSIGHT_URL', 'http://127.0.0.1:8888').rstrip('/')
    parts = urlsplit(endpoint)
    if (parts.scheme not in {'http', 'https'} or not parts.hostname or parts.username
            or parts.password or parts.query or parts.fragment):
        raise ValueError('Use an API endpoint without embedded credentials')
    namespace = os.environ.get('HINDSIGHT_EVAL_NAMESPACE', '')
    bank_id(namespace, {'sessions': []})
    timeout = int(os.environ.get('HINDSIGHT_TIMEOUT', '300'))
    if not 1 <= timeout <= 900:
        raise ValueError('Invalid Hindsight timeout')
    client = Hindsight(base_url=endpoint, api_key=os.environ.get('HINDSIGHT_API_KEY') or None,
                       timeout=timeout, max_attempts=1, user_agent='superemployee-evaluation/0.1')
    instance = HindsightMemory(client, reader, namespace=namespace, top_k=top_k, max_chars=max_chars,
                               reader_profile=reader_profile)
    instance.metadata['endpoint_sha256'] = digest(endpoint)
    return instance
