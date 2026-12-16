"""Transactional three-way write admission; raw source import remains independent."""
import json
import os
from time import time

from harness.backend.store import StoreError, identifier
from harness.qa.chunking import chunk_document
from .admission import Assessment, Claim, PROMPT_VERSION, WRITE_PROMPT, aggregate, fingerprint, identity, validate_assessment
from .context import collect_context
from .intake import enqueue_source
from .reviews import ReviewService
from . import baseline
from . import layered


class WritingService:
    def __init__(self, store, model, *, clock=time, admission_mode=None):
        self.store,self.model,self.clock = store,model,clock
        self.admission_mode=admission_mode if admission_mode is not None else os.environ.get('HARNESS_WRITE_ADMISSION_MODE','baseline')
        if self.admission_mode not in {'baseline','three_way','layered'}:
            raise ValueError('Unknown write admission mode')
        self.reviews = ReviewService(store,clock=clock)

    def submit(self, actor, source_id):
        with self.store.database.connect(write=True) as connection:
            self.store._source(connection,actor,source_id)
            enqueue_source(connection,source_id)
            if connection.execute('SELECT 1 FROM write_intakes WHERE source_id=?',(source_id,)).fetchone() is None:
                raise StoreError(422,'team_source_required')
        return self.status(actor,source_id)

    def _dependencies(self, connection, actor, source_id):
        for dep in connection.execute('SELECT * FROM write_context_dependencies WHERE source_id=?',(source_id,)):
            source = self.store._source(connection,actor,dep['dependency_id'])
            if source['status']!='ready' or source['digest']!=dep['dependency_digest']:
                raise StoreError(404,'not_found')

    def status(self, actor, source_id):
        with self.store.database.connect() as connection:
            self.store._source(connection,actor,source_id)
            row = connection.execute('SELECT * FROM write_intakes WHERE source_id=?',(source_id,)).fetchone()
            if row is None:
                raise StoreError(404,'not_found')
            self._dependencies(connection,actor,source_id)
            result = json.loads(row['result'] or '{}') if row['status']=='completed' else {}
            return {**{key:row[key] for key in ('source_id','project_id','status','attempts','error','queued_at','completed_at')},
                    'admission':result.get('admission'),'missing_context':result.get('missing_context',[]),
                    'units':result.get('units',[]),'review_ids':result.get('review_ids',[]),
                    'candidate_count':result.get('candidate_count',0),'state_requests':result.get('state_requests',[]),
                    'context_state':'waiting' if result.get('missing_context') else None,
                    'prompt_version':result.get('prompt_version'),'admission_mode':result.get('admission_mode')}

    def retry(self, actor, source_id):
        return self._requeue(actor,source_id,context_only=False)

    def recheck(self, actor, source_id):
        return self._requeue(actor,source_id,context_only=True)

    def _requeue(self, actor, source_id, *, context_only):
        with self.store.database.connect(write=True) as connection:
            source = self.store._source(connection,actor,source_id)
            row = connection.execute('SELECT * FROM write_intakes WHERE source_id=?',(source_id,)).fetchone()
            waiting = row and row['status']=='completed' and json.loads(row['result'] or '{}').get('missing_context')
            if row is None or (not waiting if context_only else row['status']!='failed'):
                raise StoreError(409,'write_not_waiting_context' if context_only else 'write_not_failed')
            if source['digest']!=row['source_digest']:
                raise StoreError(409,'write_source_changed')
            connection.execute("UPDATE write_intakes SET status='queued',actor_id=?,error=NULL WHERE source_id=?",
                               (actor['id'],source_id))
        return {'source_id':source_id,'status':'queued'}

    def _claim(self):
        with self.store.database.connect(write=True) as connection:
            connection.execute("""UPDATE write_intakes SET status='failed',error='write_lease_expired',
                lease_token=NULL,lease_until=NULL WHERE status='running' AND lease_until<=?""",(self.clock(),))
            row = connection.execute("""UPDATE write_intakes SET status='running',attempts=attempts+1,
                lease_token=?,lease_until=? WHERE source_id=(SELECT w.source_id FROM write_intakes w
                JOIN sources s ON s.id=w.source_id WHERE w.status='queued' AND s.status='ready'
                ORDER BY w.queued_at,w.source_id LIMIT 1) RETURNING *""",(identifier(),self.clock()+300)).fetchone()
            return dict(row) if row else None

    def _read(self, connection, job):
        actor = self.store.actor_by_id(connection,job['actor_id'])
        source = self.reviews._source(connection,actor,job['team_id'],job['source_id'])
        if source['digest']!=job['source_digest']:
            raise StoreError(409,'write_source_changed')
        return actor,source,self.store.blobs.path(source['digest']).read_text(encoding='utf-8')

    def _existing(self, connection, actor, project_id, statement, source_visibility):
        for row in connection.execute("SELECT id,statement FROM schedule_reviews WHERE project_id=? AND status='pending' ORDER BY queued_at,id",(project_id,)):
            if identity(row['statement'])!=identity(statement):
                continue
            try:
                review,original = self.reviews._read(connection,actor,row['id'])
                if original['visibility']==source_visibility:
                    return review['id']
            except StoreError:
                continue
        return None

    def process_next(self):
        if self.reviews.reconcile_next():
            return True
        if self.model is None:
            return False
        job = self._claim()
        if job is None:
            return False
        previous=json.loads(job.get('result') or '{}')
        mode=self.admission_mode
        if job['attempts']>1:
            if previous.get('admission_mode') in {'baseline','three_way','layered'}:
                mode=previous['admission_mode']
            elif previous.get('prompt_version')==PROMPT_VERSION:
                mode='three_way'
        policy=layered if mode=='layered' else baseline if mode=='baseline' else None
        prompt=policy.WRITE_PROMPT if policy else WRITE_PROMPT
        prompt_version=policy.PROMPT_VERSION if policy else PROMPT_VERSION
        units,calls,dependencies,payloads = [],[],{},[]
        failure = None
        try:
            with self.store.database.connect() as connection:
                actor,source,body = self._read(connection,job)
                segment = connection.execute("""SELECT g.kind,g.method FROM source_projections p
                    JOIN segments g ON g.id=p.segment_id WHERE p.source_id=? AND p.retired=0""",(job['source_id'],)).fetchone()
            known_fact = segment and segment['kind']=='fact' and segment['method']!='source_binding'
            if len(body)>100000:
                raise StoreError(422,'write_source_too_large')
            for part in chunk_document(body,filename=source['name']):
                target = body[part.char_start:part.char_end]
                with self.store.database.connect() as connection:
                    actor,source,_ = self._read(connection,job)
                    if known_fact:
                        payload,used={'text':target},{}
                    elif policy:
                        payload,used=policy.payload(target),{}
                    else:
                        payload,used=collect_context(self.store,self.reviews,connection,actor,source,target,
                            now=self.clock(),previous=body[:part.char_start])
                dependencies.update(used)
                if known_fact:
                    outcomes = [{'admission':'no_review','kind':'fact','quote':target,'reason':'复用已确定的普通事实分类',
                                 'claim':None,'missing_context':[],'existing_review_id':None}]
                else:
                    raw,usage = self.model.complete_json('assess_write',prompt,payload,max_tokens=1800 if mode=='baseline' else 2400 if mode=='layered' else 2800)
                    calls.append(usage)
                    outcomes = policy.validate_assessment(raw,payload) if policy else validate_assessment(raw,payload)
                payloads.append({'input_sha256':fingerprint(payload),'context_source_ids':sorted(used),
                                 'target_start':part.char_start,'target_end':part.char_end,
                                 'review_snapshots':payload.get('supplied_reviews',[]),
                                 'rule_snapshots':payload.get('supplied_rules',[])})
                for outcome in outcomes:
                    outcome['target_start'],outcome['target_end'] = part.char_start,part.char_end
                    if not any(old['quote']==outcome['quote'] and old['claim']==outcome['claim'] for old in units):
                        units.append(outcome)
                with self.store.database.connect(write=True) as connection:
                    changed = connection.execute("""UPDATE write_intakes SET lease_until=? WHERE source_id=?
                        AND status='running' AND lease_token=?""",(self.clock()+300,job['source_id'],job['lease_token'])).rowcount
                    if not changed:
                        raise StoreError(409,'write_lease_expired')
        except Exception as error:
            failure = error.code if isinstance(error,StoreError) else str(error) if isinstance(error,ValueError) and str(error) in {'write_quote_invalid','write_target_incomplete'} else 'write_analysis_failed'
        with self.store.database.connect(write=True) as connection:
            lease = connection.execute('SELECT status,lease_token FROM write_intakes WHERE source_id=?',(job['source_id'],)).fetchone()
            if lease['status']!='running' or lease['lease_token']!=job['lease_token']:
                return True
            ids = []
            if failure is None:
                try:
                    connection.execute('SAVEPOINT write_finalize')
                    actor,source,_ = self._read(connection,job)
                    if mode=='layered':
                        dependencies.update(layered.resolve_state_requests(self.store,self.reviews,connection,actor,source,units))
                    for key,digest in dependencies.items():
                        current = self.store._source(connection,actor,key)
                        if current['digest']!=digest or current['status']!='ready':
                            raise StoreError(409,'write_context_changed')
                    for payload in payloads:
                        for old in payload['rule_snapshots']:
                            from harness.backend.knowledge import active_version
                            active,args = active_version('p',(self.store.database.revision(connection),self.clock()))
                            current = connection.execute(f'''SELECT p.version_id FROM knowledge_publications p
                                WHERE p.project_id=? AND p.rule_key=? AND {active}''',
                                (source['project_id'],old['rule_key'],*args)).fetchone()
                            if current is None or current['version_id']!=old['id']:
                                raise StoreError(409,'write_context_changed')
                        for old in payload['review_snapshots']:
                            current,_ = self.reviews._read(connection,actor,old['id'])
                            if current['status']!=old['status'] or current['content_digest']!=old['content_digest']:
                                raise StoreError(409,'write_context_changed')
                    for outcome in units:
                        if outcome['admission']=='needs_context':
                            continue
                        if outcome['admission']=='review' or outcome['kind']=='duplicate':
                            claim = outcome['claim']
                            existing = self._existing(connection,actor,source['project_id'],claim['statement'],source['visibility'])
                            if existing:
                                self.reviews.append_evidence(connection,actor,existing,source['id'],outcome['quote'])
                                ids.append(existing)
                                outcome['action'],outcome['existing_review_id'] = 'append_evidence',existing
                                outcome['admission'],outcome['kind'] = 'no_review','duplicate'
                            elif outcome['kind']=='duplicate':
                                outcome['admission'],outcome['missing_context'] = 'needs_context',['review_identity']
                            else:
                                new = self.reviews.create_in_transaction(connection,actor,job['team_id'],job['source_id'],
                                    {**{k:claim[k] for k in ('statement','subject','rule_key')},'quote':outcome['quote']},dependencies=dependencies)
                                ids.append(new);outcome['action'] = 'create_review'
                    connection.execute('DELETE FROM write_context_dependencies WHERE source_id=?',(job['source_id'],))
                    connection.executemany('INSERT INTO write_context_dependencies VALUES (?,?,?)',
                        [(job['source_id'],key,digest) for key,digest in dependencies.items()])
                    connection.execute('RELEASE write_finalize')
                except StoreError as error:
                    connection.execute('ROLLBACK TO write_finalize');connection.execute('RELEASE write_finalize')
                    failure = error.code
            missing = list(dict.fromkeys(value for outcome in units for value in outcome['missing_context']))
            result = {'policy':'low_autonomy','prompt_version':prompt_version,'admission_mode':mode,'source_digest':job['source_digest'],
                      'candidate_count':sum(u['claim'] is not None for u in units),
                      'state_requests':[u['state_request'] for u in units if u.get('state_request')],
                      'admission':aggregate(units) if units and not failure else None,'missing_context':missing,
                      'review_ids':sorted(set(ids)) if not failure else [],'usage':calls,'units':units,'inputs':payloads,
                      'project_binding_used':True}
            encoded = json.dumps(result,ensure_ascii=False)
            connection.execute("""UPDATE write_intakes SET status=?,completed_at=?,error=?,result=?,
                lease_token=NULL,lease_until=NULL WHERE source_id=?""",
                ('failed' if failure else 'completed',self.clock(),failure,encoded,job['source_id']))
            connection.execute('INSERT INTO write_admission_runs VALUES (?,?,?,?,?)',
                (job['source_id'],job['attempts'],job['source_digest'],encoded,self.clock()))
        self.store.cache.invalidate()
        return True
