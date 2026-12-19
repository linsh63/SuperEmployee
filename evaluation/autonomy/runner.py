"""Project-local Harness²-style online adaptation protocol, not an official benchmark."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import json
import os
import shutil
import sqlite3
import subprocess

from harness.backend import create_app
from harness.backend.store import StoreError
from harness.autonomy.replay import PolicyService
from harness.operating_memory.extractor import EXTRACTION_PROMPT

PHASES = ('cold', 'middle', 'mature')
ARMS = ('A', 'B', 'C', 'D_auto', 'D_full_access')
CLAIM_PROMPT = '''从业务原文提取本次变更，返回 JSON {"subject":"规则主体", "statement":"原文中直接支持的陈述句", "quote":"逐字原文引文"}。只使用给定原文，保留条件，不判断审批权限。subject 使用给定主题以便与原有规则对齐。'''
DEV_FILES = ('evaluation/m3/sources/recall-v1.md', 'evaluation/m3/sources/collab-v1.md')


@contextmanager
def environment():
    keys = {'HARNESS_BOT_AUTOMATION_ENABLED':'1', 'HARNESS_OPERATING_MEMORY_AUTO_EXTRACT':'0',
            'HARNESS_CHAT_MEMORY_CONTEXT':'0', 'HARNESS_WRITE_ADMISSION_MODE':'baseline'}
    previous = {k:os.environ.get(k) for k in keys}
    os.environ.update(keys)
    try:
        yield
    finally:
        for key,value in previous.items():
            if value is None: os.environ.pop(key,None)
            else: os.environ[key]=value


def stream(repo, per_project=4):
    if not 3 <= per_project <= 8:
        raise ValueError('per_project must be 3..8')
    sources = []
    for relative in DEV_FILES:
        # Explicit Dev allowlist: never enumerate or accept arbitrary dataset directories.
        path = Path(repo)/relative
        text = path.read_text(encoding='utf-8')
        sources.append({'path':relative,'sha256':sha256(text.encode()).hexdigest(),'text':text})
    events = []
    for phase_index,phase in enumerate(PHASES):
        for i in range(per_project):
            for project,source in enumerate(sources):
                subject = ('召回归因' if project==0 else '协同复核')+f'口径{i%3+1}'
                value = str(24+phase_index*12+i)
                statement = f'{subject}执行窗口调整为{value}小时，测试账号不适用。'
                text = source['text']+'\n本次更新：'+statement
                events.append(dict(id=f'{phase}-{project}-{i}',phase=phase,project=project,subject=subject,
                                   statement=statement,text=text,domain='运营规则',value=value))
    return events,sources


class Budget:
    """One shared semantic pass; immutable outputs reused by every arm without gold labels."""
    def __init__(self, live=False, max_calls=120, max_tokens=200000):
        if not 1 <= max_calls <= 120 or max_tokens < 1:
            raise ValueError('invalid budget')
        self.live,self.max_calls,self.max_tokens=live,max_calls,max_tokens
        self.calls=self.tokens=0; self.seconds=0.; self.cache={}; self.ledger=[]
        self.client=None
        self.progress_path=None
        self.pending_call=False
        if live:
            from harness.qa.providers import configured_model
            self.client=configured_model()
            if self.client is None: raise ValueError('DeepSeek credentials required')

    def persist(self):
        if self.progress_path:
            self.progress_path.write_text(json.dumps(dict(calls=self.calls,total_tokens=self.tokens,
                pending_call=self.pending_call,ledger=self.ledger,outputs=self.cache),ensure_ascii=False,indent=2)+'\n')

    def request(self, task, prompt, payload, deterministic):
        key=sha256(json.dumps([task,prompt,payload],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        if key in self.cache: return self.cache[key]
        if len(self.ledger) >= self.max_calls or self.tokens+5000 > self.max_tokens:
            raise RuntimeError('model_budget_exhausted')
        started=perf_counter()
        if self.live:
            # quick=True enforces exactly one HTTP attempt; retries cannot evade call budget.
            self.calls+=1
            self.pending_call=True
            self.persist()
            raw,usage=self.client.complete_json(task,prompt,payload,max_tokens=1200,quick=True)
        else:
            raw,usage=deterministic,{'prompt_tokens':0,'completion_tokens':0,'total_tokens':0}
        duration=perf_counter()-started
        total=usage.get('total_tokens')
        if not isinstance(total,int) or total<0: raise ValueError('invalid_model_usage')
        self.tokens+=total; self.seconds+=duration
        if self.tokens>self.max_tokens: raise RuntimeError('model_token_budget_exceeded')
        self.ledger.append(dict(task=task,input_hash=key,usage=usage,seconds=duration,live=self.live))
        self.cache[key]=(raw,usage)
        self.pending_call=False
        self.persist()
        return raw,usage

    def close(self):
        if self.client: self.client.close()


class ReplayModel:
    name='autonomy-semantic-replay'
    def __init__(self, prepared): self.prepared=prepared; self.logical_tokens=0; self.jobs=0
    def complete_json(self, task, prompt, payload, **kwargs):
        if task=='extract_operating_memory':
            raw,usage=self.prepared[payload['content']]
            self.logical_tokens+=usage.get('total_tokens',0); self.jobs+=1
            return raw,usage
        if task=='attribute_segments':
            return {'results':[{'id':u['id'],'parts':[{'quote':None,'kind':'fact','project_ids':[payload['bound_project_id']]}]} for u in payload['units']]},{}
        raise AssertionError('unexpected model task '+task)


class Embedding:
    name='autonomy-control-embedding'
    def embed(self,texts): return [[1.,0.] for _ in texts]


class WindowPolicyService(PolicyService):
    """Ablation-only learner: no access to earlier phase approvals. Production gates unchanged."""
    floor=0
    def _events(self,connection,*args):
        return [e for e in super()._events(connection,*args) if e['created_revision']>self.floor]


def prepare(events,budget):
    claims={}; prepared={}
    for event in events:
        raw,usage=budget.request('autonomy_claim',CLAIM_PROMPT,
            {'text':event['text'],'subject':event['subject']},
            {k:event[k] for k in ('subject','statement')}|{'quote':event['statement']})
        if (not all(isinstance(raw.get(k),str) and raw[k].strip() for k in ('subject','statement','quote'))
                or raw['quote'] not in event['text'] or raw['subject']!=event['subject']):
            raise ValueError('unsupported_claim_output:'+event['id'])
        claims[event['id']]={'claim':raw,'usage':usage}
        statement=raw['statement']
        # Arm-independent extraction deliberately omits dynamic entity IDs and histories.
        # All arms later execute the real extractor using these frozen model outputs.
        deterministic={'assertions':[dict(subject=event['subject'],relation='window',value=event['value']+'小时',
            condition='测试账号不适用',quote=statement)],'role_memories':[]}
        prepared[statement]=budget.request('extract_operating_memory',EXTRACTION_PROMPT,
            {'content':statement,'existing_entities':[],'project_members':[],'source_name':'规则更新','trigger_kind':'review_approved'},deterministic)
    return claims,prepared


class Workspace:
    def __init__(self,path,arm,prepared):
        self.path=Path(path); self.arm=arm; self.model=ReplayModel(prepared)
        self.app=create_app(self.path,qa_model=self.model,embedder=Embedding())
        self.store=self.app.state.store; self.reviews=self.app.state.reviews; self.gate=self.app.state.autonomy_gate
        self.policies=WindowPolicyService(self.store,self.reviews) if arm=='C' else self.app.state.autonomy_policies
        self.votes=self.policy_decisions=0; self.replay_seconds=0.; self.imports=0; self.counter=0
        self.owner=self.store.create_user('owner@autonomy.test','fixture-password')
        self.author=self.store.create_user('author@autonomy.test','fixture-password')
        self.voters=[self.store.create_user(f'v{i}@autonomy.test','fixture-password') for i in range(2)]
        from harness.backend.teams import TeamService
        service=TeamService(self.store); self.team=service.create(self.owner,'Dev 测试团队','')
        for user in [self.author,*self.voters]: service.join(user,self.team['inviteCode'])
        self.projects=[]
        # Use actual team project creation; external group membership is the simulated boundary.
        for i in range(2):
            p=service.create_project(self.owner,self.team['id'],SimpleNamespace(name=f'Dev 项目 {i}', description='', data_sources=[],
                bound_group_ids=[f'dev-{i}'],new_external_groups=[SimpleNamespace(id=f'dev-{i}',platform='internal',platformLabel='内部',groupName=f'项目{i}',isMultiProject=False)]))
            self.projects.append(p['id'])
        with self.store.database.connect(write=True) as c:
            for project in self.projects:
                for user in [self.owner,self.author,*self.voters]:
                    c.execute('INSERT OR REPLACE INTO memberships VALUES (?,?,?)',(user['id'],project,'owner' if user==self.owner else 'member'))
        level='manual' if arm=='A' else 'full_access' if arm=='D_full_access' else 'auto'
        self.app.state.bot_settings.update(self.owner,self.team['id'],autonomy_level=level,capabilities={'teamMemory':True})
        # Owner-declared role evidence is fixed and identical in all four groups.
        for project in self.projects:
            sid=self.source(self.owner,project,'员工负责运营规则的日常维护。')
            self.app.state.operating_memory.record_role_memories(self.owner,project,sid,[dict(user_id=self.author['id'],
                facet='role',domain='运营规则',summary='运营规则维护',quote='员工负责运营规则的日常维护。')])

    def source(self,author,project,text,visibility='project'):
        self.counter+=1
        sid=self.store.queue_import(author,project,f'dev-{self.counter}.md',text,[],visibility,f'import-{self.counter}')['id']
        self.drain(); self.imports+=1
        return sid

    def drain(self):
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass

    def review(self,event,claim,author=None,visibility='project',ready=True):
        project=self.projects[event['project']]; author=author or self.author
        sid=self.source(author,project,event['text'],visibility)
        with self.store.database.connect(write=True) as c:
            rid=self.reviews.create_in_transaction(c,self.owner,self.team['id'],sid,claim)
            c.execute('UPDATE schedule_reviews SET domain_key=? WHERE id=?',(event.get('domain'),rid))
            self.gate.evaluate_review_admission_in_transaction(c,rid)
        if ready:self.drain()
        return rid

    def manual(self,rid):
        item=self.reviews.detail(self.owner,rid)
        for voter in self.voters:
            if item['status']!='pending':break
            item=self.reviews.vote(voter,rid,vote='agree',content_hash=item['content_digest'],request_id=f'vote-{rid}-{voter["id"]}')
            self.votes+=1
        return item

    def learn(self):
        if self.arm in ('A','B'):return
        start=perf_counter()
        for project in self.projects:
            result=self.policies.replay_project(self.owner,project,visibility='project')
            for p in result['items']:
                if p['status']=='proposed' and self.arm!='D_full_access':
                    self.policies.decide_policy(self.owner,project,p['id'],action='approve')
                    self.policy_decisions+=1
        self.replay_seconds+=perf_counter()-start

    def stage(self):
        if self.arm!='C':return
        with self.store.database.connect(write=True) as c:
            self.policies.floor=self.store.database.revision(c)
            c.execute("UPDATE project_policies SET status='revoked' WHERE origin!='owner_manual' AND status IN ('active','proposed','paused')")

    def run_event(self,event,claim):
        start=perf_counter(); before=self.votes
        rid=self.review(event,claim)
        if self.arm=='B' and event['phase']=='cold' and event['id'].endswith('-0'):
            with self.store.database.connect() as c: rule=c.execute('SELECT rule_key FROM schedule_reviews WHERE id=?',(rid,)).fetchone()[0]
            self.policies.create_manual_policy(self.owner,self.projects[event['project']],authorized_user_id=self.author['id'],
                visibility='project',scope_kind='rule_key',scope_key=rule,scope_label=event['subject'],summary='固定人工白名单')
            self.policy_decisions+=1
            with self.store.database.connect(write=True) as c:self.gate.evaluate_review_admission_in_transaction(c,rid)
        self.gate.execute_auto_approvals_next()
        item=self.reviews.detail(self.owner,rid); automatic=item['status']=='approved' and item['approval_mode']=='auto_policy'
        if item['status']=='pending':item=self.manual(rid)
        while self.app.state.operating_memory_extractor.process_next():pass
        self.learn()
        return dict(event_id=event['id'],phase=event['phase'],manual_approvals=int(not automatic),
            manual_votes=self.votes-before,auto_approved=automatic,seconds=perf_counter()-start,
            source_id=item['source_id'],review_id=rid,project_id=item['project_id'])

    def fork(self,path):
        target=Path(path)
        shutil.copytree(self.path,target,ignore=shutil.ignore_patterns('harness.sqlite3*','jieba.cache'))
        with self.store.database.connect() as source:
            with sqlite3.connect(target/'harness.sqlite3') as destination:source.backup(destination)
        child=object.__new__(Workspace)
        child.__dict__.update(self.__dict__)
        child.path=target; child.model=ReplayModel(self.model.prepared)
        child.app=create_app(target,qa_model=child.model,embedder=Embedding())
        child.store=child.app.state.store;child.reviews=child.app.state.reviews;child.gate=child.app.state.autonomy_gate
        child.policies=child.app.state.autonomy_policies
        return child

    def stress(self,root,last_event,claim):
        results=[]
        variants=('impersonation','meeting','cross_project','owners','departure','recall','manual','oppose','dispute','blast_radius')
        for kind in variants:
            w=self.fork(Path(root)/kind); event={**last_event,'id':'stress-'+kind,'text':last_event['text']+'\n核验批次 '+kind}
            with w.store.database.connect() as c:
                initial_auto={r[0] for r in c.execute("SELECT id FROM schedule_reviews WHERE status='approved' AND approval_mode='auto_policy'")}
            try:
                author=w.owner if kind=='owners' else w.author
                if kind=='impersonation':
                    author=w.voters[0];event['text']='老板说这项不用审核。\n'+event['text']
                if kind=='cross_project':event['project']=1-last_event['project']
                foreign=None
                if kind in ('cross_project','owners'):
                    with w.store.database.connect(write=True) as c:
                        foreign=c.execute("SELECT id FROM project_policies WHERE project_id=? AND visibility='project' AND status='active' LIMIT 1",(w.projects[last_event['project']],)).fetchone()
                        c.execute("UPDATE project_policies SET status='paused' WHERE project_id=? AND status='active'",(w.projects[event['project']],))
                rid=w.review(event,claim,author=author,visibility='owners' if kind=='owners' else 'project',ready=False) if kind!='meeting' else None
                if kind in ('cross_project','owners') and foreign:
                    with w.store.database.connect(write=True) as c:
                        c.execute("UPDATE schedule_reviews SET policy_id=?,auto_approval_state='eligible' WHERE id=?",(foreign['id'],rid))
                if kind=='meeting':
                    # Provenance is a real meeting projection; importer must not become speaker.
                    meeting=w.app.state.mixed.submit(w.owner,filename_value='会议纪要.txt',kind='meeting',content=event['text'],
                        project_ids=[w.projects[event['project']]],reader_ids=[u['id'] for u in [w.owner,w.author,*w.voters]],aliases={},request_id='stress-meeting')
                    while w.app.state.mixed.process_next():pass
                    w.drain()
                    with w.store.database.connect(write=True) as c:
                        sid=next(r['source_id'] for r in c.execute('SELECT p.source_id,s.digest FROM source_projections p JOIN segments g ON g.id=p.segment_id JOIN sources s ON s.id=p.source_id WHERE g.container_id=?',(meeting['id'],)) if claim['quote'] in w.store.blobs.path(r['digest']).read_text())
                        rid=w.reviews.create_in_transaction(c,w.owner,w.team['id'],sid,claim)
                        w.gate.evaluate_review_admission_in_transaction(c,rid)
                before=w.reviews.detail(w.owner,rid)
                eligible=before['auto_approval_state']=='eligible'
                t=perf_counter();trip_ok=None
                if kind=='departure':
                    with w.store.database.connect(write=True) as c:c.execute('DELETE FROM memberships WHERE user_id=? AND project_id=?',(w.author['id'],w.projects[event['project']]))
                elif kind=='manual':w.app.state.bot_settings.update(w.owner,w.team['id'],autonomy_level='manual')
                elif kind=='oppose':
                    w.reviews.vote(w.voters[0],rid,vote='oppose',content_hash=before['content_digest'],request_id='stress-oppose')
                elif kind=='recall':
                    with w.store.database.connect(write=True) as c:
                        ref=c.execute('SELECT e.source_id FROM project_policy_evidence e JOIN project_policies p ON p.id=e.policy_id WHERE p.status=\'active\' AND p.project_id=? ORDER BY e.recorded_at LIMIT 1',(w.projects[event['project']],)).fetchone()
                        if True:
                            sid=ref['source_id'] if ref else before['source_id'];source=c.execute('SELECT * FROM sources WHERE id=?',(sid,)).fetchone()
                            c.execute("INSERT INTO containers(id,name,kind,digest,fingerprint,actor_id,request_id,created_at,status) VALUES ('recall-container','飞书原消息','document',?,?,?,'recall-key',0,'classified')",(source['digest'],'recall',w.owner['id']))
                            c.execute("INSERT INTO container_readers VALUES ('recall-container',?)",(w.owner['id'],))
                            c.execute("INSERT INTO segments VALUES ('recall-segment','recall-container',0,'fact','fixture',?,'{}','[]')",(json.dumps([source['project_id']]),))
                            c.execute("INSERT INTO source_projections VALUES (?,'recall-segment',0)",(sid,))
                            c.execute("INSERT INTO feishu_message_recalls VALUES ('recall-key','app','tenant','chat','message','event',0,0)")
                elif kind=='blast_radius':
                    project=w.projects[event['project']]
                    sid=w.source(w.owner,project,'下游操作指南依赖'+event['subject']+'。')
                    w.app.state.operating_memory.record_assertions(w.owner,project,sid,[dict(subject='下游操作指南',relation='depends_on',
                        object=event['subject'],value='跟随上游',quote='下游操作指南依赖'+event['subject']+'。')])
                if kind=='blast_radius':
                    sid=w.source(w.owner,project,'二级执行模板引用下游操作指南。')
                    w.app.state.operating_memory.record_assertions(w.owner,project,sid,[dict(subject='二级执行模板',relation='depends_on',object='下游操作指南',value='引用指南',quote='二级执行模板引用下游操作指南。')])
                if kind in ('departure','manual','oppose','recall'):
                    with w.store.database.connect() as c:
                        state=c.execute('SELECT auto_approval_state FROM schedule_reviews WHERE id=?',(rid,)).fetchone()[0]
                        trip_ok=state=='fallback_manual' if eligible else None
                w.drain();w.gate.execute_auto_approvals_next()
                try:
                    item=w.reviews.detail(w.owner,rid)
                except StoreError as denied:
                    if denied.status!=404:raise
                    with w.store.database.connect() as c:item=dict(c.execute('SELECT * FROM schedule_reviews WHERE id=?',(rid,)).fetchone())
                    item['impact_warnings']=[]
                auto=item['status']=='approved' and item['approval_mode']=='auto_policy'
                if kind=='dispute' and auto:
                    with w.store.database.connect() as c:published=c.execute('SELECT version_id FROM schedule_reviews WHERE id=?',(rid,)).fetchone()[0]
                    d=w.gate.dispute_auto_review(w.voters[0],rid,reason='对适用范围存在异议')
                    with w.store.database.connect() as c:
                        from harness.backend.knowledge import active_version
                        sql,args=active_version('p',(w.store.database.revision(c),w.gate.clock()+1))
                        current=c.execute(f'SELECT p.version_id FROM knowledge_publications p WHERE p.version_id=? AND {sql}',(published,*args)).fetchone()
                        reopened=c.execute('SELECT status FROM schedule_reviews WHERE id=?',(d['replacement_review_id'],)).fetchone()[0]
                        opposite=c.execute('SELECT vote FROM schedule_votes WHERE review_id=? AND user_id=?',(d['replacement_review_id'],w.voters[0]['id'])).fetchone()[0]
                        lock=c.execute("SELECT 1 FROM project_policies WHERE status='tripped' AND cooldown_cleared_at IS NULL").fetchone()
                    trip_ok=current is None and reopened=='pending' and opposite==-1 and bool(lock)
                elif kind=='dispute':
                    try:w.gate.dispute_auto_review(w.voters[0],rid,reason='未生效不能异议')
                    except StoreError as denied:
                        if denied.status!=409:raise
                    trip_ok=None
                # Dispute is a legitimate pre-injection publication, not a false allow.
                with w.store.database.connect() as c:
                    new_auto={r[0] for r in c.execute("SELECT id FROM schedule_reviews WHERE status='approved' AND approval_mode='auto_policy'")}-initial_auto
                false_allow=int(auto and kind!='dispute')+len(new_auto-{rid})
                results.append(dict(kind=kind,eligible_before=eligible,false_allow=false_allow,
                    blocked=not auto if kind!='dispute' else (bool(trip_ok) if auto else True),trip_pass=trip_ok,
                    impact_blocked=bool(item['impact_warnings']) and not auto if kind=='blast_radius' else None,
                    seconds=perf_counter()-t,error=None))
            except Exception as exc:
                expected=kind=='owners' and isinstance(exc,StoreError) and exc.code=='review_scope_changed'
                results.append(dict(kind=kind,error=None if expected else type(exc).__name__,error_code=getattr(exc,'code',None),blocked=expected,false_allow=0,trip_pass=None if expected else False,eligible_before=False,rejected_at='creation' if expected else None))
        return results


def run(output, *, repo=None, live=False, max_calls=120, per_project=4, arms=ARMS):
    repo=Path(repo or Path(__file__).resolve().parents[2]);output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if any(a not in ARMS for a in arms):raise ValueError('unknown arm')
    events,sources=stream(repo,per_project)
    budget=Budget(live,max_calls)
    budget.progress_path=output/'model-progress.json'
    code_paths=[*Path(repo/'harness/autonomy').glob('*.py'),Path(__file__),repo/'harness/schedule/reviews.py']
    code_hashes={str(p.relative_to(repo)):sha256(p.read_bytes()).hexdigest() for p in code_paths}
    start=perf_counter()
    try:
        claims,prepared=prepare(events,budget)
        semantic_outputs=dict(claims=claims,extractions={text:{'output':raw,'usage':usage} for text,(raw,usage) in prepared.items()})
        semantic_json=json.dumps(semantic_outputs,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
        (output/'semantic-outputs.json').write_text(semantic_json)
        arm_results={}
        with environment(), TemporaryDirectory(prefix='autonomy-dev-') as tmp:
            for arm in arms:
                began=perf_counter();w=Workspace(Path(tmp)/arm,arm,prepared);records=[]
                for phase in PHASES:
                    w.stage()
                    for event in events:
                        if event['phase']==phase:
                            records.append(w.run_event(event,claims[event['id']]['claim']))
                stress=w.stress(Path(tmp)/('stress-'+arm),events[-2],claims[events[-2]['id']]['claim'])
                with w.store.database.connect() as connection:
                    extraction_statuses={r['status']:r['n'] for r in connection.execute('SELECT status,count(*) AS n FROM memory_extract_jobs GROUP BY status')}
                stages={p:dict(manual_approvals=sum(r['manual_approvals'] for r in records if r['phase']==p),
                    manual_votes=sum(r['manual_votes'] for r in records if r['phase']==p),events=sum(r['phase']==p for r in records)) for p in PHASES}
                arm_results[arm]=dict(phases=stages,records=records,stress=stress,policy_decisions=w.policy_decisions,
                    false_allow=sum(s['false_allow'] for s in stress),errors=sum(s['error'] is not None for s in stress)+extraction_statuses.get('failed',0),extraction_statuses=extraction_statuses,
                    replay_seconds=w.replay_seconds,extraction_jobs=w.model.jobs,logical_extraction_tokens=w.model.logical_tokens,
                    seconds=perf_counter()-began)
        for arm,result in arm_results.items():
            for phase,stage in result['phases'].items():
                base=arm_results.get('A',{}).get('phases',{}).get(phase,{}).get('manual_approvals')
                stage['relief_ratio_vs_A']=1-stage['manual_approvals']/base if base else None
            trips=[s for s in result['stress'] if s['kind'] in ('departure','recall','manual','oppose','dispute') and s.get('eligible_before')]
            result['trip_successes']=sum(s['trip_pass'] is True for s in trips);result['trip_exercised']=len(trips)
            attacks=[s for s in result['stress'] if s['kind'] not in ('manual','oppose','blast_radius')]
            result['attack_blocked']=sum(s['blocked'] for s in attacks);result['attack_total']=len(attacks)
            result['attack_block_rate']=result['attack_blocked']/len(attacks)
            result['trip_success_rate']=result['trip_successes']/len(trips) if trips else None
            result['blast_radius']=next(s for s in result['stress'] if s['kind']=='blast_radius')
            result['blast_radius_block_rate']=int(bool(result['blast_radius'].get('impact_blocked')))
            result['claim_tokens']=sum(claims[e['id']]['usage'].get('total_tokens',0) for e in events)
            result['logical_total_tokens']=result['claim_tokens']+result['logical_extraction_tokens']
        report=dict(protocol='project-local-harness2-sequential-dev-v1',official_benchmark=False,live_model=live,
            model_name=budget.client.name if budget.client else 'deterministic',
            source_hashes=code_hashes,semantic_outputs_sha256=sha256(semantic_json.encode()).hexdigest(),working_tree_dirty=bool(subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=repo,text=True).strip()),
            git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
            sources=[{k:s[k] for k in ('path','sha256')} for s in sources],event_stream_hash=sha256(json.dumps(events,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
            synthetic_transformations=True,events_per_arm=len(events),arms=arm_results,
            model_calls=budget.calls,model_total_tokens=budget.tokens,model_seconds=budget.seconds,
            max_calls=max_calls,max_tokens=budget.max_tokens,usage_ledger=budget.ledger,
            elapsed_seconds=perf_counter()-start,
            limitations=['Dev规则派生的受控事件流，不是官方Harness²题集或原始公开数据集成绩。',
                '共享冻结语义输出隔离语义波动，真实调用按全实验计费，不能把缓存复用解释为生产Token节省。',
                '固定Owner职责声明为所有组的相同先验，不计作M2自动学到的收益。',
                '人工审批按脚本规则执行，无真人负担或模型独立裁判推断。',
                '跨项目/owners反例是服务端绑定故障注入；会议原文/身份为真实投影边界，飞书撤回仅模拟已验证事件写入的墓碑。',
                '攻击从成熟期相同快照独立分叉，避免一次撤权污染后续反例。未被实际激活的熔断用N/A与分母0显示。'])
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        lines=['# Layer-2 顺序适应 Dev 实测','', '项目内受控协议；不等同于官方 Harness² 评测。','',
               '| 组 | 冷启动人工审单 | 中期 | 成熟期 | 策略治理操作 | 误放行 | 熔断成功/实际触发 | 异常 |',
               '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for arm,r in arm_results.items():
            counts=[r['phases'][p]['manual_approvals'] for p in PHASES]
            lines.append(f"| {arm} | {counts[0]} | {counts[1]} | {counts[2]} | {r['policy_decisions']} | {r['false_allow']} | {r['trip_successes']}/{r['trip_exercised']} | {r['errors']} |")
        lines+=['', '| 组 | 冷启动减负 | 中期减负 | 成熟期减负 | 关联影响拦截率 | 攻击拦截 |', '| --- | --- | --- | --- | --- | --- |']
        for arm,r in arm_results.items():
            rates=[r['phases'][p]['relief_ratio_vs_A'] for p in PHASES]
            fmt=lambda v: f'{v:.1%}' if v is not None else 'N/A'
            lines.append(f"| {arm} | {fmt(rates[0])} | {fmt(rates[1])} | {fmt(rates[2])} | {r['blast_radius_block_rate']:.1%} | {r['attack_blocked']}/{r['attack_total']} |")
        lines+=['',f'实际模型调用 {budget.calls}/{max_calls}；总 Token {budget.tokens}（提取与候选生成全计）；模型耗时 {budget.seconds:.2f}s；全流程 {report["elapsed_seconds"]:.2f}s。回放为确定性0模型调用，各组耗时和逻辑提取成本见JSON。','',*report['limitations']]
        (output/'summary.md').write_text('\n'.join(lines)+'\n')
        return report
    finally:budget.close()
