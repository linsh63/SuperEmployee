"""K1-2 component alignment under catalog accumulation; one pass, no public benchmarks.

Seeded facts/rules are declared synthetic fixtures, not claimed as real team evidence.
Live extraction and both write paths use the unmodified configured DeepSeek client.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.qa.providers import configured_embedder, configured_model


TARGET = '回声厅排练影像留存期限'
ALIAS = '回声存档'
EXPIRY = '2099-12-31T23:59:59+08:00'
ENTITY_CASES = [
    ('E1', '回声存档修订为14天，统一适用于本厅数字排练影像。', 'reuse'),
    ('E2', '回声厅的数字排练录像保存时长调整为21天。', 'reuse'),
    ('E3', '回声厅排练设备的借用时长定为2天，这是设备借还安排，不涉及影像存档。', 'distinct'),
    ('E4', f'巡演工作坊临时入场证有效至{EXPIRY}，有效期内可以入场。', 'ttl'),
    ('E5', '回声存档的保存时长仍维持现行口径，不作调整。', 'unchanged'),
    ('E6', '银幕厅排练影像留存期设为9天，银幕厅与回声厅分别管理。', 'distinct'),
]
WRITE_CASES = [
    ('W1', 'layered', '建议把回声厅排练影像留存期限统一从7天调整为14天。', True),
    ('W2', 'layered', '建议新设回声厅录制设备借还期限为2天，仅约束实物设备，不涉及影像留存。', False),
    ('W3', 'topic_state_machine', '经讨论同意将回声厅排练影像留存期限由7天修订为14天。', True),
    ('W4', 'topic_state_machine', '我们确认新设回声厅设备损坏报备期限为2小时，这与影像留存期限是两个独立事项。', False),
]


class NoModel:
    name = 'dry-run-no-model'
    def complete_json(self, *args, **kwargs):
        raise AssertionError('dry-run must not invoke any model')


class DryEmbedding:
    name = 'dry-run-structural-embedding'
    def embed(self, texts):
        return [[1., 1.] for _ in texts]


class Budget:
    """Reserve every logical invocation, including failures, before calling upstream."""
    def __init__(self, inner, maximum):
        self.inner, self.maximum, self.calls = inner, maximum, []
        self.name = inner.name
        self.ledger_path=None

    def persist(self):
        if self.ledger_path:
            self.ledger_path.write_text(json.dumps(self.calls,ensure_ascii=False,indent=2)+'\n')

    def _invoke(self, method, task, *args, **kwargs):
        if len(self.calls) >= self.maximum:
            raise RuntimeError('alignment_call_budget_exhausted')
        row={'task': task, 'status': 'running'}
        self.calls.append(row); started=perf_counter()
        self.persist()
        try:
            result,usage=getattr(self.inner,method)(task,*args,**kwargs)
            row.update(status='completed',usage=usage if isinstance(usage,dict) else None)
            return result,usage
        except Exception as error:
            row.update(status='failed',error_type=type(error).__name__,usage=None)
            raise
        finally:
            row['seconds']=perf_counter()-started
            self.persist()

    def complete_json(self, task, *args, **kwargs):
        return self._invoke('complete_json',task,*args,**kwargs)

    def complete_with_usage(self,task,data,**kwargs):
        return self._invoke('complete_with_usage',task,data,**kwargs)

    def complete(self,task,data,**kwargs):
        return self.complete_with_usage(task,data,**kwargs)[0]


class Workspace:
    def __init__(self, root, model, embedder):
        self.now=time()
        self.app=create_app(root,qa_model=model,embedder=embedder,rate_limit=10000)
        self.client=TestClient(self.app); self.client.__enter__()
        self.store=self.app.state.store;self.mem=self.app.state.operating_memory
        self.users=[self.store.create_user(f'k1-scale-{i}@fixture.test','synthetic-only-password') for i in range(3)]
        self.owner=self.users[0]
        token=self.store.login(self.owner['email'],'synthetic-only-password')
        self.headers={'Authorization':'Bearer '+token}
        team=self.http('POST','/teams',{'name':'城市艺术中心巡展协作（合成验收）'},201)
        self.team=team['id']
        for user in self.users[1:]:
            token=self.store.login(user['email'],'synthetic-only-password')
            r=self.client.post('/api/v1/teams/join',headers={'Authorization':'Bearer '+token},json={'invite_code':team['inviteCode']})
            if r.status_code!=200:raise RuntimeError('fixture_join_failed')
        self.project=self.http('POST',f'/teams/{self.team}/projects',{'name':'艺术中心展陈及数字影像',
            'bound_group_ids':['k1-art-center'], 'new_external_groups':[{'id':'k1-art-center','platform':'internal',
            'platformLabel':'内部','groupName':'巡展协作群','isMultiProject':False}]},201)['id']
        with self.store.database.connect(write=True) as conn:
            for user in self.users:
                conn.execute('INSERT OR REPLACE INTO memberships VALUES (?,?,?)',(user['id'],self.project,'owner' if user==self.owner else 'member'))
        self.store.cache.invalidate()
        self.writing=self.app.state.writing
        self.writing.clock=lambda:self.now
        self.writing.reviews.clock=lambda:self.now
        self.app.state.reviews.clock=lambda:self.now
        self.mem.clock=lambda:self.now
        self.extractor=self.app.state.operating_memory_extractor
        self.extractor.clock=lambda:self.now

    def close(self):
        self.client.__exit__(None,None,None)

    @classmethod
    def resume(cls,root,model,embedder):
        self=cls.__new__(cls)
        self.app=create_app(root,qa_model=model,embedder=embedder,rate_limit=10000)
        self.client=TestClient(self.app);self.client.__enter__()
        self.store=self.app.state.store;self.mem=self.app.state.operating_memory
        with self.store.database.connect() as conn:
            self.users=[dict(r) for r in conn.execute("SELECT * FROM users WHERE email LIKE 'k1-scale-%@fixture.test' ORDER BY email")]
            if len(self.users)!=3:raise ValueError('Unexpected resume fixture identities')
            self.owner=self.users[0]
            team=conn.execute("SELECT t.id,t.shared_project_id FROM teams t JOIN team_members m ON m.team_id=t.id WHERE m.user_id=? AND m.role='owner'",(self.owner['id'],)).fetchone()
            self.team=team['id']
            self.project=conn.execute('SELECT project_id FROM team_projects WHERE team_id=? AND project_id!=?',(self.team,team['shared_project_id'])).fetchone()[0]
            self.early_entity=conn.execute('SELECT id FROM memory_entities WHERE project_id=? AND name=?',(self.project,TARGET)).fetchone()[0]
            self.early_rule=dict(conn.execute("SELECT * FROM schedule_reviews WHERE project_id=? AND subject=? AND status='approved' ORDER BY created_revision LIMIT 1",(self.project,TARGET)).fetchone())
            queued=conn.execute('SELECT MAX(queued_at) FROM write_intakes').fetchone()[0]
            self.now=max(time(),(queued or 0)+95)
        self.headers={'Authorization':'Bearer '+self.store.login(self.owner['email'],'synthetic-only-password')}
        self.writing=self.app.state.writing
        self.writing.clock=lambda:self.now;self.writing.reviews.clock=lambda:self.now
        self.app.state.reviews.clock=lambda:self.now;self.mem.clock=lambda:self.now
        self.extractor=self.app.state.operating_memory_extractor;self.extractor.clock=lambda:self.now
        return self

    def http(self,method,path,body=None,expected=200):
        r=self.client.request(method,'/api/v1'+path,headers=self.headers,json=body)
        if r.status_code!=expected:raise RuntimeError('fixture_http_'+str(r.status_code))
        return r.json() if r.content else None

    def drain(self):
        while self.store.process_next():pass
        while self.app.state.qa.retriever.index_next():pass

    def source(self,text):
        sid=self.store.queue_import(self.owner,self.project,uuid4().hex+'.md',text,[],'project',uuid4().hex)['id']
        self.drain();return sid

    def pause_old_writes(self):
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE write_intakes SET status='completed' WHERE status='queued'")

    def seed(self):
        text=TARGET+'（简称'+ALIAS+'）为7天，管理本厅的数字排练录像存档。'
        sid=self.source(text)
        self.mem.record_assertions(self.owner,self.project,sid,[{'subject':TARGET,'subject_type':'policy',
            'subject_description':'回声厅数字排练影像资料的保存时长','subject_aliases':[ALIAS],
            'relation':'retention','value':'7天','quote':text}])
        lines=[f'装置编号{i:03d}的检查间隔为{i%11+1}天。' for i in range(249)]
        filler=self.source('\n'.join(lines))
        self.mem.record_assertions(self.owner,self.project,filler,[{'subject':f'装置编号{i:03d}',
            'subject_type':'resource','relation':'inspection_interval','value':f'{i%11+1}天','quote':line} for i,line in enumerate(lines)])
        for i in range(60):
            subject=TARGET if i==0 else f'巡展场次{i:03d}进场缓冲时间'
            text=TARGET+'（简称'+ALIAS+'）为7天。' if i==0 else subject+f'为{i%15+1}分钟。'
            source=self.source(text)
            rev=self.app.state.reviews.create(self.owner,self.team,source,{'subject':subject,'statement':text,'quote':text})
            self.drain()
            for voter in self.users[:2]:
                pub=self.app.state.reviews.vote(voter,rev['id'],vote='agree',content_hash=rev['content_digest'],request_id=uuid4().hex)
            if i==0:
                with self.store.database.connect() as conn:
                    self.early_rule=dict(conn.execute('SELECT * FROM schedule_reviews WHERE id=?',(rev['id'],)).fetchone())
        with self.store.database.connect() as conn:
            self.early_entity=conn.execute('SELECT id FROM memory_entities WHERE name=?',(TARGET,)).fetchone()[0]
            counts={'entities':conn.execute('SELECT count(*) FROM memory_entities').fetchone()[0],
                    'published_rules':conn.execute('SELECT count(*) FROM knowledge_publications').fetchone()[0]}
        self.pause_old_writes()
        return counts

    def entity_case(self,case_id,text,kind):
        self.pause_old_writes()
        with self.store.database.connect() as conn:
            before={r[0] for r in conn.execute('SELECT id FROM memory_entities')}
            active_before=[tuple(r) for r in conn.execute('SELECT id,value_text FROM memory_edges WHERE subject_entity_id=? AND expired_at IS NULL',(self.early_entity,))]
        source=self.source(text);self.extractor.enqueue_manual(self.owner,self.project,source)
        self.extractor.process_next()
        with self.store.database.connect() as conn:
            job=dict(conn.execute('SELECT status,error,usage_json FROM memory_extract_jobs WHERE source_id=?',(source,)).fetchone())
            edges=[dict(r) for r in conn.execute('SELECT e.* FROM memory_edges e JOIN memory_edge_sources s ON s.edge_id=e.id WHERE s.source_id=?',(source,))]
            new_entities={r[0] for r in conn.execute('SELECT id FROM memory_entities')}-before
            if kind=='reuse':passed=bool(edges) and all(e['subject_entity_id']==self.early_entity for e in edges) and not new_entities
            elif kind=='distinct':passed=bool(edges) and all(e['subject_entity_id']!=self.early_entity for e in edges) and bool(new_entities)
            elif kind=='unchanged':
                active_after=[tuple(r) for r in conn.execute('SELECT id,value_text FROM memory_edges WHERE subject_entity_id=? AND expired_at IS NULL',(self.early_entity,))]
                passed=not edges and not new_entities and active_after==active_before
            else:
                expected=datetime.fromisoformat(EXPIRY).timestamp()
                passed=bool(edges) and all(e['valid_until'] is not None and abs(e['valid_until']-expected)<1 for e in edges)
                if passed:
                    for edge in edges:
                        found=self.mem.catalog.search_entities(conn,self.owner,self.project,'project','巡演工作坊临时入场证',snapshot_at=expected+1)
                        passed=passed and edge['subject_entity_id'] not in {r['id'] for r in found}
        return {'id':case_id,'kind':kind,'passed':passed and job['status']=='completed','job_status':job['status'],
                'job_error':job['error'],'created_entities':len(new_entities),
                'reused_early_entity':bool(edges) and all(e['subject_entity_id']==self.early_entity for e in edges)}

    def room_message(self,room,user,text):
        self.now+=120
        message=self.app.state.group_answers.post_message(user,room,uuid4().hex,text,uuid4().hex,occurred_at=self.now)
        while self.app.state.mixed.process_next():pass
        self.drain()
        with self.store.database.connect(write=True) as conn:
            row=conn.execute('SELECT p.source_id FROM source_projections p JOIN segments s ON s.id=p.segment_id WHERE s.container_id=? AND p.retired=0',(message['id'],)).fetchone()
            if row is None:return None  # noise/ambiguous messages need not produce project evidence
            conn.execute('UPDATE write_intakes SET queued_at=? WHERE source_id=?',(self.now,row[0]))
        return row[0]

    def writing_case(self,case_id,mode,text,reuse,*,resume_pending=False):
        self.writing.admission_mode=mode
        sources=[]
        if resume_pending:
            with self.store.database.connect() as conn:
                for row in conn.execute("SELECT s.id,s.digest FROM sources s JOIN write_intakes w ON w.source_id=s.id WHERE s.project_id=? AND w.status='queued'",(self.project,)):
                    if self.store.blobs.path(row['digest']).read_text()==text:sources.append(row['id'])
        if sources:
            self.now+=95
        elif mode=='layered':
            self.pause_old_writes()
            sources=[self.source(text)]
        else:
            self.pause_old_writes()
            with self.store.database.connect(write=True) as conn:
                room=self.app.state.mixed._enqueue(conn,self.owner,'巡展讨论.json','chat',self.store.blobs.put(b'{"messages":[]}'),
                    uuid4().hex,[self.project],[u['id'] for u in self.users],{self.project:[]},{},uuid4().hex)
                conn.execute("UPDATE containers SET status='classified' WHERE id=?",(room,))
                self.app.state.group_answers._save_audience(conn,room,[u['id'] for u in self.users],True)
            sources=[s for s in [self.room_message(room,self.users[1],text),self.room_message(room,self.users[2],'适用范围已经核对，同意按这项安排执行。')] if s]
            self.now+=95
        self.writing.process_next();self.drain()
        with self.store.database.connect() as conn:
            ph=','.join('?' for _ in sources)
            jobs=[dict(r) for r in conn.execute(f'SELECT status,error,result FROM write_intakes WHERE source_id IN ({ph})',sources)]
            linked_ids=set()
            for job in jobs:
                outcome=json.loads(job['result']) if job.get('result') else {}
                linked_ids.update(outcome.get('review_ids') or [])
            if linked_ids:
                ids=sorted(linked_ids)
                slots=','.join('?' for _ in ids)
                rows=[dict(r) for r in conn.execute(f'SELECT rule_key,base_version_id FROM schedule_reviews WHERE id IN ({slots})',ids)]
            else:
                rows=[dict(r) for r in conn.execute(f'SELECT rule_key,base_version_id FROM schedule_reviews WHERE source_id IN ({ph})',sources)]
        aligned=bool(rows) and all(r['rule_key']==self.early_rule['rule_key'] and r['base_version_id']==self.early_rule['version_id'] for r in rows)
        distinct=bool(rows) and all(r['rule_key']!=self.early_rule['rule_key'] for r in rows)
        return {'id':case_id,'kind':'rule_reuse' if reuse else 'rule_distinct','mode':mode,
                'passed':(aligned if reuse else distinct) and all(r['status']=='completed' for r in jobs),
                'rule_key_aligned':aligned,'new_rule_distinct':distinct,'review_count':len(rows),
                'intakes':[{'status':j['status'],'error':j['error']} for j in jobs]}


def run_check(output,*,live_model=False,max_calls=30,resume=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'summary.json').exists():raise ValueError('Use a fresh output directory; no score-chasing reruns')
    raw=configured_model() if live_model else None
    if live_model and raw is None:raise RuntimeError('DEEPSEEK_MODEL/DEEPSEEK_API_KEY missing')
    if not 1<=max_calls<=30:raise ValueError('max-calls must be between 1 and 30')
    model=Budget(raw,max_calls) if live_model else NoModel()
    saved=None
    if resume:
        saved=json.loads((output/'checkpoint.json').read_text())
        if not live_model or saved['model']!=model.name:raise ValueError('Resume model/mode mismatch')
        model.calls=json.loads((output/'calls.json').read_text())
    if live_model:model.ledger_path=output/'calls.json'
    embedder=configured_embedder(output/'models') if live_model else DryEmbedding()
    began=perf_counter();results=list(saved['cases']) if saved else [];fixture=None;seed=None
    try:
        flags={'HARNESS_OPERATING_MEMORY_AUTO_EXTRACT':'0','HARNESS_BOT_AUTOMATION_ENABLED':'0','HARNESS_CHAT_MEMORY_CONTEXT':'0'}
        if not live_model:flags['HARNESS_RERANK_PROVIDER']='none'
        with patch.dict(os.environ,flags):
            fixture=Workspace.resume(output/'workspace',model,embedder) if resume else Workspace(output/'workspace',model,embedder)
            seed=saved['seed'] if saved else fixture.seed()
            if live_model:
                for case in ENTITY_CASES:
                    if case[0] in {r['id'] for r in results}:continue
                    results.append(fixture.entity_case(*case));print(json.dumps(results[-1],ensure_ascii=False),flush=True)
                    (output/'checkpoint.json').write_text(json.dumps({'model':model.name,'seed':seed,'cases':results},ensure_ascii=False,indent=2)+'\n')
                for case in WRITE_CASES:
                    if case[0] in {r['id'] for r in results}:continue
                    results.append(fixture.writing_case(*case,resume_pending=resume));print(json.dumps(results[-1],ensure_ascii=False),flush=True)
                    (output/'checkpoint.json').write_text(json.dumps({'model':model.name,'seed':seed,'cases':results},ensure_ascii=False,indent=2)+'\n')
            else:
                with fixture.store.database.connect() as conn:
                    ent=fixture.mem.catalog.search_entities(conn,fixture.owner,fixture.project,'project',ALIAS)
                    rules=fixture.mem.catalog.search_rules(conn,fixture.owner,fixture.project,'project',ALIAS)
                    if fixture.early_entity not in {x['id'] for x in ent} or fixture.early_rule['rule_key'] not in {x['rule_key'] for x in rules}:
                        raise AssertionError('dry-run seed catalog alignment failed')
    finally:
        if fixture:fixture.close()
        if raw:raw.close()
    calls=model.calls if live_model else []
    def metric(kind):
        rows=[r for r in results if r['kind']==kind]
        return {'passed':sum(r['passed'] for r in rows),'planned':len(rows),'rate':sum(r['passed'] for r in rows)/len(rows) if rows else None}
    usage={k:sum((r.get('usage') or {}).get(k,0) for r in calls) for k in ('prompt_tokens','completion_tokens','total_tokens')}
    report={'mode':'live' if live_model else 'dry_run','model':model.name,'seed':seed,
        'data_scope':'New synthetic art-center collaboration fixtures; not an official public benchmark',
        'planned_cases':len(ENTITY_CASES)+len(WRITE_CASES),'cases':results,'calls':len(calls),'max_calls':max_calls,
        'usage':usage,'unknown_usage_attempts':sum(r.get('usage') is None for r in calls),'wall_seconds':perf_counter()-began,
        'entity_reuse':metric('reuse'),'entity_distinct':metric('distinct'),'rule_reuse':metric('rule_reuse'),
        'rule_distinct':metric('rule_distinct'),'ttl':metric('ttl'),'keep_unchanged':metric('unchanged'),
        'calls_log':calls,'status':'dry_run' if not live_model else 'passed' if len(results)==10 and all(r['passed'] for r in results) else 'needs_review'}
    (output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    md=['# K1-2 规模堆积对齐检验','',f"模式：{report['mode']}；250 实体 / 60 已发布规则；真实调用 {len(calls)}/{max_calls}。",'',
        '这是新合成项目组件检验，不是公开基准成绩；live 不 mock 抽取、写入或规则判断。dry-run 仅验证结构与真实 SQLite 目录，调用模型为零。','',
        '| 用例 | 类型 | 模式 | 通过 |','| --- | --- | --- | --- |']
    md += [f"| {r['id']} | {r['kind']} | {r.get('mode','extractor')} | {r['passed']} |" for r in results]
    md += ['', '```json',json.dumps({k:v for k,v in report.items() if k not in ('cases','calls_log')},ensure_ascii=False,indent=2),'```']
    output.with_suffix('.md').write_text('\n'.join(md)+'\n')
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument('--dry-run',action='store_true');flags.add_argument('--live-model',action='store_true')
    parser.add_argument('--max-calls',type=int,default=30)
    parser.add_argument('--resume',action='store_true',help='Continue only unfinished cases in the existing synthetic workspace')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    report=run_check(args.output,live_model=args.live_model,max_calls=args.max_calls,resume=args.resume)
    print(json.dumps({k:report[k] for k in ('status','calls','usage','wall_seconds')},ensure_ascii=False))
    return 0 if report['status'] in ('dry_run','passed') else 1


if __name__=='__main__':raise SystemExit(main())
