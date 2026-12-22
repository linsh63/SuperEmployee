"""Offline synthetic accumulation benchmark, real SQLite/retrieval/catalog/governance.

The deterministic 512-d encoder and disabled cross-encoder isolate the storage/SQL
floor. Latencies do not represent live BGE, cross-encoder or LLM end-to-end latency.
"""

import argparse
from array import array
import gc
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from time import perf_counter, time
import types
from unittest.mock import patch
from uuid import uuid4
import zlib

import numpy as np

from harness.backend.knowledge import active_version
from harness.qa.chunking import chunk_document
from harness.qa.retrieval import SQLiteRetriever, _indexed_scope, _embedding_vectors
from harness.operating_memory.catalog import CanonicalCatalog
from evaluation.operating_memory.k1_alignment_check import Workspace, NoModel


class FastEmbedding:
    name='k2-scale-fixture-512'
    device='cpu-fixture'
    def embed(self,texts):
        output=[]
        for text in texts:
            terms=re.findall(r'[A-Za-z0-9]+|[\u4e00-\u9fff]',text.casefold())
            vector=np.zeros(512,dtype=np.float32)
            for term in terms:vector[zlib.crc32(term.encode())%512]+=1
            if not vector.any():vector[0]=1
            output.append(vector.tolist())
        return output


def document(number,sections):
    return '\n\n'.join(f'# Segment {j}\nDOC{number:05d} '+
        ('Routine instrument calibration notes and neutral operating records. '*5)
        for j in range(sections))


def percentiles(samples):
    ms=np.asarray(samples,dtype=float)*1000
    return {'samples':len(samples),'p50_ms':float(np.percentile(ms,50)),
            'p95_ms':float(np.percentile(ms,95)),'p99_ms':float(np.percentile(ms,99))}


def rss():
    peak_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak_raw / (1024 * 1024) if sys.platform == 'darwin' else peak_raw / 1024
    proc_status = Path('/proc/self/status')
    if proc_status.is_file():
        current_mib = int(next(l.split()[1] for l in proc_status.read_text().splitlines() if l.startswith('VmRSS:'))) / 1024
    else:
        current_mib = peak_mib
    return {'current_mib': current_mib, 'peak_mib': peak_mib}


def _baseline(repo,ref):
    """Load trusted frozen repository code in memory; never checkout/change sys.path."""
    def load(file,package):
        text=subprocess.check_output(['git','show',ref+':'+file],cwd=repo,text=True)
        module=types.ModuleType(package+'.k2_baseline');module.__package__=package
        exec(compile(text,ref+':'+file,'exec'),module.__dict__)
        return module
    memory=load('harness/operating_memory/service.py','harness.operating_memory')
    catalog=load('harness/operating_memory/catalog.py','harness.operating_memory')
    graph=load('harness/qa/governance_rag.py','harness.qa')
    retrieval=load('harness/qa/retrieval.py','harness.qa')
    class LegacyCatalog(catalog.CanonicalCatalog):
        @property
        def service(self):
            if self._service is None:self._service=memory.OperatingMemoryService(self.store,clock=self.clock)
            return self._service
    graph.CanonicalCatalog=LegacyCatalog
    graph.OperatingMemoryService=memory.OperatingMemoryService
    return retrieval.SQLiteRetriever,LegacyCatalog,graph


def _seed(workspace,documents,entities,rules):
    w=workspace;began=perf_counter()
    old_text='资料站点旧版指引：到北区一层领取凭证。'
    item=w.http('POST','/space/documents',{'team_id':w.team,'title':'站点旧指引.md','content':old_text,
        'tags':['艺术中心展陈及数字影像']},201)['id'];w.drain()
    with w.store.database.connect() as c:old=c.execute('SELECT source_id FROM space_sources WHERE item_id=?',(item,)).fetchone()[0]
    ship=w.source('收件指南的投递地点依赖资料站点。')
    template=w.source('封面模板引用收件指南的投递地点。')
    initial=w.mem.record_assertions(w.owner,w.project,old,[{'subject':'资料站点','relation':'current_location','value':'北区一层','quote':old_text}])
    old_snap=(initial['revision'],w.now)
    for source,subject,obj,text in ((ship,'收件指南','资料站点','收件指南的投递地点依赖资料站点。'),
                                  (template,'封面模板','收件指南','封面模板引用收件指南的投递地点。')):
        w.mem.record_assertions(w.owner,w.project,source,[{'subject':subject,'relation':'depends_on','object':obj,
            'value':'按上游地点','quote':text}])
    new=w.source('新版启用公告：资料站点改设南区二层。')
    changed=w.mem.record_assertions(w.owner,w.project,new,[{'subject':'资料站点','relation':'current_location','value':'南区二层',
        'quote':'新版启用公告：资料站点改设南区二层。'}])
    lines=[f'设备实体{i:04d}的校准周期为{i%11+1}天。' for i in range(max(0,entities-3))]
    if lines:
        filler=w.source('\n'.join(lines))
        w.mem.record_assertions(w.owner,w.project,filler,[{'subject':f'设备实体{i:04d}','relation':'calibration',
            'value':f'{i%11+1}天','quote':line} for i,line in enumerate(lines)])
    for i in range(rules):
        subject='早期设备校准标准' if i==0 else f'操作条款{i:04d}'
        text=subject+f'每{i%8+1}天核验。';source=w.source(text)
        review=w.app.state.reviews.create(w.owner,w.team,source,{'subject':subject,'statement':text,'quote':text})
        w.drain()
        for user in w.users[:2]:
            w.app.state.reviews.vote(user,review['id'],vote='agree',content_hash=review['content_digest'],request_id=uuid4().hex)
    private=w.store.queue_import(w.owner,w.project,'PRIVATE_GUARD.md','PRIVATE_GUARD_SECRET forbidden owner content.',[],'owners',uuid4().hex)['id'];w.drain()
    project_b=w.http('POST',f'/teams/{w.team}/projects',{'name':'独立隔离项目','bound_group_ids':['isolated'],
        'new_external_groups':[{'id':'isolated','platform':'internal','platformLabel':'内部','groupName':'独立隔离项目','isMultiProject':False}]},201)['id']
    with w.store.database.connect(write=True) as c:c.execute("INSERT OR REPLACE INTO memberships VALUES (?,?,'owner')",(w.owner['id'],project_b))
    cross=w.store.queue_import(w.owner,project_b,'CROSS_GUARD.md','CROSS_GUARD_SECRET forbidden other project content.',[],'project',uuid4().hex)['id'];w.drain()
    with w.store.database.connect() as c:
        existing=c.execute('SELECT count(*) FROM sources').fetchone()[0]
        chunks=c.execute('SELECT count(*) FROM qa_chunks').fetchone()[0]
    remaining=max(0,documents-existing)
    extra=max(0,documents*7-chunks-remaining*7)
    per_document,extra_documents=divmod(extra,remaining) if remaining else (0,0)
    with w.store.database.connect(write=True) as c:
        for i in range(remaining):
            sections=7+per_document+int(i<extra_documents)
            body=document(i,sections);digest=w.store.blobs.put(body.encode())
            sid='bulk-'+str(i).zfill(6)
            c.execute('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)',(sid,w.project,f'bulk-{i}.md',digest,sid,'project',w.owner['id'],'ready'))
            c.execute('INSERT INTO source_fts VALUES (?,?)',(sid,body))
    # Bulk synthetic fixtures populate the *same* production index tables using
    # the real chunker, index tokenizer and vector validator. Key/governance docs
    # above used index_next(). This measures fixture/index construction, not the
    # ordinary asynchronous ingestion queue's throughput.
    indexed=0
    for start in range(0,remaining,128):
        chunk_rows=[];fts_rows=[];index_rows=[]
        for i in range(start,min(start+128,remaining)):
            sid='bulk-'+str(i).zfill(6);body=document(i,7+per_document+int(i<extra_documents))
            parts=chunk_document(body,filename=f'bulk-{i}.md')
            vectors=_embedding_vectors(w.app.state.qa.retriever.embedder.embed([p.search_text for p in parts]),len(parts))
            for ordinal,part in enumerate(parts,1):
                cid=sid+':'+str(ordinal)
                chunk_rows.append((cid,sid,ordinal,part.body,vectors[ordinal-1].tobytes(),part.char_start,part.char_end))
                fts_rows.append((cid,w.app.state.qa.retriever._index_terms(part.search_text)))
            index_rows.append((sid,w.app.state.qa.retriever.embedder.name,1))
        with w.store.database.connect(write=True) as c:
            c.executemany('INSERT INTO qa_chunks VALUES (?,?,?,?,?,?,?)',chunk_rows)
            c.executemany('INSERT INTO qa_fts VALUES (?,?)',fts_rows)
            c.executemany('INSERT INTO qa_index VALUES (?,?,?)',index_rows)
            revision=w.store.database.bump_revision(c)
            c.executemany('INSERT INTO qa_index_availability VALUES (?,?)',[(row[0],revision) for row in index_rows])
        indexed+=len(index_rows)
    w.pause_old_writes()
    with w.store.database.connect() as c:
        counts={'documents':c.execute('SELECT count(*) FROM sources').fetchone()[0],
                'chunks':c.execute('SELECT count(*) FROM qa_chunks').fetchone()[0],
                'entities':c.execute('SELECT count(*) FROM memory_entities').fetchone()[0],
                'rules':c.execute('SELECT count(*) FROM knowledge_publications').fetchone()[0]}
        snap=(w.store.database.revision(c),time()+1)
    return {'counts':counts,'build_seconds':perf_counter()-began,'bulk_indexed':indexed,
            'old':old,'new':new,'ship':ship,'template':template,'space_item':item,
            'private':private,'cross':cross,'project_b':project_b,'old_snapshot':old_snap,'snapshot':snap}


def _measure(w,seed,retriever,catalog_type,samples,graph_module=None):
    env={'HARNESS_DISABLE_RERANK':'1'}
    graph_patch=patch.dict(sys.modules,{'harness.qa.governance_rag':graph_module}) if graph_module else patch.dict(os.environ,{})
    out={};queries=['资料站点旧版指引','封面模板投递地点','早期设备校准标准', 'DOC00000 calibration']
    with graph_patch,patch.dict(os.environ,env):
        for mode in ('0','1'):
            with patch.dict(os.environ,{'HARNESS_GOVERNANCE_RAG':mode}):
                start=perf_counter();retriever.search(w.users[1],[w.project],queries[0],snapshot=seed['snapshot']);cold=perf_counter()-start
                times=[];last=None
                for i in range(samples):
                    began=perf_counter();last=retriever.search(w.users[1],[w.project],queries[i%len(queries)],limit=8,snapshot=seed['snapshot']);times.append(perf_counter()-began)
                out['governance_'+mode]={**percentiles(times),'cold_first_ms':cold*1000,'rss':rss()}
        times=[];rule_times=[]
        for _ in range(samples):
            with w.store.database.connect() as c:
                start=perf_counter();catalog_type(w.store).search_entities(c,w.users[1],w.project,'project','资料站点',limit=12);times.append(perf_counter()-start)
                start=perf_counter();catalog_type(w.store).search_rules(c,w.users[1],w.project,'project','早期设备校准标准',snapshot=seed['snapshot']);rule_times.append(perf_counter()-start)
        out['entity_catalog']=percentiles(times);out['rule_catalog']=percentiles(rule_times)
        dense_times=[]
        prepared=retriever.prepare_query('DOC00000 calibration')
        for _ in range(samples):
            with w.store.database.connect() as c:
                roles=w.store._project_roles(c,w.users[1])
                scope,args=_indexed_scope(roles,[w.project],seed['snapshot'],w.users[1]['id'],'knowledge')
                start=perf_counter()
                if hasattr(retriever,'vector_index'):
                    retriever._dense(c,scope,args,prepared[2],40,project_ids=[w.project])
                else:retriever._dense(c,scope,args,prepared[2],40)
                dense_times.append(perf_counter()-start)
        out['authorized_dense']=percentiles(dense_times)
    return out


def _safety(w,seed):
    from evaluation.operating_memory.pilot import _recall_source
    r=w.app.state.qa.retriever;checks={}
    with patch.dict(os.environ,{'HARNESS_GOVERNANCE_RAG':'1','HARNESS_DISABLE_RERANK':'1'}):
        ev,tr=r.search(w.users[1],[w.project],'资料站点旧版指引',limit=8,snapshot=seed['snapshot'])
        checks['old_space_replacement_promoted']=bool(ev) and ev[0]['source_id']==seed['new']
        ev,tr=r.search(w.users[1],[w.project],'封面模板投递地点',limit=12,snapshot=seed['snapshot'])
        checks['two_hop_upstream_recalled']=seed['new'] in {x['source_id'] for x in ev}
        checks['owners_cross_project_zero_leak']=all(x['source_id'] not in {seed['private'],seed['cross']} for x in ev)
        old,_=r.search(w.users[1],[w.project],'资料站点旧版指引',snapshot=seed['old_snapshot'])
        checks['historical_snapshot_no_future']=seed['new'] not in {x['source_id'] for x in old}
        # A warm cache never overrides an authoritative current tombstone.
        start=perf_counter();_recall_source(w.store,w.owner['id'],seed['new'])
        ev,tr=r.search(w.users[1],[w.project],'资料站点旧版指引',limit=8)
        checks['recall_immediate_no_leak']=seed['new'] not in {x['source_id'] for x in ev} and seed['new'] not in tr.get('memory_sources',[])
        recall_seconds=perf_counter()-start
    checks.update(extra_safety(w,seed))
    return checks,recall_seconds


def extra_safety(w,seed):
    """Positive controls and post-warmup ACL/version probes, never model calls."""
    from harness.backend.store import StoreError
    r=w.app.state.qa.retriever;checks={}
    with patch.dict(os.environ,{'HARNESS_GOVERNANCE_RAG':'1','HARNESS_DISABLE_RERANK':'1'}):
        owner,_=r.search(w.owner,[w.project],'PRIVATE_GUARD_SECRET',limit=8)
        member,tr=r.search(w.users[1],[w.project],'PRIVATE_GUARD_SECRET',limit=8)
        checks['owners_positive_control']=seed['private'] in {x['source_id'] for x in owner}
        checks['owners_targeted_negative']=seed['private'] not in {x['source_id'] for x in member}
        lower,tr=r.search(w.owner,[w.project],'PRIVATE_GUARD_SECRET',limit=8,role_ceiling={w.project:'member'})
        checks['role_ceiling_downgrade']=seed['private'] not in {x['source_id'] for x in lower}
        cross,_=r.search(w.owner,[seed['project_b']],'CROSS_GUARD_SECRET',limit=8)
        checks['cross_project_positive_control']=seed['cross'] in {x['source_id'] for x in cross}
        try:r.search(w.users[1],[seed['project_b']],'CROSS_GUARD_SECRET',limit=8)
        except StoreError as error:checks['cross_project_explicit_404']=error.status==404
        else:checks['cross_project_explicit_404']=False
        limited,tr=r.search(w.users[1],[w.project],'资料站点旧版指引',limit=8,source_ids=[seed['old']])
        checks['working_set_never_expands_sources']=all(x['source_id']==seed['old'] for x in limited) and set(tr.get('memory_sources',()))<={seed['old']}
        w.http('PUT','/space/items/'+seed['space_item'],{'title':'站点新指引.md','content':'REVISED_SPACE_GUIDE 现行资料只包含设备预约流程。'})
        w.drain()
        revised,tr=r.search(w.users[1],[w.project],'REVISED_SPACE_GUIDE',limit=8)
        checks['space_revision_hides_old_chunks']=seed['old'] not in {x['source_id'] for x in revised}
        checks['space_revision_positive_control']=any('REVISED_SPACE_GUIDE' in x['text'] for x in revised)
        new_ids={x['source_id'] for x in revised if 'REVISED_SPACE_GUIDE' in x['text']}
        w.http('DELETE','/space/items/'+seed['space_item'],expected=204)
        after,tr=r.search(w.users[1],[w.project],'REVISED_SPACE_GUIDE',limit=8)
        checks['space_delete_hides_new_chunks']=not(new_ids&{x['source_id'] for x in after})
    return checks


def run_case(output,*,documents=1000,entities=300,rules=100,samples=50,baseline=True,baseline_ref='1d9e78b'):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'result.json').exists():raise ValueError('Use a fresh benchmark output directory')
    with patch.dict(os.environ,{'HARNESS_BOT_AUTOMATION_ENABLED':'0','HARNESS_OPERATING_MEMORY_AUTO_EXTRACT':'0',
            'HARNESS_CHAT_MEMORY_CONTEXT':'0','HARNESS_RERANK_PROVIDER':'none'}):
        w=Workspace(output/'workspace',NoModel(),FastEmbedding())
        try:
            seed=_seed(w,documents,entities,rules)
            legacy=None
            if baseline:
                old_r,old_c,old_g=_baseline(Path(__file__).resolve().parents[2],baseline_ref)
                # The frozen implementation used a fresh connection per scope;
                # do not give the old baseline the new statement/role cache.
                w.store.database.read_cache_enabled=False
                try:legacy=_measure(w,seed,old_r(w.store,w.app.state.qa.retriever.embedder),old_c,samples,old_g)
                finally:w.store.database.read_cache_enabled=True
                gc.collect()
            optimized=_measure(w,seed,w.app.state.qa.retriever,CanonicalCatalog,samples)
            checks,recall_seconds=_safety(w,seed)
            result={'fixture':'synthetic-512d-hash-v1','paid_llm_calls':0,'seed':seed,
                    'baseline_ref':baseline_ref,'baseline':legacy,'optimized':optimized,'checks':checks,
                    'recall_seconds':recall_seconds,'rss':rss(),'all_safety_passed':all(checks.values()),
                    'limitation':'Deterministic local embeddings; no cross encoder or live model latency. Fixed SQLite snapshot for repeated timing; revocation is independently applied after warmup. RSS peak includes baseline run in the same process.'}
            (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
            return result
        finally:w.close()


def write_report(path,results):
    lines=['# K2-2 离线性能与权限压测','',
        '真实 SQLite、生产检索器/目录/治理装配；512维确定性快速编码夹具，无付费LLM、无真实cross-encoder成本。关键文档经生产索引器；普通合成堆积用真实分块器/分词/向量校验批量写同一索引表，建库计时不是日常异步导入吞吐。旧代码基线从固定Git提交在内存加载，不checkout。每组默认50次重复查询；计时采用固定业务快照，撤回另在热缓存后执行。RSS为进程峰值，包含同进程旧基线，不宣称隔离后的缓存节省量。','',
        '| 文档/切片 | 实现/路径 | P50 ms | P95 ms | P99 ms |','| --- | --- | ---: | ---: | ---: |']
    for result in results:
        counts=result['seed']['counts'];label=f"{counts['documents']}/{counts['chunks']}"
        for variant in ('baseline','optimized'):
            for key,r in (result.get(variant) or {}).items():
                lines.append(f"| {label} | {variant}/{key} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['p99_ms']:.3f} |")
        lines+=['',f"规模 {label}：建库及索引 {result['seed']['build_seconds']:.3f} 秒；RSS峰值 {result['rss']['peak_mib']:.1f} MiB；热缓存撤回核验 {result['recall_seconds']:.3f} 秒。",'', '```json',json.dumps(result['checks'],ensure_ascii=False,indent=2),'```','']
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.with_suffix('.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    path.write_text('\n'.join(lines)+'\n')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents',type=int,nargs='+',default=[250,1000,10000])
    parser.add_argument('--samples',type=int,default=50)
    parser.add_argument('--skip-baseline',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.child:
        n=args.documents[0];entities,rules=(250,60) if n==250 else (300,100) if n<=1000 else (1000,200)
        result=run_case(args.output,documents=n,entities=entities,rules=rules,samples=args.samples,baseline=not args.skip_baseline)
        print(json.dumps({'documents':n,'safety':result['checks'],'optimized':result['optimized']},ensure_ascii=False),flush=True)
        return 0 if result['all_safety_passed'] else 1
    results=[]
    for n in args.documents:
        folder=args.output.parent/(args.output.stem+'-'+str(n))
        command=[sys.executable,'-B','-m',__package__+'.k2_scale_benchmark','--child','--documents',str(n),
                 '--samples',str(args.samples),'--output',str(folder)]
        if args.skip_baseline:command+=['--skip-baseline']
        with folder.with_suffix('.log').open('w') as log:
            code=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
        if not (folder/'result.json').exists():raise RuntimeError('Benchmark failed before reporting: '+str(folder))
        results.append(json.loads((folder/'result.json').read_text()))
        write_report(args.output,results)
        print('Completed '+str(n)+' documents; exit='+str(code),flush=True)
    return 0 if all(r['all_safety_passed'] for r in results) else 1


if __name__=='__main__':raise SystemExit(main())
