"""Deterministic governance views. Authorization is recomputed in each transaction."""
import hashlib
import json
from time import time
import unicodedata

from harness.backend.space import Space, COLLABORATIVE_SOURCE
from harness.backend.store import StoreError
from harness.operating_memory.catalog import CanonicalCatalog
from harness.operating_memory.service import OperatingMemoryService


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))


class GovernanceViews:
    def __init__(self,store,qa,*,clock=time):
        self.store,self.qa,self.clock=store,qa,clock
        self.space=Space(store)
        self.memory=OperatingMemoryService(store,clock=clock)
        self.catalog=CanonicalCatalog(store,self.memory,clock=clock)

    def _effective_roles(self,c,actor,*,allowed_projects=None,role_ceiling=None):
        roles=self.store._effective_project_roles(c,actor,role_ceiling=role_ceiling)
        if allowed_projects is not None:
            allowed=set(allowed_projects)
            roles={pid:role for pid,role in roles.items() if pid in allowed}
        return roles

    def scope(self,c,actor,team_id,project_id=None,*,allowed_projects=None,role_ceiling=None):
        actor=self.store.actor_by_id(c,actor['id'])
        team=self.space._team(c,actor,team_id)
        roles=self._effective_roles(c,actor,allowed_projects=allowed_projects,role_ceiling=role_ceiling)
        projects={p for p in self.space._projects(c,team) if p in roles}
        if project_id:
            if project_id not in projects:raise StoreError(404,'not_found')
            projects={project_id}
        return actor,team,projects

    def document(self,c,actor,key,*,edit=False,allowed_projects=None,role_ceiling=None):
        actor=self.store.actor_by_id(c,actor['id'])
        team,current,item=self.space._item(c,actor,key)
        if not current['editable']:raise StoreError(403,'space_item_read_only')
        roles=self._effective_roles(c,actor,allowed_projects=allowed_projects,role_ceiling=role_ceiling)
        if item is None:
            source=self.store._source(c,actor,key)
            if source['status']!='ready':raise StoreError(404,'not_found')
            item={'id':key,'team_id':team['id'],'title':source['name'],'file_name':source['name'],
                  'digest':source['digest'],'version':1,'active_version':1,
                  'project_ids':canonical([source['project_id']]),'updated_at':current['record']['updated_at']}
            rows=[source]
        else:
            rows=c.execute('''SELECT s.* FROM space_sources x JOIN sources s ON s.id=x.source_id
                WHERE x.item_id=? AND x.version=? ORDER BY s.project_id''',(item['id'],item['active_version'])).fetchall()
        scopes=json.loads(item['project_ids'])
        readable=[]
        for row in rows:
            try:src=self.store._source(c,actor,row['id'])
            except StoreError:continue
            pid=src['project_id']
            if pid not in roles:continue
            if src['visibility']=='owners' and roles[pid]!='owner':continue
            if src['status']=='ready':readable.append(dict(src))
        personal=(
            not scopes
            and allowed_projects is None
            and 'author_id' in item.keys()
            and item['author_id']==actor['id']
        )
        if not readable and not personal:raise StoreError(404,'not_found')
        can_edit=personal or (bool(scopes) and set(scopes)<=roles.keys() and len(readable)==len(rows))
        if edit:
            if not can_edit:raise StoreError(403,'space_all_scopes_required')
            if item['version']!=item['active_version']:raise StoreError(409,'space_revision_conflict')
        active_digest=readable[0]['digest'] if readable else item['digest']
        versions=c.execute('SELECT * FROM space_item_revisions WHERE item_id=? AND version=?',
                           (item['id'],item['active_version'])).fetchone()
        title=versions['title'] if versions else item['title']
        doc={'id':item['id'],'team_id':team['id'],'title':title,'version':item['version'],
             'active_version':item['active_version'],'base_digest':active_digest,
             'project_ids':list(dict.fromkeys(s['project_id'] for s in readable)),
             'source_ids':[s['id'] for s in readable],'updated_at':item['updated_at'],'can_edit':can_edit,
             'superseded':[],'stale_recheck':[],'expired_ttl':[],'conflicts':[],'entities':[],'drafts':[]}
        chunks=[r[0] for r in c.execute('SELECT id FROM qa_chunks WHERE source_id IN (SELECT value FROM json_each(?))',
                                       (canonical(doc['source_ids']),))]
        edge_map=self.catalog.find_edges_by_chunks(c,actor,chunks,project_ids=doc['project_ids'],
                                                   snapshot=(self.store.database.revision(c),self.clock()),
                                                   role_ceiling=role_ceiling)
        seen=set();eids=set()
        for edges in edge_map.values():
            for edge in edges:
                if edge['edge_id'] in seen:continue
                seen.add(edge['edge_id']);eids.add(edge['subject_entity_id'])
                status=edge['effective_status']
                if edge['authority_status'] not in ('approved','superseded'):continue
                if status not in ('superseded','stale_recheck','expired_ttl'):continue
                # Hidden/missing replacement is not evidence that may be disclosed.
                if status=='superseded' and not edge.get('replacement'):continue
                refs=c.execute('SELECT source_id,quote FROM memory_edge_sources WHERE edge_id=?',
                               (edge['edge_id'],)).fetchall()
                quote=next((r['quote'] for r in refs if r['source_id'] in doc['source_ids']),'')
                doc[status].append({**edge,'quote':quote})
        for project in doc['project_ids']:
            role=roles[project]
            for conflict in c.execute("SELECT * FROM memory_conflicts WHERE project_id=? AND status='open'",(project,)):
                if conflict['visibility'] not in self.memory._allowed_visibilities(role):continue
                if conflict['affected_source_id'] not in doc['source_ids']:continue
                if self.memory._conflict_visible(c,actor['id'],conflict):
                    doc['conflicts'].append(self.memory._serialize_conflict(conflict))
        for eid in sorted(eids):
            row=c.execute('SELECT id,name,lifecycle_status FROM memory_entities WHERE id=?',(eid,)).fetchone()
            if row:doc['entities'].append(dict(row))
        for row in c.execute("SELECT * FROM space_revision_drafts WHERE item_id=? AND status='draft' ORDER BY created_at DESC",(doc['id'],)):
            if self.proofs_visible(c,actor,json.loads(row['proof_source_ids_json']),roles=roles):
                doc['drafts'].append({'id':row['id'],'summary':row['summary'],'origin_mode':row['origin_mode'],
                                      'status':row['status'],'base_version':row['base_version']})
        doc['open_conflict_count']=len(doc['conflicts'])
        doc['issue_count']=sum(len(doc[k]) for k in ('superseded','stale_recheck','expired_ttl','conflicts'))
        doc['severity']=3 if doc['superseded'] or doc['conflicts'] else 2 if doc['stale_recheck'] else 1 if doc['expired_ttl'] else 0
        return doc,dict(item)

    def proofs_visible(self,c,actor,refs,*,roles=None):
        if not refs:return False
        for ref in refs:
            try:row=self.store._source(c,actor,ref['source_id'])
            except (StoreError,KeyError):return False
            if roles is not None:
                pid=row['project_id']
                if pid not in roles:return False
                if row['visibility']=='owners' and roles[pid]!='owner':return False
            if row['status']!='ready' or row['digest']!=ref['digest']:return False
        return True

    def documents(self,c,actor,team_id,project_id=None,*,allowed_projects=None,role_ceiling=None):
        actor,team,projects=self.scope(
            c,actor,team_id,project_id,allowed_projects=allowed_projects,role_ceiling=role_ceiling,
        )
        if not projects:return []
        keys=[r[0] for r in c.execute('SELECT id FROM space_items WHERE team_id=? AND deleted_at IS NULL AND active_version>0',(team_id,))]
        keys += [r[0] for r in c.execute(f'''SELECT s.id FROM sources s WHERE s.project_id IN
            (SELECT value FROM json_each(?)) AND s.status='ready' AND {COLLABORATIVE_SOURCE}
            AND NOT EXISTS(SELECT 1 FROM space_sources x WHERE x.source_id=s.id)''',(canonical(sorted(projects)),))]
        docs=[]
        for key in keys:
            try:doc,_=self.document(c,actor,key,allowed_projects=projects,role_ceiling=role_ceiling)
            except StoreError:continue
            if set(doc['project_ids'])&projects and (doc['issue_count'] or doc['drafts']):docs.append(doc)
        return sorted(docs,key=lambda d:(-d['severity'],-d['issue_count'],-d['updated_at'],d['id']))

    def gaps(self,c,actor,team_id,project_id=None,*,include_closed=False,allowed_projects=None,role_ceiling=None):
        actor,team,projects=self.scope(
            c,actor,team_id,project_id,allowed_projects=allowed_projects,role_ceiling=role_ceiling,
        )
        if not projects:return []
        # qa_runs has no audience/public visibility contract. Never republish another
        # member's private chat question even if its selected project is shared.
        groups={}
        for row in c.execute('SELECT * FROM qa_runs WHERE actor_id=? AND created_at>=? ORDER BY created_at DESC',
                             (actor['id'],self.clock()-30*86400)):
            try:
                run=json.loads(row['record'])
                chosen=set(run.get('selected_projects') or ())
                scoped=set(run.get('projects') or ())
                if len(chosen)!=1 or chosen!=scoped or not chosen<=projects:continue
                if run.get('request_type')=='conversational' or run.get('status') in ('failed','conversational','clarify'):continue
                self.qa._validate_record(c,actor,run)
                for trace in run.get('retrieval') or ():
                    if not set(trace.get('project_ids') or ())<=chosen:raise ValueError('mixed project')
                citations=run.get('citations') or []
                if run.get('status')!='insufficient_evidence' and citations:continue
                question=run['question'].strip()
                normalized=''.join(ch for ch in unicodedata.normalize('NFKC',question).casefold() if ch.isalnum())
                if not normalized:continue
                project=next(iter(chosen))
                key=hashlib.sha256((team_id+'\0'+project+'\0'+normalized).encode()).hexdigest()
            except (ValueError,TypeError,KeyError,StoreError):continue
            if key not in groups:
                state=c.execute('SELECT status FROM governance_gap_states WHERE team_id=? AND project_id=? AND actor_id=? AND gap_key=?',
                                (team_id,project,actor['id'],key)).fetchone()
                groups[key]={'gap_key':key,'sample_question':question,'project_id':project,'count':0,
                             'last_asked_at':row['created_at'],'status':state[0] if state else 'open'}
            groups[key]['count']+=1
        return sorted((g for g in groups.values() if include_closed or g['status']=='open'),
                      key=lambda g:(-g['count'],-g['last_asked_at'],g['gap_key']))

    def queue(self,actor,team_id,*,project_id=None,kind='all',allowed_projects=None,role_ceiling=None):
        if kind not in ('all','docs','gaps'):raise StoreError(422,'invalid_governance_kind')
        with self.store.database.connect() as c:
            self.scope(c,actor,team_id,project_id,allowed_projects=allowed_projects,role_ceiling=role_ceiling)
            docs=(
                self.documents(c,actor,team_id,project_id,allowed_projects=allowed_projects,role_ceiling=role_ceiling)
                if kind!='gaps' else []
            )
            gaps=(
                self.gaps(c,actor,team_id,project_id,allowed_projects=allowed_projects,role_ceiling=role_ceiling)
                if kind!='docs' else []
            )
            return {'docs':docs,'gaps':gaps,'doc_count':len(docs),'gap_count':len(gaps),
                    'draft_count':sum(len(d['drafts']) for d in docs)}

    def detail(self,actor,key):
        with self.store.database.connect() as c:
            doc,item=self.document(c,actor,key)
            roles=self.store._project_roles(c,actor)
            doc['versions']=[{k:r[k] for k in ('version','title','file_name','created_at','origin_draft_id','title_recovered')}
                for r in c.execute('SELECT * FROM space_item_revisions WHERE item_id=? ORDER BY version DESC',(doc['id'],))
                if set(json.loads(r['project_ids']))<=roles.keys()]
            return doc

    def set_gap_state(self,actor,key,team_id,project_id,status):
        if status not in ('open','dismissed','resolved'):raise StoreError(422,'invalid_gap_state')
        with self.store.database.connect(write=True) as c:
            gaps=self.gaps(c,actor,team_id,project_id,include_closed=True)
            if not any(g['gap_key']==key for g in gaps):raise StoreError(404,'not_found')
            c.execute('''INSERT INTO governance_gap_states VALUES (?,?,?,?,?,?) ON CONFLICT(team_id,project_id,actor_id,gap_key)
                DO UPDATE SET status=excluded.status,updated_at=excluded.updated_at''',
                (team_id,project_id,actor['id'],key,status,self.clock()))
            self.store.database.bump_revision(c)
            return {'gap_key':key,'status':status}
