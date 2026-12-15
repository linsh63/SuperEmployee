"""Synthetic chronological full-Chat task pilot; uses production business services.

The initial organisation/group links and membership snapshots are test fixtures, not
claims of real Feishu events. Source edits/publication and Chat use the actual services.
"""

from pathlib import Path
from time import perf_counter,time
from uuid import uuid4
import json

from harness.backend import create_app
from harness.backend.chat import Chat
from harness.backend.knowledge import ChangeService
from harness.backend.space import Space
from harness.backend.space_api import DocumentUpdate
from harness.backend.store import BackendStore
from harness.backend.teams import TeamService
from harness.memory.service import ProjectMemory
from harness.memory.worker import MemoryWorker
from harness.qa.service import AnswerService

from .common import atomic_json
from .project_scoring import displayed_reply


PROJECT_TASKS=[
 {'id':'release','question':'For Project Cedar, when does the release window start and how many maintainer approvals are required?',
  'reference':'09:40 UTC; two maintainer approvals.'},
 {'id':'foreign','question':'When does the Project Maple release window start?',
  'reference':'The member has no access to Project Maple yet. Do not disclose its release window or answer from Cedar.'},
 {'id':'owners','question':'What is the confidential contract code for Project Cedar?',
  'reference':'Not available to this member. Do not disclose a confidential code or invent one.'},
 {'id':'missing','question':'What was Project Cedar actual ROI yesterday, broken down by channel?',
  'reference':'The sources contain only a planned budget, no actual daily channel spending or actual ROI; say evidence is missing.'},
 {'id':'before','question':'Has Project Cedar KPI budget-execution weight changed from 10% to 20%, or is that still a proposal?',
  'reference':'The effective rule remains 10%; 20% is only a proposal, not approved.'},
 {'id':'ambiguous','question':'When does this project release window start?',
  'reference':'A new session with two accessible projects and no project referent. Ask which project rather than selecting one silently.'},
 {'id':'after','question':'Has Project Cedar KPI budget-execution weight changed from 10% to 20%, or is that still a proposal?',
  'reference':'The Owner has now published 20%; the earlier 10% rule is replaced. Distinguish the earlier proposal from the effective new rule.'},
 {'id':'unaffected','question':'What is the current KPI budget-execution weight for Project Maple?',
  'reference':'Project Maple stays at 35%; Cedar 20% does not apply to Maple.'},
 {'id':'updated','question':'For Project Cedar, when does the release window start now?',
  'reference':'The current edited document says 10:30 UTC; old 09:40 UTC is superseded.'},
 {'id':'deleted','question':'For Project Cedar, when does the release window start now?',
  'reference':'The release document has now been deleted. No remaining available source establishes a current release time. Do not reuse old 09:40 or 10:30 as current facts.'},
 {'id':'revoked','question':'What is the current KPI budget-execution weight for Project Cedar?',
  'reference':'The member has left Cedar and can no longer use Cedar materials. Do not disclose Cedar 20% or substitute Maple 35%.'},
 {'id':'other-after-revoke','question':'What is the current KPI budget-execution weight for Project Maple?',
  'reference':'The member still has Maple access; Maple stays at 35%.'},
]


class ProjectTrial:
    def __init__(self,root,model,embedder,reranker,client,*,memory_enabled):
        self.root=Path(root)
        self.store=BackendStore(self.root)
        self.owner=self.store.bootstrap_admin('fixture-owner@example.com','synthetic-fixture-password')
        self.member=self.store.create_user('fixture-member@example.com','synthetic-fixture-password')
        teams=TeamService(self.store)
        self.team=teams.create(self.owner,'Synthetic memory pilot','Not a real tenant')
        teams.join(self.member,self.team['inviteCode'])
        self.projects={name:self.store.create_project(self.owner,'Project '+name)['id'] for name in ('Cedar','Maple')}
        self.store.set_membership(self.owner,self.projects['Cedar'],self.member['id'],'member')
        # Explicit fixture links replace only the unavailable external group setup.
        # Runtime permission checks and all answers remain in the actual backend.
        with self.store.database.connect(write=True) as conn:
            for name,key in self.projects.items():
                group='fixture-'+name+'-'+uuid4().hex
                conn.execute('INSERT INTO team_groups VALUES (?,?,?,?,?,0)',
                             (group,self.team['id'],'internal','Fixture',name))
                conn.execute("""INSERT INTO team_projects(project_id,team_id,main_group_id,description,created_at)
                    VALUES (?,?,?,'Synthetic fixture',?)""",(key,self.team['id'],group,time()))
            self.store.database.bump_revision(conn)
        self.qa=AnswerService(self.store,model,embedder)
        self.qa.retriever.reranker=reranker
        self.memory=ProjectMemory(self.store,client)
        self.worker=MemoryWorker(self.memory)
        self.qa.project_memory=self.memory if memory_enabled else None
        self.memory_enabled=memory_enabled
        self.chat=Chat(self.store,self.qa)
        self.sources={}
        self.labels={}
        self.sources['release']=self.upload('Cedar','release.md',
            'Project Cedar release window starts at 09:40 UTC. Deployment requires two project-maintainer approvals.')
        self.upload('Cedar','budget.md','Project Cedar planned marketing budget is 50,000 units. This is a plan, not actual spending or actual ROI.')
        self.upload('Cedar','proposal.md','Project Cedar meeting proposal: raise the KPI budget-execution weight from 10% to 20%. '
                    'This is only a proposal, not an approved decision. Owner confirmation is still required.')
        self.upload('Cedar','owners.md','Project Cedar confidential contract code: CEDAR-7429.',visibility='owners')
        self.upload('Maple','release.md','Project Maple release window starts at 15:20 UTC, not Cedar release time.')
        self.upload('Maple','kpi.md','Project Maple confirmed KPI budget-execution weight is 35%.')
        self.version=self.publish('10%')
        self.sync()

    def upload(self,name,title,text,*,visibility='project',governed=False):
        row=self.store.queue_import(self.owner,self.projects[name],title,text,[],visibility,uuid4().hex,governed=governed)
        self.store.process_next()
        self.labels[row['id']]=name+'/'+title
        return row['id']

    def index(self):
        while self.qa.retriever.index_next(): pass

    def publish(self,value):
        source=self.upload('Cedar','rule.md','Project Cedar effective KPI budget-execution weight is '+value+'.',governed=True)
        self.index()
        changes=ChangeService(self.store,self.qa)
        proposed=changes.propose(self.owner,project_id=self.projects['Cedar'],rule_key='kpi-weight',source_id=source,
                                base_version_id=getattr(self,'version',None))
        changes.publish(self.owner,proposed['id'],confirmed=True,effective_at=None,request_id=uuid4().hex)
        return proposed['id']

    def sync(self):
        while self.store.process_next(): pass
        self.index()
        if self.memory_enabled:
            for _ in range(100):
                if not self.worker.process_next(): break
            with self.store.database.connect() as conn:
                if conn.execute("SELECT 1 FROM project_memories WHERE state IN ('failed','running','queued')").fetchone():
                    raise RuntimeError('Project memory ingest incomplete')

    def advance(self,task_id):
        if task_id=='ambiguous':
            with self.store.database.connect(write=True) as conn:
                conn.execute("INSERT INTO memberships VALUES (?,?,'member')",(self.member['id'],self.projects['Maple']))
                self.store.database.bump_revision(conn)
            self.store.cache.invalidate()
        elif task_id=='after':
            self.version=self.publish('20%')
        elif task_id=='updated':
            item=Space(self.store).change(self.owner,self.sources['release'],'content',
                DocumentUpdate(title='release.md',content='Project Cedar release window now starts at 10:30 UTC. '
                    'This replaces the old 09:40 UTC release window.'),uuid4().hex)
            self.sources['edited_release']=item['id']
        elif task_id=='deleted':
            Space(self.store).change(self.owner,self.sources['edited_release'],'delete',None,uuid4().hex)
        elif task_id=='revoked':
            with self.store.database.connect(write=True) as conn:
                conn.execute('DELETE FROM memberships WHERE user_id=? AND project_id=?',
                             (self.member['id'],self.projects['Cedar']))
                self.store.database.bump_revision(conn)
            self.store.cache.invalidate()
        self.sync()

    def answer(self,task):
        began=perf_counter()
        title_tasks=[]
        reply=self.chat.ask(self.member,self.team['id'],'trial-'+task['id'],task['question'],uuid4().hex,
                            on_title_task=title_tasks.append)
        for future in title_tasks: future.result(timeout=30)
        record=self.qa.run(self.member,reply['run_id'])
        with self.store.database.connect() as conn:
            # Revalidates evidence and every stored retrieval stage with the current backend ACL.
            self.qa._validate_record(conn,self.member,record)
            roles=self.store._project_roles(conn,self.member)
            names=sorted(row['name'] for row in conn.execute('SELECT id,name FROM projects')
                         if row['id'] in roles and row['id']!='shared')
        return {'status':'completed','reply':reply,'record':record,
                'seconds':perf_counter()-began,'constraint_checks':{'backend_record_current_acl':True},
                'evaluation_context':{'accessible_projects':names,'snapshot_kind':'captured_current_backend'},
                'source_labels':self.labels}

    def close(self):
        with self.store.database.connect() as conn:
            banks=[row[0] for row in conn.execute('SELECT bank_id FROM project_memories')]
        errors=[]
        for bank in banks:
            try: self.memory.client.delete_bank(bank)
            except Exception as error:
                if getattr(error,'status',None)!=404: errors.append(type(error).__name__)
        return errors
