"""Compile outside write locks; commit by CAS with live provenance and lease fences."""
import difflib
import json
import os
from time import time
from uuid import uuid4

from pydantic import ValidationError
from harness.agent.cancellation import TurnCancelledError
from harness.backend.store import StoreError, identifier
from harness.backend.teams import team_role
from harness.autonomy.gate import bot_automation_enabled
from harness.autonomy.settings import team_autonomy_level
from .compiler import COMPILE_PROMPT, CompiledRevision
from .views import GovernanceViews, canonical


def live_doc_auto_enabled():
    return os.environ.get('HARNESS_LIVE_DOC_AUTO_ENABLED','0').strip().lower() in ('1','true','yes','on')


class SpaceLiveDocService(GovernanceViews):
    def __init__(self,store,qa,*,model=None,clock=time):
        super().__init__(store,qa,clock=clock)
        self.model=model if model is not None else qa.model

    def _context(self,c,actor,key,*,allowed_projects=None,role_ceiling=None):
        doc,item=self.document(c,actor,key,edit=True,allowed_projects=allowed_projects,role_ceiling=role_ceiling)
        updates=[*doc['superseded'],*doc['stale_recheck'],*doc['expired_ttl']]
        if not updates:raise StoreError(422,'no_governance_updates')
        edge_ids=set()
        for change in updates:
            edge_ids.add(change['edge_id'])
            for field in ('replacement','stale_by'):
                if change.get(field):edge_ids.add(change[field]['id'])
        edges=[dict(r) for r in c.execute('SELECT * FROM memory_edges WHERE id IN (SELECT value FROM json_each(?))',
                                         (canonical(sorted(edge_ids)),))]
        if len(edges)!=len(edge_ids):raise StoreError(409,'governance_proof_stale')
        refs={s['id']:{'source_id':s['id'],'digest':s['digest']} for s in c.execute(
            'SELECT id,digest FROM sources WHERE id IN (SELECT value FROM json_each(?))',(canonical(doc['source_ids']),))}
        for edge in edges:
            provenance=self.memory._edge_sources_visible(c,actor['id'],edge)
            if not provenance:raise StoreError(409,'governance_proof_stale')
            for ref in provenance:refs[ref['source_id']]={'source_id':ref['source_id'],'digest':ref['source_digest']}
        refs=[refs[k] for k in sorted(refs)]
        roles=self._effective_roles(c,actor,allowed_projects=allowed_projects,role_ceiling=role_ceiling)
        if not self.proofs_visible(c,actor,refs,roles=roles):raise StoreError(409,'governance_proof_stale')
        # Space always writes project-visible content. Never compile owners input
        # into such a document, even on an Owner's manual request.
        for ref in refs:
            source=self.store._source(c,actor,ref['source_id'])
            if source['visibility']!='project' or source['project_id'] not in doc['project_ids']:
                raise StoreError(409,'governance_scope_mismatch')
        context={'item_id':doc['id'],'base_version':doc['active_version'],'base_digest':doc['base_digest'],
                 'title':doc['title'],'project_ids':sorted(doc['project_ids']),
                 'updates':updates,'edges':sorted(edges,key=lambda e:e['id']),'proofs':refs}
        return doc,item,context

    def _fence(self,c,item_id,lease):
        if lease is None:return
        row=c.execute('SELECT 1 FROM governance_doc_leases WHERE item_id=? AND lease_token=? AND lease_until>?',
                      (item_id,lease,self.clock())).fetchone()
        if not row:raise StoreError(409,'governance_lease_lost')

    @staticmethod
    def _public_draft(row):
        result=dict(row)
        result['source_edge_ids']=json.loads(result.pop('source_edge_ids_json'))
        result['proof_sources']=json.loads(result.pop('proof_source_ids_json'))
        result.pop('context_json',None)
        return result

    def compile_revision_draft(
        self,actor,key,*,origin_mode='manual',lease_token=None,
        cancel_token=None,allowed_projects=None,role_ceiling=None,chat_fence=None,
    ):
        if origin_mode not in ('manual','auto_draft','auto_applied'):raise StoreError(422,'invalid_origin_mode')
        if cancel_token is not None:cancel_token.raise_if_cancelled()
        with self.store.database.connect() as c:
            actor=self.store.actor_by_id(c,actor['id'])
            doc,item,context=self._context(c,actor,key,allowed_projects=allowed_projects,role_ceiling=role_ceiling)
            original=self.space._read_text(doc['base_digest'])
        if self.model is None:raise StoreError(503,'revision_model_unavailable')
        if cancel_token is not None:cancel_token.raise_if_cancelled()
        payload={'original_title':doc['title'],'original_content':original,'updates':context['updates']}
        model_kwargs={'max_tokens':8192}
        if cancel_token is not None:model_kwargs['cancel_token']=cancel_token
        try:
            output,_usage=self.model.complete_json('compile_space_revision',COMPILE_PROMPT,payload,**model_kwargs)
        except TurnCancelledError:
            raise
        except Exception:
            if cancel_token is not None and cancel_token.is_cancelled():
                cancel_token.raise_if_cancelled()
            raise StoreError(503,'revision_model_unavailable') from None
        if cancel_token is not None:cancel_token.raise_if_cancelled()
        try:
            parsed=CompiledRevision.model_validate(output)
            valid={u['edge_id'] for u in context['updates']}
            if (not parsed.summary.strip() or '\x00' in parsed.summary or not parsed.proposed_content.strip()
                    or '\x00' in parsed.proposed_content or parsed.proposed_content.strip()==original.strip()
                    or not set(parsed.applied_edge_ids)<=valid or len(set(parsed.applied_edge_ids))!=len(parsed.applied_edge_ids)):
                raise ValueError('invalid_revision')
            parsed.proposed_content.encode('utf-8');parsed.summary.encode('utf-8')
        except (ValidationError,ValueError,UnicodeError,TypeError):
            raise StoreError(502,'invalid_revision_output') from None
        diff='\n'.join(difflib.unified_diff(original.splitlines(),parsed.proposed_content.splitlines(),
                                         fromfile=f"v{doc['active_version']}/{doc['title']}",tofile=f"draft/{doc['title']}",lineterm=''))+'\n'
        now=self.clock();draft_id=identifier()
        with self.store.database.connect(write=True) as c:
            if cancel_token is not None:cancel_token.raise_if_cancelled()
            if callable(chat_fence):chat_fence(c)
            self._fence(c,doc['id'],lease_token)
            try:current,current_item,fresh=self._context(
                c,actor,key,allowed_projects=allowed_projects,role_ceiling=role_ceiling,
            )
            except StoreError as error:
                if error.status in (403,404):raise
                raise StoreError(409,'governance_proof_stale') from None
            if canonical(fresh)!=canonical(context):raise StoreError(409,'governance_proof_stale')
            if origin_mode!='manual':
                if not self._automation_allowed(c,actor,doc['team_id']):raise StoreError(409,'governance_automation_changed')
                if c.execute("SELECT 1 FROM space_revision_drafts WHERE item_id=? AND base_version=?",(doc['id'],doc['active_version'])).fetchone():
                    raise StoreError(409,'governance_draft_exists')
            if c.execute('SELECT 1 FROM space_items WHERE id=?',(doc['id'],)).fetchone() is None:
                self.space._adopt(c,actor,key,self.space._team(c,actor,doc['team_id']))
            digest=self.space._body_digest(current_item['file_name'],parsed.proposed_content)
            c.execute("UPDATE space_revision_drafts SET status='superseded_by_newer_version',updated_at=? WHERE item_id=? AND base_version=? AND status='draft'",
                      (now,doc['id'],doc['active_version']))
            # Stored context includes all supplied edges/provenance, not just the
            # subset the model claimed it used. Deterministic rechecks remain conservative.
            c.execute('''INSERT INTO space_revision_drafts
                (id,team_id,item_id,base_version,base_digest,title,proposed_content,proposed_digest,diff_text,
                 summary,origin_mode,status,source_edge_ids_json,proof_source_ids_json,context_json,created_by,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,'draft',?,?,?,?,?,?)''',
                (draft_id,doc['team_id'],doc['id'],doc['active_version'],doc['base_digest'],doc['title'],
                 parsed.proposed_content,digest,diff,parsed.summary,origin_mode,
                 canonical([e['id'] for e in context['edges']]),canonical(context['proofs']),canonical(context),actor['id'],now,now))
            if origin_mode!='manual' and team_autonomy_level(c,doc['team_id'])=='full_access' and self._can_auto_apply(
                c,actor,current,context,parsed=parsed,original=original
            ):
                c.execute("UPDATE space_revision_drafts SET origin_mode='auto_applied' WHERE id=?",(draft_id,))
                self._apply(c,actor,draft_id,doc['active_version'],'auto:'+draft_id)
            result=self._public_draft(c.execute('SELECT * FROM space_revision_drafts WHERE id=?',(draft_id,)).fetchone())
            if lease_token:c.execute('DELETE FROM governance_doc_leases WHERE item_id=? AND lease_token=?',(doc['id'],lease_token))
            self.store.database.bump_revision(c)
            return result

    @staticmethod
    def _automation_allowed(c,actor,team_id):
        return (live_doc_auto_enabled() and bot_automation_enabled()
                and team_role(c,team_id,actor['id']) in ('owner','admin')
                and team_autonomy_level(c,team_id)!='manual')

    def _can_auto_apply(self,c,actor,doc,context,*,parsed=None,original=None):
        if len(doc['project_ids'])!=1 or doc['version']!=doc['active_version']:return False
        if doc['stale_recheck'] or doc['expired_ttl'] or not doc['superseded']:return False
        if any(u['edge_id'] not in {e['id'] for e in context['edges']} or
               not u.get('replacement') for u in doc['superseded']):return False
        if parsed is not None:
            required_edges={u['edge_id'] for u in doc['superseded']}
            if not required_edges<=set(parsed.applied_edge_ids):return False
            if original is not None:
                orig_len=len(original.strip())
                prop_len=len(parsed.proposed_content.strip())
                if orig_len>=300 and prop_len<int(orig_len*0.4):return False
        # Superseded anchor edges are necessarily historical. Every replacement
        # carrying new content must be approved, live and free of impact chains.
        for change in doc['superseded']:
            replacement=next((e for e in context['edges'] if e['id']==change['replacement']['id']),None)
            if not replacement or replacement['authority_status']!='approved' or replacement['dependency_state']!='clean':return False
        if any(e['authority_status']=='proposed' or e['dependency_state']=='stale_recheck' for e in context['edges']):return False
        closed_pairs={(change['edge_id'],change['replacement']['id']) for change in doc['superseded']}
        # Inspect all conflicts on the current document, including hidden ones.
        # Only the exact approved override being compiled closes its own conflict;
        # other conflict kinds or unmatched pairs still require human review.
        conflicts=c.execute("""SELECT conflict_kind,affected_edge_id,trigger_edge_id FROM memory_conflicts
            WHERE affected_source_id IN (SELECT value FROM json_each(?)) AND status='open'""",
            (canonical(doc['source_ids']),)).fetchall()
        if any(row['conflict_kind']!='direct_override' or
               (row['affected_edge_id'],row['trigger_edge_id']) not in closed_pairs for row in conflicts):return False
        return all(self.store._source(c,actor,r['source_id'])['visibility']=='project' for r in context['proofs'])

    def _request(self,c,actor,request_id,operation,target,payload):
        row=c.execute('SELECT * FROM governance_requests WHERE actor_id=? AND request_id=?',(actor['id'],request_id)).fetchone()
        if row:
            if (row['operation'],row['target'],row['payload_json'])!=(operation,target,canonical(payload)):
                raise StoreError(409,'governance_request_conflict')
            return json.loads(row['response_json'])

    @staticmethod
    def _save_request(c,actor,request_id,operation,target,payload,response):
        c.execute('INSERT INTO governance_requests VALUES (?,?,?,?,?,?)',
                  (actor['id'],request_id,operation,target,canonical(payload),canonical(response)))

    def _draft(self,c,actor,draft_id):
        row=c.execute('SELECT * FROM space_revision_drafts WHERE id=?',(draft_id,)).fetchone()
        if row is None:raise StoreError(404,'not_found')
        # Full scope write authorization is required even for idempotent mutations.
        doc,item=self.document(c,actor,row['item_id'])
        if not doc['can_edit']:raise StoreError(403,'space_all_scopes_required')
        return row,doc,item

    def _apply(self,c,actor,draft_id,expected,request_id):
        row,doc,item=self._draft(c,actor,draft_id)
        payload={'expected_base_version':expected}
        cached=self._request(c,actor,request_id,'apply',draft_id,payload)
        if cached is not None:return cached
        if not (row['status']=='draft' and expected==row['base_version']==item['active_version']==item['version']
                and item['digest']==row['base_digest']):raise StoreError(409,'space_revision_conflict')
        if not self.proofs_visible(c,actor,json.loads(row['proof_source_ids_json'])):
            raise StoreError(409,'governance_proof_stale')
        try:_d,_i,context=self._context(c,actor,row['item_id'])
        except StoreError:raise StoreError(409,'governance_proof_stale') from None
        if canonical(context)!=row['context_json']:raise StoreError(409,'governance_proof_stale')
        scopes=json.loads(item['project_ids'])
        task=self.space._queue(c,actor,item['id'],row['title'],item['file_name'],row['proposed_digest'],
                               scopes,request_id,action='governance_apply',previous=scopes,origin_draft_id=draft_id)
        version=item['version']+1
        c.execute("UPDATE space_revision_drafts SET status='applied',applied_by=?,applied_version=?,updated_at=? WHERE id=?",
                  (actor['id'],version,self.clock(),draft_id))
        response={'id':draft_id,'status':'applied','applied_version':version,'task_id':task}
        self._save_request(c,actor,request_id,'apply',draft_id,payload,response)
        return response

    def apply_draft(self,actor,draft_id,*,expected_base_version,request_id):
        with self.store.database.connect(write=True) as c:return self._apply(c,actor,draft_id,expected_base_version,request_id)

    def get_draft(self,actor,draft_id):
        with self.store.database.connect() as c:
            row,doc,item=self._draft(c,actor,draft_id)
            if row['status']!='draft' or not self.proofs_visible(c,actor,json.loads(row['proof_source_ids_json'])):
                raise StoreError(404,'not_found')
            try:_doc,_item,context=self._context(c,actor,row['item_id'])
            except StoreError:raise StoreError(404,'not_found') from None
            if canonical(context)!=row['context_json']:raise StoreError(404,'not_found')
            return self._public_draft(row)

    def dismiss_draft(self,actor,draft_id):
        with self.store.database.connect(write=True) as c:
            row,doc,item=self._draft(c,actor,draft_id)
            if row['status'] not in ('draft','dismissed'):raise StoreError(409,'space_revision_conflict')
            c.execute("UPDATE space_revision_drafts SET status='dismissed',updated_at=? WHERE id=?",(self.clock(),draft_id))
            self.store.database.bump_revision(c)
            return {'id':draft_id,'status':'dismissed'}

    def rollback_item(self,actor,key,*,target_version,expected_revision,request_id):
        with self.store.database.connect(write=True) as c:
            doc,item=self.document(c,actor,key)
            if not doc['can_edit']:raise StoreError(403,'space_all_scopes_required')
            payload={'target_version':target_version,'expected_revision':expected_revision}
            cached=self._request(c,actor,request_id,'rollback',doc['id'],payload)
            if cached is not None:return cached
            if expected_revision!=item['version'] or item['version']!=item['active_version']:
                raise StoreError(409,'space_revision_conflict')
            prior=c.execute('SELECT * FROM space_item_revisions WHERE item_id=? AND version=?',(doc['id'],target_version)).fetchone()
            if prior is None:raise StoreError(404,'space_revision_not_found')
            roles=self.store._project_roles(c,actor)
            prior_scopes=json.loads(prior['project_ids'])
            if not set(prior_scopes)<=roles.keys():raise StoreError(404,'not_found')
            # Recalls are authoritative tombstones even for historical content.
            for src in c.execute('SELECT s.* FROM space_sources x JOIN sources s ON s.id=x.source_id WHERE x.item_id=? AND x.version=?',
                                 (doc['id'],target_version)):
                if c.execute('SELECT 1 FROM feishu_recalled_sources WHERE source_id=?',(src['id'],)).fetchone():
                    raise StoreError(409,'governance_proof_stale')
            self.space._read_text(prior['digest'])
            previous_scopes=json.loads(item['project_ids'])
            active_prior=[project for project in prior_scopes if not c.execute(
                'SELECT 1 FROM team_projects WHERE project_id=? AND archived_at IS NOT NULL',(project,)).fetchone()]
            task=self.space._queue(c,actor,doc['id'],prior['title'],prior['file_name'],prior['digest'],prior_scopes,request_id,
                                   action='rollback',previous=previous_scopes)
            if not active_prior:task=doc['id']
            response={'id':doc['id'],'version':item['version']+1,'task_id':task,'target_version':target_version}
            self._save_request(c,actor,request_id,'rollback',doc['id'],payload,response)
            return response

    def process_idle_next(self):
        # No scans, table writes or model calls with either switch off.
        if not live_doc_auto_enabled() or not bot_automation_enabled():return False
        if self.model is None:return False
        with self.store.database.connect() as c:
            candidates=c.execute('''SELECT i.id,i.team_id,m.user_id FROM space_items i
                JOIN team_bot_settings b ON b.team_id=i.team_id AND b.autonomy_level IN ('auto','full_access')
                JOIN team_members m ON m.team_id=i.team_id AND m.role IN ('owner','admin')
                WHERE i.deleted_at IS NULL AND i.version=i.active_version AND i.active_version>0
                AND NOT EXISTS(SELECT 1 FROM space_revision_drafts d WHERE d.item_id=i.id AND d.base_version=i.version)
                AND NOT EXISTS(SELECT 1 FROM governance_doc_leases l WHERE l.item_id=i.id AND l.lease_until>?)
                ORDER BY i.updated_at,i.id,m.user_id''',(self.clock(),)).fetchall()
            ready_candidates=[]
            seen_items=set()
            for candidate in candidates:
                if candidate['id'] in seen_items:continue
                try:
                    actor=self.store.actor_by_id(c,candidate['user_id'])
                    if not self._automation_allowed(c,actor,candidate['team_id']):continue
                    self._context(c,actor,candidate['id'])
                except StoreError:
                    continue
                seen_items.add(candidate['id'])
                ready_candidates.append(candidate)
        for candidate in ready_candidates:
            lease=uuid4().hex
            try:
                with self.store.database.connect(write=True) as c:
                    actor=self.store.actor_by_id(c,candidate['user_id'])
                    if not self._automation_allowed(c,actor,candidate['team_id']):continue
                    doc,item,context=self._context(c,actor,candidate['id'])
                    if c.execute('SELECT 1 FROM space_revision_drafts WHERE item_id=? AND base_version=?',(doc['id'],doc['active_version'])).fetchone():continue
                    held=c.execute('SELECT lease_until FROM governance_doc_leases WHERE item_id=?',(doc['id'],)).fetchone()
                    if held and held[0]>self.clock():continue
                    c.execute('''INSERT INTO governance_doc_leases VALUES (?,?,?) ON CONFLICT(item_id)
                        DO UPDATE SET lease_token=excluded.lease_token,lease_until=excluded.lease_until''',
                        (doc['id'],lease,self.clock()+300))
                self.compile_revision_draft(actor,doc['id'],origin_mode='auto_draft',lease_token=lease)
                return True
            except StoreError:
                # Retain a bounded lease/backoff after failure. Another idle step
                # cannot hot-loop model calls; expiry permits restart recovery.
                continue
        return False
