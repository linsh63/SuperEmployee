"""Project memory uses real SQLite authorization and immutable source versions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from harness.backend import create_app  # noqa: F401
from harness.backend.store import BackendStore, StoreError


class MemoryClient:
    def __init__(self):
        self.calls, self.documents = [], {}
        self.on_retain = self.on_recall = None
        self.fail_retain = self.fail_delete = False

    def create_bank(self, **kw):
        self.calls.append(('create', kw))

    def retain(self, **kw):
        self.calls.append(('retain', kw))
        if self.on_retain:
            self.on_retain()
        if self.fail_retain:
            raise RuntimeError('PRIVATE_KEY must not enter durable state')
        self.documents[kw['bank_id']] = kw
        return SimpleNamespace(success=True, var_async=False, items_count=1, usage=None)

    def recall(self, **kw):
        self.calls.append(('recall', kw))
        if self.on_recall:
            self.on_recall()
        doc = self.documents[kw['bank_id']]
        return SimpleNamespace(results=[SimpleNamespace(id='fact-1', text=doc['content'],
                                    type='world', document_id=doc['document_id'])])

    def delete_bank(self, bank_id):
        self.calls.append(('delete', {'bank_id': bank_id}))
        if self.fail_delete:
            raise RuntimeError('PRIVATE_KEY')
        self.documents.pop(bank_id, None)

    def close(self):
        pass


class ProjectMemoryTests(unittest.TestCase):
    def setUp(self):
        from harness.memory.service import ProjectMemory
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = BackendStore(self.root)
        self.owner = self.store.bootstrap_admin('owner@example.com', 'fixture-password')
        self.member = self.store.create_user('member@example.com', 'fixture-password')
        self.outsider = self.store.create_user('outsider@example.com', 'fixture-password')
        self.a = self.store.create_project(self.owner, 'project-A')['id']
        self.b = self.store.create_project(self.owner, 'project-B')['id']
        self.store.set_membership(self.owner, self.a, self.member['id'], 'member')
        self.client = MemoryClient()
        self.memory = ProjectMemory(self.store, self.client)

    def upload(self, body='Project A: reward is 15 days.', project=None, visibility='project'):
        row = self.store.queue_import(self.owner, project or self.a, 'fixture.md', body, [], visibility, 'fixture')
        self.assertTrue(self.store.process_next())
        return row['id']

    def ready(self, source):
        entry = self.memory.enqueue(self.owner, source)
        self.assertTrue(self.memory.process_next())
        self.assertEqual(self.memory.status(self.owner, source)['state'], 'ready')
        return entry

    def test_round_trip_carries_source_project_status_and_does_not_build_personal_memory(self):
        source = self.upload()
        entry = self.ready(source)
        result = self.memory.recall(self.member, self.a, 'What is the reward?')
        self.assertEqual(result['memories'][0]['source_id'], source)
        self.assertEqual(result['memories'][0]['project_id'], self.a)
        self.assertEqual(result['scope'], 'project')
        retained = next(kw for name, kw in self.client.calls if name == 'retain')
        self.assertEqual(retained['metadata']['source_id'], source)
        self.assertFalse(retained['retain_async'])
        self.assertTrue(any('personal' in kw.get('retain_mission', '').lower()
                            for name, kw in self.client.calls if name == 'create'))

    def test_cross_project_and_owner_only_banks_are_not_queried(self):
        ordinary = self.upload()
        restricted = self.upload('secret-owner-policy', visibility='owners')
        foreign = self.upload('foreign project', project=self.b)
        entries = {key: self.ready(key) for key in (ordinary, restricted, foreign)}
        self.client.calls.clear()
        result = self.memory.recall(self.member, self.a, 'policy')
        self.assertEqual({m['source_id'] for m in result['memories']}, {ordinary})
        queried = {kw['bank_id'] for name, kw in self.client.calls if name == 'recall'}
        self.assertEqual(queried, {entries[ordinary]['bank_id']})
        with self.assertRaises(StoreError):
            self.memory.recall(self.member, self.b, 'foreign')

    def test_member_revocation_applies_immediately_without_deleting_other_members_memory(self):
        source = self.upload()
        entry = self.ready(source)
        self.store.set_membership(self.owner, self.a, self.member['id'], None)
        self.client.calls.clear()
        with self.assertRaises(StoreError):
            self.memory.recall(self.member, self.a, 'policy')
        self.assertFalse(self.client.calls)
        self.assertTrue(self.memory.recall(self.owner, self.a, 'policy')['memories'])
        self.assertIn(entry['bank_id'], self.client.documents)

    def test_permission_revocation_while_recall_is_running_discards_result(self):
        self.ready(self.upload())
        self.client.on_recall = lambda: self.store.set_membership(self.owner, self.a, self.member['id'], None)
        with self.assertRaises(StoreError):
            self.memory.recall(self.member, self.a, 'policy')

    def test_duplicate_enqueue_and_restart_do_not_repeat_retain(self):
        from harness.memory.service import ProjectMemory
        source = self.upload()
        first = self.ready(source)
        self.assertEqual(self.memory.enqueue(self.owner, source)['id'], first['id'])
        restarted = ProjectMemory(BackendStore(self.root), self.client)
        self.assertFalse(restarted.process_next())
        self.assertEqual(sum(name == 'retain' for name, _ in self.client.calls), 1)

    def test_withdraw_blocks_reads_before_failed_external_cleanup_then_retries(self):
        source = self.upload()
        entry = self.ready(source)
        self.client.fail_delete = True
        self.memory.withdraw(self.owner, source)
        self.assertEqual(self.memory.recall(self.member, self.a, 'policy')['memories'], [])
        self.assertTrue(self.memory.process_next())
        self.assertIn(entry['bank_id'], self.client.documents)
        self.assertEqual(self.memory.status(self.owner, source)['state'], 'withdrawn')
        self.client.fail_delete = False
        self.memory.retry(self.owner, source)
        self.assertTrue(self.memory.process_next())
        self.assertNotIn(entry['bank_id'], self.client.documents)
        self.assertEqual(self.memory.status(self.owner, source)['state'], 'deleted')

    def test_withdraw_during_retain_cannot_reactivate_the_entry(self):
        source = self.upload()
        self.memory.enqueue(self.owner, source)
        self.client.on_retain = lambda: self.memory.withdraw(self.owner, source)
        self.assertTrue(self.memory.process_next())
        self.assertEqual(self.memory.status(self.owner, source)['state'], 'withdrawn')
        self.assertEqual(self.memory.recall(self.member, self.a, 'policy')['memories'], [])
        self.assertTrue(self.memory.process_next())
        self.assertEqual(self.memory.status(self.owner, source)['state'], 'deleted')

    def test_source_mutation_invalidates_old_memory_before_any_recall_call(self):
        source = self.upload()
        self.ready(source)
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE sources SET digest=? WHERE id=?', ('changed', source))
        self.client.calls.clear()
        self.assertEqual(self.memory.recall(self.member, self.a, 'policy')['memories'], [])
        self.assertFalse(self.client.calls)

    def test_unpublished_governed_sources_do_not_enter_knowledge_context(self):
        row = self.store.queue_import(self.owner, self.a, 'proposal.md', 'Proposed: 20%.', [],
                                      'project', 'proposal', governed=True)
        self.store.process_next()
        self.ready(row['id'])
        self.assertEqual(self.memory.recall(self.member, self.a, 'weight')['memories'], [])

    def test_revoke_writer_before_job_means_no_external_model_call(self):
        source = self.upload()
        self.memory.enqueue(self.member, source)
        self.store.set_membership(self.owner, self.a, self.member['id'], None)
        self.client.calls.clear()
        self.assertTrue(self.memory.process_next())
        self.assertFalse(self.client.calls)
        self.assertEqual(self.memory.status(self.owner, source)['state'], 'failed')

    def test_failures_are_persisted_with_safe_codes_and_only_explicit_retry_runs(self):
        source = self.upload()
        self.memory.enqueue(self.owner, source)
        self.client.fail_retain = True
        self.memory.process_next()
        state = self.memory.status(self.owner, source)
        self.assertEqual(state['state'], 'failed')
        self.assertNotIn('PRIVATE', str(state))
        self.assertFalse(self.memory.process_next())
        self.client.fail_retain = False
        self.memory.retry(self.owner, source)
        self.assertTrue(self.memory.process_next())
        self.assertEqual(self.memory.status(self.owner, source)['state'], 'ready')

    def test_shared_and_personal_scope_are_not_accepted(self):
        source = self.upload(project='shared')
        with self.assertRaises(StoreError):
            self.memory.enqueue(self.owner, source)
        with self.assertRaises(StoreError):
            self.memory.recall(self.owner, 'personal', 'preferences')

    def test_worker_discovery_is_automatic_and_respects_explicit_withdrawal(self):
        source = self.upload()
        self.assertTrue(self.memory.discover_next())
        self.assertTrue(self.memory.process_next())
        self.memory.withdraw(self.owner, source)
        self.memory.process_next()
        self.assertFalse(self.memory.discover_next())
        with self.assertRaises(StoreError):
            self.memory.enqueue(self.member, source)
        self.assertEqual(self.memory.enqueue(self.owner, source)['state'], 'queued')

    def test_reconciliation_detects_source_retirement_but_not_one_member_leaving(self):
        source = self.upload()
        self.ready(source)
        self.store.set_membership(self.owner, self.a, self.member['id'], None)
        self.assertFalse(self.memory.reconcile_next())
        self.assertEqual(self.memory.status(self.owner, source)['state'], 'ready')
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE sources SET status='failed' WHERE id=?", (source,))
        self.assertTrue(self.memory.reconcile_next())
        self.assertTrue(self.memory.process_next())
        self.assertEqual(self.memory.recall(self.owner, self.a, 'policy')['memories'], [])

    def test_visibility_downgrade_is_checked_from_current_backend_not_write_metadata(self):
        source = self.upload()
        self.ready(source)
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE sources SET visibility='owners' WHERE id=?", (source,))
        self.client.calls.clear()
        self.assertEqual(self.memory.recall(self.member, self.a, 'policy')['memories'], [])
        self.assertFalse(self.client.calls)

    def test_failed_foreign_provenance_never_returns_partial_memories(self):
        source = self.upload()
        self.ready(source)
        self.client.recall = lambda **kw: SimpleNamespace(results=[SimpleNamespace(
            id='foreign-fact', text='foreign', type='world', document_id='wrong')])
        with self.assertRaises(StoreError) as caught:
            self.memory.recall(self.member, self.a, 'policy')
        self.assertEqual(caught.exception.code, 'memory_provenance_invalid')

    def test_same_source_moved_to_another_project_cannot_move_its_memory(self):
        source = self.upload()
        self.ready(source)
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE sources SET project_id=? WHERE id=?', (self.b,source))
        self.client.calls.clear()
        self.assertEqual(self.memory.recall(self.owner,self.b,'policy')['memories'],[])
        self.assertFalse(self.client.calls)

    def test_source_reader_revocation_and_retirement_apply_without_new_memory_write(self):
        from time import time
        source = self.upload()
        with self.store.database.connect(write=True) as conn:
            conn.execute("""INSERT INTO containers
                (id,name,kind,digest,fingerprint,actor_id,request_id,created_at,status)
                VALUES ('fixture-container','meeting','meeting','digest','fingerprint',?,'fixture',?,'classified')""",
                (self.owner['id'],time()))
            conn.execute("""INSERT INTO segments
                (id,container_id,ordinal,kind,method,project_ids,origin,reference_origins)
                VALUES ('fixture-segment','fixture-container',1,'fact','fixture',?,'{}','[]')""",
                ('["'+self.a+'"]',))
            conn.execute("INSERT INTO source_projections VALUES (?,'fixture-segment',0)", (source,))
            conn.executemany("INSERT INTO container_readers VALUES ('fixture-container',?)",
                             [(self.owner['id'],),(self.member['id'],)])
        self.ready(source)
        with self.store.database.connect(write=True) as conn:
            conn.execute("DELETE FROM container_readers WHERE container_id='fixture-container' AND user_id=?",
                         (self.member['id'],))
        self.client.calls.clear()
        self.assertEqual(self.memory.recall(self.member,self.a,'policy')['memories'],[])
        self.assertFalse(self.client.calls)
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE source_projections SET retired=1 WHERE source_id=?',(source,))
        self.assertEqual(self.memory.recall(self.owner,self.a,'policy')['memories'],[])
        self.assertTrue(self.memory.reconcile_next())
        self.assertTrue(self.memory.process_next())

    def test_request_role_ceiling_does_not_expand_to_new_owner_rights(self):
        ordinary=self.upload()
        restricted=self.upload('owner-secret',visibility='owners')
        self.ready(ordinary)
        self.ready(restricted)
        self.client.calls.clear()
        result=self.memory.recall(self.owner,self.a,'policy',role_ceiling={self.a:'member'})
        self.assertEqual({m['source_id'] for m in result['memories']},{ordinary})
        self.assertEqual(sum(name=='recall' for name,_ in self.client.calls),1)

    def test_read_budget_marks_partial_instead_of_claiming_full_memory_retrieval(self):
        from unittest.mock import patch
        self.ready(self.upload())
        self.client.calls.clear()
        self.memory.read_budget_seconds=.1
        with patch('harness.memory.service.perf_counter',side_effect=[0.,1.]):
            result=self.memory.recall(self.member,self.a,'policy')
        self.assertTrue(result['partial'])
        self.assertEqual(result['queried_banks'],0)
        self.assertFalse(self.client.calls)

    def test_retain_uses_source_observation_time_instead_of_sync_time(self):
        source=self.upload()
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE jobs SET enqueued_at=1700000000 WHERE source_id=?',(source,))
        self.ready(source)
        call=next(kw for name,kw in self.client.calls if name=='retain')
        self.assertEqual(call['timestamp'].timestamp(),1700000000)

    def test_expired_claim_is_recovered_and_exhaustion_does_not_loop_forever(self):
        source=self.upload()
        self.memory.enqueue(self.owner,source)
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE project_memories SET state='running',attempts=2,lease_token='old',lease_until=0")
        self.assertTrue(self.memory.process_next())
        self.assertEqual(self.memory.status(self.owner,source)['attempts'],3)
        self.assertEqual(self.memory.status(self.owner,source)['state'],'ready')
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE project_memories SET state='running',attempts=3,lease_token='old',lease_until=0")
        self.client.calls.clear()
        self.assertFalse(self.memory.process_next())
        self.assertEqual(self.memory.status(self.owner,source)['error'],'lease_expired')
        self.assertFalse(self.client.calls)

    def test_concurrent_enqueue_preserves_one_active_entry(self):
        from concurrent.futures import ThreadPoolExecutor
        source=self.upload()
        with ThreadPoolExecutor(max_workers=3) as pool:
            rows=list(pool.map(lambda _: self.memory.enqueue(self.owner,source),range(6)))
        self.assertEqual(len({row['id'] for row in rows}),1)
        self.memory.process_next()
        self.assertFalse(self.memory.process_next())
        self.assertEqual(sum(name=='retain' for name,_ in self.client.calls),1)

    def test_publication_version_change_keeps_current_and_historical_memory_separate(self):
        from time import time
        from harness.backend.knowledge import ChangeService
        from harness.qa.service import AnswerService
        from tests.test_project_memory_api import Embeddings
        qa=AnswerService(self.store,None,Embeddings())
        changes=ChangeService(self.store,qa)
        def stage(body,base=None):
            row=self.store.queue_import(self.owner,self.a,'rule.md',body,[],'project',body,governed=True)
            self.store.process_next()
            while qa.retriever.index_next():
                pass
            source=row['id']
            self.ready(source)
            change=changes.propose(self.owner,project_id=self.a,rule_key='release-window',source_id=source,
                                   base_version_id=base)
            changes.publish(self.owner,change['id'],confirmed=True,effective_at=None,request_id=body)
            return source,change['id']
        old,version=stage('Release starts at 09:40 UTC.')
        with self.store.database.connect() as conn:
            earlier=(self.store.database.revision(conn),time())
        new,_=stage('Release starts at 10:30 UTC.',version)
        self.client.calls.clear()
        current=self.memory.recall(self.member,self.a,'release window')
        self.assertEqual({item['source_id'] for item in current['memories']},{new})
        historical=self.memory.recall(self.member,self.a,'release window',snapshot=earlier)
        self.assertEqual({item['source_id'] for item in historical['memories']},{old})
        from datetime import datetime,timezone
        query_call=[kwargs for operation,kwargs in self.client.calls if operation=='recall'][-1]
        self.assertEqual(query_call['query_timestamp'],datetime.fromtimestamp(earlier[1],timezone.utc).isoformat())

    def test_owner_can_take_over_retry_after_original_writer_leaves(self):
        source=self.upload()
        self.memory.enqueue(self.member,source)
        self.store.set_membership(self.owner,self.a,self.member['id'],None)
        self.memory.process_next()
        self.assertEqual(self.memory.status(self.owner,source)['state'],'failed')
        self.memory.retry(self.owner,source)
        self.memory.process_next()
        self.assertEqual(self.memory.status(self.owner,source)['state'],'ready')

    def test_forget_before_enrollment_prevents_later_automatic_discovery(self):
        source=self.upload()
        self.memory.withdraw(self.owner,source)
        self.assertEqual(self.memory.status(self.owner,source)['state'],'withdrawn')
        self.assertFalse(self.memory.discover_next())
        self.memory.process_next()
        self.assertEqual(self.memory.status(self.owner,source)['state'],'deleted')
        self.assertFalse(self.memory.discover_next())
        self.assertFalse(any(name=='retain' for name,_ in self.client.calls))

    def test_late_write_after_cleanup_schedules_another_cleanup_without_reviving_reads(self):
        source=self.upload()
        entry=self.memory.enqueue(self.owner,source)
        def cleanup_before_write_returns():
            self.memory.withdraw(self.owner,source)
            with self.store.database.connect(write=True) as conn:
                conn.execute('UPDATE project_memories SET lease_until=0 WHERE id=?',(entry['id'],))
            self.assertTrue(self.memory.process_next())
            self.assertEqual(self.memory.status(self.owner,source)['state'],'deleted')
        self.client.on_retain=cleanup_before_write_returns
        self.memory.process_next()
        self.assertIn(entry['bank_id'],self.client.documents)
        self.assertEqual(self.memory.status(self.owner,source)['state'],'withdrawn')
        self.assertEqual(self.memory.recall(self.member,self.a,'policy')['memories'],[])
        self.memory.process_next()
        self.assertNotIn(entry['bank_id'],self.client.documents)
        self.assertEqual(self.memory.status(self.owner,source)['state'],'deleted')

    def test_request_snapshot_does_not_query_sources_indexed_after_it(self):
        from time import time
        from harness.qa.service import AnswerService
        from tests.test_project_memory_api import Embeddings
        with self.store.database.connect() as conn:
            earlier=(self.store.database.revision(conn),time())
        source=self.upload()
        qa=AnswerService(self.store,None,Embeddings())
        while qa.retriever.index_next():
            pass
        self.ready(source)
        self.client.calls.clear()
        self.assertEqual(self.memory.recall(self.member,self.a,'policy',snapshot=earlier)['memories'],[])
        self.assertFalse(self.client.calls)

    def test_changed_source_is_automatically_rebuilt_but_explicit_withdrawal_stays_off(self):
        source=self.upload()
        old=self.ready(source)
        body='Updated project rule: reward is 30 days.'
        digest=self.store.blobs.put(body.encode())
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE sources SET digest=? WHERE id=?',(digest,source))
            conn.execute('UPDATE source_fts SET body=? WHERE source_id=?',(body,source))
        self.assertTrue(self.memory.reconcile_next())
        self.memory.process_next()
        self.assertTrue(self.memory.discover_next())
        self.memory.process_next()
        current=self.memory.status(self.owner,source)
        self.assertNotEqual(current['bank_id'],old['bank_id'])
        self.assertEqual(current['state'],'ready')
        self.assertTrue(any('30 days' in m['text'] for m in self.memory.recall(self.member,self.a,'reward')['memories']))
        self.memory.withdraw(self.owner,source)
        self.memory.process_next()
        body='Another edit after explicit withdrawal.'
        digest=self.store.blobs.put(body.encode())
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE sources SET digest=? WHERE id=?',(digest,source))
            conn.execute('UPDATE source_fts SET body=? WHERE source_id=?',(body,source))
        self.assertFalse(self.memory.discover_next())

    def test_cleanup_retries_without_needing_access_to_failed_source_content(self):
        source=self.upload()
        entry=self.ready(source)
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE sources SET status='failed' WHERE id=?",(source,))
        self.memory.reconcile_next()
        self.client.fail_delete=True
        self.memory.process_next()
        self.assertFalse(self.memory.process_next())
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE project_memories SET lease_until=0 WHERE id=?',(entry['id'],))
        self.client.fail_delete=False
        self.assertTrue(self.memory.process_next())
        self.assertEqual(self.memory.status(self.owner,source)['state'],'deleted')

    def test_retry_audit_keeps_request_principals_and_original_importer(self):
        source=self.upload()
        entry=self.memory.enqueue(self.member,source)
        self.client.fail_retain=True
        self.memory.process_next()
        self.memory.retry(self.owner,source)
        with self.store.database.connect() as conn:
            events=[tuple(r) for r in conn.execute('SELECT actor_id,operation FROM project_memory_events WHERE memory_id=? ORDER BY id',
                                                 (entry['id'],))]
            original_importer=conn.execute('SELECT imported_by FROM sources WHERE id=?',(source,)).fetchone()[0]
        self.assertEqual(events,[(self.member['id'],'enqueue'),(self.owner['id'],'retry')])
        self.assertEqual(original_importer,self.owner['id'])

    def test_old_deleted_entries_stay_opted_out_when_new_settings_are_migrated(self):
        from harness.memory.service import ProjectMemory
        source=self.upload()
        self.ready(source)
        self.memory.withdraw(self.owner,source)
        self.memory.process_next()
        with self.store.database.connect(write=True) as conn:
            conn.execute('DELETE FROM project_memory_source_settings WHERE source_id=?',(source,))
        upgraded=ProjectMemory(BackendStore(self.root),self.client)
        self.assertFalse(upgraded.discover_next())
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT enabled FROM project_memory_source_settings WHERE source_id=?',
                                          (source,)).fetchone()[0],0)

    def test_withdrawal_before_source_import_finishes_remains_effective_after_import(self):
        source=self.store.queue_import(self.owner,self.a,'later.md','Later project content.',[],
                                       'project','queued-source')['id']
        self.memory.withdraw(self.owner,source)
        self.assertEqual(self.memory.status(self.owner,source)['state'],'withdrawn')
        self.store.process_next()
        self.memory.process_next()
        self.assertFalse(self.memory.discover_next())
        self.assertFalse(any(name=='retain' for name,_ in self.client.calls))

    def test_cleanup_failure_stops_after_three_attempts_and_owner_can_retry(self):
        source=self.upload()
        entry=self.ready(source)
        self.memory.withdraw(self.owner,source)
        self.client.fail_delete=True
        for _ in range(3):
            with self.store.database.connect(write=True) as conn:
                conn.execute('UPDATE project_memories SET lease_until=0 WHERE id=?',(entry['id'],))
            self.assertTrue(self.memory.process_next())
        self.assertFalse(self.memory.process_next())
        self.assertEqual(self.memory.status(self.owner,source)['cleanup_attempts'],3)
        self.client.fail_delete=False
        self.memory.retry(self.owner,source)
        self.memory.process_next()
        self.assertEqual(self.memory.status(self.owner,source)['state'],'deleted')

    def test_revocation_during_bank_creation_stops_before_model_retention(self):
        source=self.upload()
        self.memory.enqueue(self.member,source)
        original=self.client.create_bank
        def create(**kwargs):
            original(**kwargs)
            self.store.set_membership(self.owner,self.a,self.member['id'],None)
        self.client.create_bank=create
        self.memory.process_next()
        self.assertFalse(any(name=='retain' for name,_ in self.client.calls))
        self.assertEqual(self.memory.status(self.owner,source)['state'],'failed')

    def test_withdrawal_during_bank_creation_stops_before_model_retention(self):
        source=self.upload()
        self.memory.enqueue(self.owner,source)
        original=self.client.create_bank
        def create(**kwargs):
            original(**kwargs)
            self.memory.withdraw(self.owner,source)
        self.client.create_bank=create
        self.memory.process_next()
        self.assertFalse(any(name=='retain' for name,_ in self.client.calls))
        self.assertEqual(self.memory.status(self.owner,source)['state'],'withdrawn')


if __name__ == '__main__':
    unittest.main()
