"""Independent M2 adversarial probes: real transactions, no live models."""

from concurrent.futures import ThreadPoolExecutor
import os
from unittest.mock import patch

import test_schedule_reviews as schedule
import test_autonomy_m2c as gate_tests
import test_autonomy_m2b as policy_tests


class AutonomySafetyTests(schedule.ScheduleFixture):
    drain = gate_tests.AutonomyGateTests.drain
    settings = gate_tests.AutonomyGateTests.settings
    candidate = gate_tests.AutonomyGateTests.candidate
    policy = gate_tests.AutonomyGateTests.policy
    admit = gate_tests.AutonomyGateTests.admit
    dependency = gate_tests.AutonomyGateTests.dependency
    current = gate_tests.AutonomyGateTests.current

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {'HARNESS_BOT_AUTOMATION_ENABLED': '1',
            'HARNESS_OPERATING_MEMORY_AUTO_EXTRACT': '0', 'HARNESS_CHAT_MEMORY_CONTEXT': '0'}))
        super().setUp()
        self.gate = self.app.state.autonomy_gate
        self.settings('full_access')

    def test_mentioning_both_ends_of_dependency_cannot_hide_blast_radius(self):
        self.dependency()
        item = self.candidate(subject='总部办公地址', ready=False)
        with self.store.database.connect() as conn:
            impacts = self.gate.find_blast_radius_in_transaction(conn, self.owner, self.project, 'project',
                '总部办公地址与快递收货地址', '总部办公地址变更，快递收货地址需要同步。')
        self.assertTrue(impacts)

    def test_dispute_reused_pending_inherits_complete_original_dependency_closure(self):
        extra = self.source('采购边界支持材料。')
        self.drain()
        item = self.candidate(ready=False)
        with self.store.database.connect(write=True) as conn:
            digest = conn.execute('SELECT digest FROM sources WHERE id=?', (extra,)).fetchone()[0]
            conn.execute('INSERT INTO schedule_review_dependencies VALUES (?,?,?)', (item['id'], extra, digest))
        self.drain()
        self.gate.execute_auto_approvals_next()
        with self.store.database.connect(write=True) as conn:
            row, _ = self.app.state.reviews._read(conn, self.owner, item['id'])
            new = self.app.state.reviews.create_in_transaction(conn, self.owner, self.team, row['source_id'],
                {k: row[k] for k in ('statement', 'quote', 'subject', 'rule_key')}, reconsideration_of=row['id'])
        result = self.gate.dispute_auto_review(self.users[1], item['id'], reason='重新核实')
        self.assertEqual(result['replacement_review_id'], new)
        with self.store.database.connect() as conn:
            self.assertIsNotNone(conn.execute('SELECT 1 FROM schedule_review_dependencies WHERE review_id=? AND source_id=?', (new, extra)).fetchone())
        self.call('DELETE', '/space/items/'+extra, status=204)
        self.call('GET', '/schedule/reviews/'+new, self.users[1], status=404)

    def test_vote_withdraw_and_auto_execution_interleave_without_double_publish(self):
        item = self.candidate()
        def oppose():
            return self.client.post('/api/v1/schedule/reviews/'+item['id']+'/votes',
                headers={'Authorization':'Bearer '+self.tokens[self.users[1]['id']]}, json={
                    'vote':'oppose','content_digest':item['content_digest'],'request_id':'race-vote'}).status_code
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.submit(oppose), pool.submit(self.gate.execute_auto_approvals_next)
            status, _ = a.result(), b.result()
        detail = self.app.state.reviews.detail(self.owner, item['id'])
        with self.store.database.connect() as conn:
            count = conn.execute('SELECT count(*) FROM knowledge_publications').fetchone()[0]
        if status == 200:
            self.assertEqual((detail['status'], count), ('pending', 0))
            self.call('DELETE', '/schedule/reviews/'+item['id']+'/votes', self.users[1])
            self.admit(item)
            self.assertFalse(self.gate.execute_auto_approvals_next())
        else:
            self.assertEqual((status, detail['status'], count), (409, 'approved', 1))

    def test_private_statistics_and_impacts_unavailable_even_when_ids_guessed(self):
        item = self.candidate(visibility='owners')
        self.policy(item, visibility='owners')
        member = self.users[1]
        self.assertEqual(self.call('GET', f'/projects/{self.project}/autonomy/policies', member)['items'], [])
        self.call('POST', f'/projects/{self.project}/autonomy/replay', member, {}, status=404)
        self.call('GET', '/schedule/reviews/'+item['id'], member, status=404)
        self.call('POST', '/schedule/reviews/'+item['id']+'/dispute', member, {'reason':'guess'}, status=404)

    def test_oppose_response_matches_transaction_final_fallback_state(self):
        item = self.candidate(ready=False)
        result = self.vote(item, self.users[1], -1)
        self.assertEqual(result['auto_approval_state'], 'fallback_manual')
        self.assertEqual(self.app.state.reviews.detail(self.owner, item['id'])['auto_approval_state'], result['auto_approval_state'])

    def test_dispute_invalidates_existing_memory_and_saved_run_without_mutating_history(self):
        import json
        from harness.backend.store import StoreError
        item = self.candidate()
        self.gate.execute_auto_approvals_next()
        item = self.app.state.reviews.detail(self.owner, item['id'])
        source = item['published_source_id']
        memory = self.app.state.operating_memory
        result = memory.record_assertions(self.owner, self.project, source, [{
            'subject': '采购免审额度', 'relation': 'threshold', 'value': '800元', 'quote': item['statement']}],
            trigger_review_id=item['id'], trigger_version_id=item['version_id'])
        edge = result['created_edge_ids'][0]
        memory.edge_detail(self.users[1], self.project, edge)
        record = {'scope_issue':None,'selected_projects':[self.project],'projects':[self.project],
                  'context_refs':[{'source_id':source}],'retrieval':[]}
        raw = json.dumps(record)
        with self.store.database.connect(write=True) as c:
            c.execute('INSERT INTO qa_runs VALUES (?,?,?,?,?)', ('saved','chat:safety',self.users[1]['id'],1.,raw))
        self.app.state.qa.run(self.users[1], 'saved')
        self.gate.dispute_auto_review(self.users[1], item['id'], reason='核实关联影响')
        for read in (lambda: memory.edge_detail(self.users[1],self.project,edge),
                     lambda: self.app.state.qa.run(self.users[1],'saved')):
            with self.assertRaises(StoreError) as denied: read()
            self.assertEqual(denied.exception.status,404)
        with self.store.database.connect() as c:
            self.assertEqual(c.execute("SELECT record FROM qa_runs WHERE id='saved'").fetchone()[0],raw)
            self.assertEqual(c.execute('SELECT count(*) FROM memory_edges WHERE id=?',(edge,)).fetchone()[0],1)

    def test_multi_speaker_supporting_evidence_blocks_auto_approval(self):
        self.settings('auto')
        item = self.candidate(author=self.owner, ready=False)
        self.policy(item, user=self.owner)
        extra_text = '另一位成员补充：具体执行按群内通知为准。'
        extra_sid = self.store.queue_import(self.users[1], self.project, 'extra.md', extra_text, [], 'project', 'extra-req')['id']
        self.drain()
        with self.store.database.connect(write=True) as conn:
            self.app.state.reviews.append_evidence(conn, self.owner, item['id'], extra_sid, extra_text)
            self.gate.evaluate_review_admission_in_transaction(conn, item['id'], evidence_source_ids=[item['source_id'], extra_sid])
        self.drain()
        self.assertFalse(self.gate.execute_auto_approvals_next())
        self.assertEqual(self.app.state.reviews.detail(self.owner, item['id'])['status'], 'pending')

    def test_unrelated_write_transaction_skips_policy_reconcile_and_list_skips_graph_scan(self):
        self.dependency()
        self.settings('auto')
        item = self.candidate(subject='总部办公地址')
        self.policy(item)
        with patch.object(self.app.state.autonomy_policies, 'is_policy_live_in_transaction', wraps=self.app.state.autonomy_policies.is_policy_live_in_transaction) as spy:
            with self.store.database.connect(write=True) as conn:
                conn.execute("INSERT INTO qa_runs VALUES ('probe','c:1',?,1.0,'{}')", (self.owner['id'],))
            self.assertEqual(spy.call_count, 0)
        with patch.object(self.gate, 'impact_warnings_in_transaction', wraps=self.gate.impact_warnings_in_transaction) as list_spy:
            listed = self.app.state.reviews.list(self.owner, self.team, status='pending')['items']
            self.assertTrue(listed)
            self.assertEqual(list_spy.call_count, 0)
            detail = self.app.state.reviews.detail(self.owner, item['id'])
            self.assertEqual(len(detail['impact_warnings']), 1)
            self.assertEqual(list_spy.call_count, 1)


class ReplayDecisionSafetyTests(schedule.ScheduleFixture):
    history = policy_tests.AutonomyPolicyTests.history
    drain = policy_tests.AutonomyPolicyTests.drain
    replay = policy_tests.AutonomyPolicyTests.replay
    decision = policy_tests.AutonomyPolicyTests.decision

    def setUp(self):
        super().setUp()
        self.stamp = 1000.
        self.app.state.reviews.clock = lambda: self.stamp
        self.base = f'/projects/{self.project}/autonomy'
    def test_terminal_owner_decision_cannot_be_silently_relearned_from_same_history(self):
        for _ in range(2):
            self.history()
        policy = self.replay()['items'][0]
        self.decision(policy, 'reject')
        self.assertEqual(self.replay()['items'], [])
        for _ in range(2):
            self.history()
        self.assertTrue(self.replay()['items'])

    def test_legacy_terminal_audit_without_revision_uses_decision_time_not_policy_creation(self):
        self.app.state.autonomy_policies.clock = lambda: self.stamp
        self.history()
        self.history()
        policy = self.replay()['items'][0]
        self.decision(policy, 'reject')
        with self.store.database.connect(write=True) as c:
            c.execute("UPDATE policy_audit SET detail_json=json_remove(detail_json,'$.revision') WHERE operation='reject'")
        self.assertEqual(self.replay()['items'], [])
        self.history()
        self.history()
        self.assertTrue(self.replay()['items'])
