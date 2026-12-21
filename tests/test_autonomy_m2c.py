"""Two-stage automatic approval and append-only dispute safety, entirely offline."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

import test_schedule_reviews as schedule
from harness.backend.knowledge import active_version, version_filter


class AutonomyGateTests(schedule.ScheduleFixture):
    def setUp(self):
        self.env = self.enterContext(patch.dict(os.environ, {
            'HARNESS_BOT_AUTOMATION_ENABLED': '1', 'HARNESS_OPERATING_MEMORY_AUTO_EXTRACT': '0',
            'HARNESS_CHAT_MEMORY_CONTEXT': '0',
        }))
        super().setUp()
        self.gate = self.app.state.autonomy_gate
        self.settings('auto')

    def settings(self, level, memory=False):
        return self.call('PUT', f'/teams/{self.team}/bot-settings', body={
            'autonomy_level': level, 'capabilities': {'teamMemory': memory}})

    def drain(self):
        while self.app.state.mixed.process_next():
            pass
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

    def candidate(self, *, author=None, subject='采购免审额度', visibility='project', amount=800, ready=True):
        author = author or self.owner
        text = f'采购免审额度调整为{amount}元，外包采购不适用。批次{uuid4().hex}'
        sid = self.store.queue_import(author, self.project, uuid4().hex+'.md', text, [], visibility, uuid4().hex)['id']
        self.drain()
        with self.store.database.connect(write=True) as conn:
            rid = self.app.state.reviews.create_in_transaction(conn, self.owner, self.team, sid, {
                'statement': f'采购免审额度调整为{amount}元，外包采购不适用。', 'quote': text, 'subject': subject})
            self.gate.evaluate_review_admission_in_transaction(conn, rid, evidence_source_ids=[sid])
        if ready:
            self.drain()
        return self.app.state.reviews.detail(self.owner, rid)

    def policy(self, item, *, user=None, visibility=None):
        user = user or self.owner
        with self.store.database.connect() as conn:
            rule = conn.execute('SELECT rule_key FROM schedule_reviews WHERE id=?', (item['id'],)).fetchone()[0]
        return self.call('POST', f'/projects/{self.project}/autonomy/policies', body={
            'authorized_user_id': user['id'], 'visibility': visibility or 'project',
            'scope_kind': 'rule_key', 'scope_key': rule, 'scope_label': '采购额度', 'summary': '明确授权'}, status=201)

    def admit(self, item):
        with self.store.database.connect(write=True) as conn:
            self.gate.evaluate_review_admission_in_transaction(conn, item['id'])
        return self.app.state.reviews.detail(self.owner, item['id'])

    def current(self, rule):
        with self.store.database.connect() as conn:
            sql, args = active_version('p', (self.store.database.revision(conn), self.gate.clock()+1))
            row = conn.execute(f'SELECT * FROM knowledge_publications p WHERE p.project_id=? AND p.rule_key=? AND {sql}',
                               (self.project, rule, *args)).fetchone()
            return dict(row) if row else None

    def test_global_off_is_default_and_zero_auto_side_effects(self):
        from harness.autonomy.gate import bot_automation_enabled
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(bot_automation_enabled())
        for value in ('1', 'true', 'yes', 'on'):
            with patch.dict(os.environ, {'HARNESS_BOT_AUTOMATION_ENABLED': value}):
                self.assertTrue(bot_automation_enabled())
        self.settings('full_access', memory=True)
        with patch.dict(os.environ, {'HARNESS_BOT_AUTOMATION_ENABLED': '0'}):
            item = self.candidate()
            self.assertIsNone(item['auto_approval_state'])
            self.assertFalse(self.gate.execute_auto_approvals_next())
            with self.store.database.connect() as conn:
                self.assertEqual(conn.execute('SELECT count(*) FROM memory_extract_jobs').fetchone()[0], 0)

    def test_auto_policy_publishes_once_when_index_ready_and_notifies_all(self):
        item = self.candidate(ready=False)
        self.policy(item)
        marked = self.admit(item)
        self.assertEqual(marked['auto_approval_state'], 'eligible')
        self.assertFalse(self.gate.execute_auto_approvals_next())
        self.drain()
        self.assertTrue(self.gate.execute_auto_approvals_next())
        self.assertFalse(self.gate.execute_auto_approvals_next())
        result = self.app.state.reviews.detail(self.owner, item['id'])
        self.assertEqual((result['status'], result['approval_mode'], result['auto_approval_state']),
                         ('approved', 'auto_policy', 'approved'))
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT auto_approved_count FROM project_policies').fetchone()[0], 1)
            self.assertEqual(conn.execute('SELECT count(*) FROM schedule_notices WHERE review_id=?', (item['id'],)).fetchone()[0], 4)
            self.assertEqual(conn.execute('SELECT count(*) FROM knowledge_publications').fetchone()[0], 1)

    def test_no_policy_member_or_unknown_initiator_never_gets_owner_shortcut(self):
        for author in (self.owner, self.users[1]):
            item = self.candidate(author=author, subject=author['id'])
            self.assertIsNone(item['auto_approval_state'])
        self.settings('full_access')
        owner = self.candidate()
        self.assertEqual(owner['auto_approval_state'], 'eligible')
        member = self.candidate(author=self.users[1], subject='王总说按此执行')
        self.assertIsNone(member['auto_approval_state'])
        anonymous = self.candidate(subject='会议纪要')
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE schedule_reviews SET initiator_user_id=NULL WHERE id=?', (anonymous['id'],))
            self.gate.evaluate_review_admission_in_transaction(conn, anonymous['id'])
        self.assertNotEqual(self.app.state.reviews.detail(self.owner, anonymous['id'])['auto_approval_state'], 'eligible')

    def test_opposition_before_ready_immediately_trips_and_preserves_manual_review(self):
        item = self.candidate(ready=False)
        policy = self.policy(item)
        self.admit(item)
        self.vote(item, self.users[1], -1)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT status,trip_reason FROM project_policies WHERE id=?', (policy['id'],)).fetchone()[:],
                             ('tripped', 'member_opposed'))
            row = conn.execute('SELECT status,auto_approval_state FROM schedule_reviews WHERE id=?', (item['id'],)).fetchone()
            self.assertEqual(tuple(row), ('pending', 'fallback_manual'))
        self.drain()
        self.gate.execute_auto_approvals_next()
        self.assertEqual(self.app.state.reviews.detail(self.owner, item['id'])['status'], 'pending')

    def test_team_manual_and_member_loss_trip_in_same_write_transaction(self):
        item = self.candidate(author=self.users[1])
        policy = self.policy(item, user=self.users[1])
        self.admit(item)
        with self.store.database.connect(write=True) as conn:
            conn.execute('DELETE FROM memberships WHERE project_id=? AND user_id=?', (self.project, self.users[1]['id']))
        self.assertEqual(self.call('GET', f'/projects/{self.project}/autonomy/policies')['items'][0]['status'], 'tripped')
        second = self.candidate(subject='另一规则', ready=False)
        p2 = self.policy(second)
        self.admit(second)
        self.settings('manual')
        # Switching team to manual downgrades eligible pending reviews WITHOUT destroying active policies.
        self.assertEqual(self.app.state.reviews.detail(self.owner, second['id'])['auto_approval_state'], 'fallback_manual')
        by_id = {p['id']: p for p in self.call('GET', f'/projects/{self.project}/autonomy/policies')['items']}
        self.assertEqual(by_id[policy['id']]['status'], 'tripped')
        self.assertEqual(by_id[p2['id']]['status'], 'active')
        # Switching back to auto allows preserved active policy to match new changes.
        self.settings('auto')
        third = self.candidate(subject='另一规则')
        self.assertEqual(third['auto_approval_state'], 'eligible')

    def dependency(self, *, visibility='project'):
        text = '快递收货地址依赖总部办公地址。'
        sid = self.source(text, visibility=visibility)
        self.drain()
        self.app.state.operating_memory.record_assertions(self.owner, self.project, sid, [{
            'subject': '快递收货地址', 'relation': 'depends_on', 'object': '总部办公地址',
            'value': '随总部办公地址', 'quote': text}])
        return sid

    def test_m1_blast_radius_blocks_full_owner_and_white_list_then_disappears_on_delete(self):
        source = self.dependency()
        self.settings('full_access')
        item = self.candidate(subject='总部办公地址')
        self.assertEqual(item['auto_approval_state'], 'fallback_manual')
        self.assertEqual(len(item['impact_warnings']), 1)
        self.policy(item)
        self.admit(item)
        self.assertFalse(self.gate.execute_auto_approvals_next())
        self.call('DELETE', f'/space/items/{source}', status=204)
        self.assertEqual(self.app.state.reviews.detail(self.owner, item['id'])['impact_warnings'], [])

    def test_private_blast_radius_never_enters_project_partition(self):
        self.dependency(visibility='owners')
        self.settings('full_access')
        item = self.candidate(subject='总部办公地址')
        self.assertEqual(item['impact_warnings'], [])
        self.assertEqual(item['auto_approval_state'], 'eligible')
        self.assertEqual(self.app.state.reviews.detail(self.users[1], item['id'])['impact_warnings'], [])

    def test_dispute_appends_and_reverts_version_without_deleting_any_publication(self):
        self.settings('manual')
        first = self.candidate(amount=500)
        self.vote(first, self.users[1])
        old = self.vote(first, self.users[2])
        self.settings('full_access')
        second = self.candidate(amount=800)
        self.assertTrue(self.gate.execute_auto_approvals_next())
        with self.store.database.connect() as conn:
            rule = conn.execute('SELECT rule_key FROM schedule_reviews WHERE id=?', (second['id'],)).fetchone()[0]
        self.assertNotEqual(self.current(rule)['version_id'], old['version_id'])
        response = self.call('POST', f"/schedule/reviews/{second['id']}/dispute", self.users[1], {'reason': '边界需要复核'})
        self.assertEqual(self.current(rule)['version_id'], old['version_id'])
        rows, _ = self.app.state.qa.retriever.search(self.users[1], [self.project], '采购免审额度', channel='knowledge')
        source_ids = {r['source_id'] for r in rows}
        self.assertIn(old['published_source_id'], source_ids)
        latest = self.app.state.reviews.detail(self.owner, second['id'])
        self.assertNotIn(latest['published_source_id'], source_ids)
        with self.store.database.connect() as conn:
            self.assertFalse(self.app.state.qa.retriever.evidence_visible(conn, self.users[1], [self.project],
                             [{'source_id': latest['published_source_id']}]))
        replacement = response['replacement_review_id']
        revised = self.app.state.reviews.detail(self.users[1], replacement)
        self.assertEqual((revised['status'], revised['my_vote'], revised['net_votes']), ('pending', 'oppose', -1))
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM knowledge_publications').fetchone()[0], 2)
            self.assertEqual(conn.execute('SELECT count(*) FROM schedule_review_disputes').fetchone()[0], 1)
            self.assertEqual(conn.execute('SELECT status FROM schedule_reviews WHERE id=?', (second['id'],)).fetchone()[0], 'approved')
            self.assertEqual(conn.execute('SELECT status,trip_reason FROM project_policies').fetchone()[:], ('tripped', 'member_disputed'))
            self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])
        self.call('POST', f"/schedule/reviews/{second['id']}/dispute", self.users[2], {'reason': '再次异议'}, status=409)
        self.assertEqual(self.call('POST', f'/projects/{self.project}/autonomy/replay', body={})['items'], [])
        self.drain()
        self.vote(revised, self.users[1])
        approved = self.vote(revised, self.users[2])
        self.assertEqual(approved['status'], 'approved')
        self.assertEqual(self.current(rule)['version_id'], approved['version_id'])

    def test_dispute_without_previous_version_disables_rule_and_checks_acl(self):
        self.settings('full_access')
        item = self.candidate()
        self.assertTrue(self.gate.execute_auto_approvals_next())
        with self.store.database.connect() as conn:
            rule = conn.execute('SELECT rule_key FROM schedule_reviews WHERE id=?', (item['id'],)).fetchone()[0]
        stranger = self.store.create_user('stranger@auto.test', 'fixture-password')
        self.tokens[stranger['id']] = self.store.login(stranger['email'], 'fixture-password')
        self.call('POST', f"/schedule/reviews/{item['id']}/dispute", stranger, {'reason': '无权限'}, status=404)
        self.call('POST', f"/schedule/reviews/{item['id']}/dispute", self.users[1], {'reason': '重新核对'})
        self.assertIsNone(self.current(rule))
        with self.store.database.connect() as conn:
            predicate, args = version_filter((self.store.database.revision(conn), self.gate.clock()+1))
            candidate = conn.execute('SELECT source_id FROM schedule_review_publications WHERE review_id=?', (item['id'],)).fetchone()[0]
            self.assertIsNone(conn.execute(f'SELECT s.id FROM sources s WHERE s.id=? AND {predicate}', (candidate, *args)).fetchone())

    def test_writing_service_calls_admission_and_worker_runs_second_stage(self):
        from harness.backend.__main__ import BackgroundWorker
        self.settings('full_access')
        item = self.review(text='提议将预算执行率考核权重改为20%。')
        self.assertEqual(item['auto_approval_state'], 'eligible')
        worker = BackgroundWorker(self.store, self.app.state.qa)
        self.assertTrue(worker.process_next())
        self.assertEqual(self.app.state.reviews.detail(self.owner, item['id'])['approval_mode'], 'auto_policy')

    def test_private_policy_and_cross_project_policy_cannot_authorize_public_change(self):
        item = self.candidate()
        policy = self.policy(item, visibility='owners')
        self.assertIsNone(self.admit(item)['auto_approval_state'])
        with self.store.database.connect(write=True) as conn:
            other = uuid4().hex
            conn.execute('INSERT INTO projects VALUES (?,?)', (other, '另一项目'))
            conn.execute('UPDATE project_policies SET visibility=\'project\',project_id=? WHERE id=?', (other, policy['id']))
        self.assertIsNone(self.admit(item)['auto_approval_state'])
        self.assertFalse(self.gate.execute_auto_approvals_next())

    def test_index_wait_new_dependency_and_stale_base_fall_back_without_publishing(self):
        self.settings('full_access')
        first = self.candidate(subject='总部办公地址', ready=False)
        self.dependency()
        self.drain()
        self.gate.execute_auto_approvals_next()
        self.assertEqual(self.app.state.reviews.detail(self.owner, first['id'])['auto_approval_state'], 'fallback_manual')
        a = self.candidate(subject='采购权限', amount=600)
        b = self.candidate(subject='采购权限', amount=900)
        self.assertTrue(self.gate.execute_auto_approvals_next())
        self.gate.execute_auto_approvals_next()
        with self.store.database.connect() as conn:
            states = [tuple(r) for r in conn.execute('SELECT status,auto_approval_state FROM schedule_reviews WHERE id IN (?,?)', (a['id'], b['id']))]
        self.assertCountEqual(states, [('approved', 'approved'), ('pending', 'fallback_manual')])

    def test_publish_savepoint_rolls_back_partial_writes_and_never_loses_review(self):
        self.settings('full_access')
        item = self.candidate()
        original = self.gate.reviews._publish
        def fail_after_publication(*args):
            original(*args)
            raise RuntimeError('fixture publication interruption')
        with patch.object(self.gate.reviews, '_publish', side_effect=fail_after_publication):
            self.assertTrue(self.gate.execute_auto_approvals_next())
        result = self.app.state.reviews.detail(self.owner, item['id'])
        self.assertEqual((result['status'], result['auto_approval_state']), ('pending', 'fallback_manual'))
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM knowledge_publications').fetchone()[0], 0)

    def test_concurrent_workers_and_disputes_commit_once(self):
        self.settings('full_access')
        item = self.candidate()
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(lambda _: self.gate.execute_auto_approvals_next(), range(2))), 1)
        def dispute(user):
            response = self.client.post('/api/v1/schedule/reviews/'+item['id']+'/dispute',
                headers={'Authorization': 'Bearer '+self.tokens[user['id']]}, json={'reason': '成员复核'})
            return response.status_code
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(list(pool.map(dispute, self.users[1:3])), [200, 409])
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM schedule_review_disputes').fetchone()[0], 1)
            self.assertEqual(conn.execute('SELECT count(*) FROM schedule_reviews').fetchone()[0], 2)

    def test_reconsideration_trips_active_policy_even_if_no_review_is_eligible(self):
        item = self.candidate()
        self.policy(item)
        self.admit(item)
        self.gate.execute_auto_approvals_next()
        sid = self.source('对采购范围重新核对。')
        self.drain()
        result = self.call('POST', f"/schedule/reviews/{item['id']}/reconsiderations", self.users[1], {
            'source_id': sid, 'statement': '采购范围需要重新核对。', 'quote': '对采购范围重新核对。', 'subject': '采购免审额度'}, status=201)
        self.assertEqual(result['status'], 'pending')
        policies = self.call('GET', f'/projects/{self.project}/autonomy/policies')['items']
        self.assertEqual((policies[0]['status'], policies[0]['trip_reason']), ('tripped', 'review_reconsidered'))

    def test_project_owner_downgrade_before_index_blocks_owner_shortcut(self):
        self.settings('full_access')
        item = self.candidate(ready=False)
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE memberships SET role='member' WHERE project_id=? AND user_id=?", (self.project, self.owner['id']))
        self.drain()
        self.gate.execute_auto_approvals_next()
        self.assertEqual(self.app.state.reviews.detail(self.owner, item['id'])['status'], 'pending')

    def test_memory_total_control_and_post_approval_conflicts_are_live_and_partitioned(self):
        self.settings('full_access', memory=True)
        old = self.source('现行采购免审额度500元。')
        self.drain()
        self.app.state.operating_memory.record_assertions(self.owner, self.project, old, [{
            'subject': '采购免审额度', 'relation': 'threshold', 'value': '500元', 'quote': '现行采购免审额度500元。'}])
        item = self.candidate()
        self.gate.execute_auto_approvals_next()
        model = self.app.state.operating_memory_extractor.model
        def extract(task, prompt, payload, **kwargs):
            if task == 'extract_operating_memory':
                return {'assertions': [{'subject': '采购免审额度', 'relation': 'threshold', 'value': '800元',
                    'quote': '采购免审额度调整为800元，外包采购不适用。'}], 'role_memories': []}, {'total_tokens': 12}
            raise AssertionError('unexpected test task')
        with patch.object(model, 'complete_json', side_effect=extract):
            self.assertTrue(self.app.state.operating_memory_extractor.process_next())
        result = self.app.state.reviews.detail(self.users[1], item['id'])
        self.assertTrue(result['post_approval_conflicts'])
        self.assertEqual(result['post_approval_conflicts'][0]['conflict_kind'], 'direct_override')
        self.call('DELETE', '/space/items/'+old, status=204)
        self.assertEqual(self.app.state.reviews.detail(self.users[1], item['id'])['post_approval_conflicts'], [])

    def test_live_learned_policy_supporting_source_edit_trips_without_worker(self):
        self.settings('manual')
        history = []
        for _ in range(2):
            item = self.candidate()
            self.vote(item, self.users[1])
            history.append(self.vote(item, self.users[2]))
        policy = self.call('POST', f'/projects/{self.project}/autonomy/replay', body={})['items'][0]
        self.call('POST', f"/projects/{self.project}/autonomy/policies/{policy['id']}/decision", body={'action': 'approve'})
        self.settings('auto')
        candidate = self.candidate(ready=False)
        self.assertEqual(candidate['auto_approval_state'], 'eligible')
        self.call('PUT', f"/space/items/{history[0]['source_id']}", body={'title': '采购修订', 'content': '原证据已改版。'})
        self.drain()
        policies = self.call('GET', f'/projects/{self.project}/autonomy/policies')['items']
        self.assertTrue(all(p['status'] == 'tripped' for p in policies))
        self.assertEqual(self.app.state.reviews.detail(self.owner, candidate['id'])['auto_approval_state'], 'fallback_manual')

    def test_dream_auto_promotes_four_human_sources_and_actual_member_can_use_it(self):
        self.settings('manual')
        member = self.users[1]
        for _ in range(4):
            item = self.candidate(author=member)
            self.vote(item, self.users[1])
            self.vote(item, self.users[2])
            with self.store.database.connect(write=True) as conn:
                conn.execute("UPDATE schedule_reviews SET domain_key='procurement' WHERE id=?", (item['id'],))
        sid = self.source('该成员负责采购管理。')
        self.drain()
        self.app.state.operating_memory.record_role_memories(self.owner, self.project, sid, [{
            'user_id': member['id'], 'facet': 'role', 'domain': 'procurement', 'summary': '负责采购管理',
            'quote': '该成员负责采购管理。'}])
        self.settings('full_access', memory=True)
        policies = self.call('POST', f'/projects/{self.project}/autonomy/replay', body={})['items']
        self.assertTrue(policies)
        self.assertTrue(all(p['status'] == 'active' and p['origin'] == 'dream_rsi_auto' for p in policies))
        item = self.candidate(author=member)
        self.assertEqual(item['auto_approval_state'], 'eligible')
        self.assertTrue(self.gate.execute_auto_approvals_next())
        self.assertEqual(self.app.state.reviews.detail(member, item['id'])['approval_mode'], 'auto_policy')

    def test_real_meeting_and_misattributed_primary_chat_author_cannot_auto_approve(self):
        import test_autonomy_m2a as m2a
        self.settings('full_access')
        source = m2a.ReviewInitiatorTests.native_chat(self)
        with self.store.database.connect(write=True) as conn:
            rid = self.app.state.reviews.create_in_transaction(conn, self.owner, self.team, source['id'], {
                'statement': '预算执行率考核权重调整为20%。', 'subject': '预算权重', 'quote': '预算执行率考核权重调整为20%。'})
            # Deterministic provenance must beat even a corrupted/adversarial initiator attribution.
            conn.execute('UPDATE schedule_reviews SET initiator_user_id=? WHERE id=?', (self.owner['id'], rid))
            self.gate.evaluate_review_admission_in_transaction(conn, rid, evidence_source_ids=[source['id']])
            self.assertNotEqual(conn.execute('SELECT auto_approval_state FROM schedule_reviews WHERE id=?', (rid,)).fetchone()[0], 'eligible')
        meeting = self.app.state.mixed.submit(self.owner, filename_value='会议纪要.txt', kind='meeting',
            content='预算执行率考核权重调整为20%。', project_ids=[self.project], reader_ids=[u['id'] for u in self.users],
            aliases={}, request_id=uuid4().hex)
        while self.app.state.mixed.process_next():
            pass
        self.drain()
        with self.store.database.connect(write=True) as conn:
            sid = conn.execute('SELECT p.source_id FROM segments g JOIN source_projections p ON p.segment_id=g.id WHERE g.container_id=?', (meeting['id'],)).fetchone()[0]
            rid = self.app.state.reviews.create_in_transaction(conn, self.owner, self.team, sid, {
                'statement': '预算执行率考核权重调整为20%。', 'subject': '会议预算', 'quote': '预算执行率考核权重调整为20%。'})
            self.gate.evaluate_review_admission_in_transaction(conn, rid)
            row = conn.execute('SELECT initiator_user_id,auto_approval_state FROM schedule_reviews WHERE id=?', (rid,)).fetchone()
            self.assertEqual(tuple(row), (None, None))

    def test_live_policy_support_recall_trips_in_same_tombstone_transaction(self):
        from harness.channels.base import digest
        self.settings('manual')
        history = []
        for _ in range(2):
            item = self.candidate()
            self.vote(item, self.users[1])
            history.append(self.vote(item, self.users[2]))
        self.settings('auto')
        policy = self.call('POST', f'/projects/{self.project}/autonomy/replay', body={})['items'][0]
        self.call('POST', f"/projects/{self.project}/autonomy/policies/{policy['id']}/decision", body={'action': 'approve'})
        candidate = self.candidate(ready=False)
        key = digest(['app', 'tenant', 'chat', 'message'])
        with self.store.database.connect(write=True) as conn:
            container, segment = uuid4().hex, uuid4().hex
            source = conn.execute('SELECT * FROM sources WHERE id=?', (history[0]['source_id'],)).fetchone()
            conn.execute('''INSERT INTO containers(id,name,kind,digest,fingerprint,actor_id,request_id,created_at,status)
                VALUES (?,?,'document',?,?,?,?,?,'classified')''',
                (container, '飞书文件', source['digest'], uuid4().hex, self.owner['id'], key, self.gate.clock()))
            conn.execute('INSERT INTO container_readers VALUES (?,?)', (container, self.owner['id']))
            conn.execute('INSERT INTO container_projects VALUES (?,?,?)', (container, self.project, '{}'))
            conn.execute('INSERT INTO segments VALUES (?,?,?,?,?,?,?,?)',
                (segment, container, 0, 'fact', 'fixture', json.dumps([self.project]), '{}', '[]'))
            conn.execute('INSERT INTO source_projections VALUES (?,?,0)', (source['id'], segment))
            conn.execute('INSERT INTO feishu_message_recalls VALUES (?,?,?,?,?,?,?,?)',
                (key, 'app', 'tenant', 'chat', 'message', 'event', self.gate.clock(), self.gate.clock()))
            self.assertFalse(self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, policy)[0])
        current = self.call('GET', f'/projects/{self.project}/autonomy/policies')['items'][0]
        self.assertEqual(current['status'], 'tripped')
        self.assertEqual(self.app.state.reviews.detail(self.owner, candidate['id'])['auto_approval_state'], 'fallback_manual')

    def test_blast_radius_two_hops_handles_alias_and_cycle_without_cross_partition(self):
        self.dependency()
        sid = self.source('供应商发货模板引用快递收货地址。总部办公地址也引用快递收货地址。')
        self.drain()
        self.app.state.operating_memory.record_assertions(self.owner, self.project, sid, [
            {'subject': '供应商发货模板', 'relation': 'depends_on', 'object': '快递收货地址',
             'value': '引用快递收货地址', 'quote': '供应商发货模板引用快递收货地址。'},
            {'subject': '总部办公地址', 'subject_aliases': ['总部地点'], 'relation': 'depends_on',
             'object': '快递收货地址', 'value': '引用快递收货地址', 'quote': '总部办公地址也引用快递收货地址。'},
        ])
        with self.store.database.connect() as conn:
            impacts = self.gate.find_blast_radius_in_transaction(conn, self.owner, self.project, 'project', '总部地点', '总部地点即将变更。')
        self.assertEqual({i['hop_distance'] for i in impacts}, {1, 2})
        self.assertEqual(len(impacts), 2)

    def test_owners_auto_publication_notices_and_dispute_do_not_leak_to_members(self):
        self.settings('full_access')
        item = self.candidate(visibility='owners')
        self.assertTrue(self.gate.execute_auto_approvals_next())
        self.call('GET', f"/schedule/reviews/{item['id']}", self.users[1], status=404)
        self.call('POST', f"/schedule/reviews/{item['id']}/dispute", self.users[1], {'reason': '不能越权'}, status=404)
        with self.store.database.connect() as conn:
            recipients = [r[0] for r in conn.execute('SELECT user_id FROM schedule_notices WHERE review_id=?', (item['id'],))]
        self.assertEqual(recipients, [self.owner['id']])

    def test_dispute_columns_migrate_and_manual_approval_is_not_disputable(self):
        import sqlite3
        from harness.backend.storage import Database
        self.settings('manual')
        item = self.candidate()
        self.vote(item, self.users[1])
        self.vote(item, self.users[2])
        self.call('POST', f"/schedule/reviews/{item['id']}/dispute", self.users[1], {'reason': '走人工复议'}, status=409)
        with sqlite3.connect(self.root/'harness.sqlite3') as conn:
            conn.execute('DROP TABLE schedule_review_disputes')
            for field in ('disputed_at', 'disputed_by', 'dispute_reason'):
                conn.execute('ALTER TABLE schedule_reviews DROP COLUMN '+field)
        Database(self.root)
        Database(self.root)
        with self.store.database.connect() as conn:
            row = conn.execute('SELECT status,disputed_at,disputed_by,dispute_reason FROM schedule_reviews WHERE id=?', (item['id'],)).fetchone()
            self.assertEqual(tuple(row), ('approved', None, None, None))
            self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])

    def test_dispute_reuses_pending_clone_rebases_it_and_survives_global_disable(self):
        self.settings('full_access')
        item = self.candidate()
        self.gate.execute_auto_approvals_next()
        with self.store.database.connect(write=True) as conn:
            row, _ = self.app.state.reviews._read(conn, self.owner, item['id'])
            new = self.app.state.reviews.create_in_transaction(conn, self.owner, self.team, row['source_id'],
                {k: row[k] for k in ('statement', 'quote', 'subject', 'rule_key')}, reconsideration_of=row['id'])
        result = self.call('POST', f"/schedule/reviews/{item['id']}/dispute", self.users[1], {'reason': '重新确认'})
        self.assertEqual(result['replacement_review_id'], new)
        self.drain()
        with patch.dict(os.environ, {'HARNESS_BOT_AUTOMATION_ENABLED': '0'}):
            candidate = self.app.state.reviews.detail(self.users[1], new)
            self.vote(candidate, self.users[1])
            approved = self.vote(candidate, self.users[2])
            self.assertEqual(approved['status'], 'approved')
            with self.store.database.connect() as conn:
                rule = conn.execute('SELECT rule_key FROM schedule_reviews WHERE id=?', (new,)).fetchone()[0]
            self.assertEqual(self.current(rule)['version_id'], approved['version_id'])

    def test_background_worker_runs_idle_dream_rsi_once_per_watermark(self):
        from harness.backend.__main__ import BackgroundWorker
        self.settings('auto')
        for amount in (600, 700):
            item = self.candidate(author=self.users[1], amount=amount)
            self.vote(item, self.users[1])
            self.vote(item, self.users[2])
        worker = BackgroundWorker(self.store, self.app.state.qa)
        ticks = 0
        while worker.process_next():
            ticks += 1
            self.assertLess(ticks, 20)
        self.assertGreaterEqual(ticks, 1)
        policies = self.call('GET', f'/projects/{self.project}/autonomy/policies')['items']
        self.assertEqual(len(policies), 1)
        self.assertEqual((policies[0]['status'], policies[0]['scope_kind']), ('proposed', 'rule_key'))
        # Subsequent idle tick with no new reviews must do zero redundant replay work.
        self.assertFalse(worker.process_next())

    def test_global_off_preserves_original_explicit_memory_extraction_switch(self):
        self.settings('manual')
        with patch.dict(os.environ, {'HARNESS_BOT_AUTOMATION_ENABLED': '0', 'HARNESS_OPERATING_MEMORY_AUTO_EXTRACT': '1'}):
            item = self.candidate()
            self.vote(item, self.users[1])
            self.vote(item, self.users[2])
            with self.store.database.connect() as conn:
                self.assertEqual(conn.execute("SELECT count(*) FROM memory_extract_jobs WHERE trigger_kind='review_approved' AND review_id=?",
                                              (item['id'],)).fetchone()[0], 1)
                self.assertEqual(conn.execute("SELECT count(*) FROM memory_extract_jobs WHERE trigger_kind='document_ready' AND source_id=?",
                                              (item['source_id'],)).fetchone()[0], 1)

    def test_opposition_during_manual_trips_policy_and_blocks_resume(self):
        self.settings('auto')
        old = self.candidate(amount=800, ready=False)
        policy = self.policy(old)
        self.admit(old)
        self.settings('manual')
        # Normal switch to manual preserves active policy while downgrading eligible review.
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT status FROM project_policies WHERE id=?', (policy['id'],)).fetchone()[0], 'active')
            self.assertEqual(conn.execute('SELECT auto_approval_state FROM schedule_reviews WHERE id=?', (old['id'],)).fetchone()[0], 'fallback_manual')
        # Member opposition during manual MUST trip matching active policy in the same transaction.
        self.vote(old, self.users[1], -1)
        with self.store.database.connect() as conn:
            row = conn.execute('SELECT status,trip_reason FROM project_policies WHERE id=?', (policy['id'],)).fetchone()
            self.assertEqual(tuple(row), ('tripped', 'member_opposed'))
        self.settings('auto')
        fresh = self.candidate(amount=900)
        self.assertIsNone(fresh['auto_approval_state'])
        self.assertFalse(self.gate.execute_auto_approvals_next())
        self.assertEqual(self.app.state.reviews.detail(self.owner, fresh['id'])['status'], 'pending')

    def test_new_memory_dependency_and_group_audience_shrink_downgrade_in_same_transaction(self):
        self.settings('auto')
        # Case A: live M1 depends_on inserted after review became eligible must downgrade immediately without force.
        item = self.candidate(subject='总部办公地址', amount=800, ready=False)
        self.policy(item)
        self.admit(item)
        self.assertEqual(self.app.state.reviews.detail(self.owner, item['id'])['auto_approval_state'], 'eligible')
        dep_text = '快递收货地址依赖总部办公地址。'
        dep_src = self.store.queue_import(self.owner, self.project, uuid4().hex+'.md', dep_text, [], 'project', uuid4().hex)['id']
        self.drain()
        self.app.state.operating_memory.record_assertions(self.owner, self.project, dep_src, [{
            'subject': '快递收货地址', 'relation': 'depends_on', 'object': '总部办公地址',
            'value': '沿用总部办公地址', 'quote': dep_text,
        }])
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT auto_approval_state FROM schedule_reviews WHERE id=?', (item['id'],)).fetchone()[0], 'fallback_manual')

        # Case B: shrinking group_audiences on a room-backed review source must downgrade immediately in same commit.
        import test_autonomy_m2a as m2a
        src = m2a.ReviewInitiatorTests.native_chat(self)
        with self.store.database.connect(write=True) as conn:
            room_id = conn.execute(
                '''SELECT m.room_id FROM source_projections p JOIN segments g ON g.id=p.segment_id
                   JOIN room_messages m ON m.container_id=g.container_id WHERE p.source_id=?''',
                (src['id'],),
            ).fetchone()[0]
            rid = self.app.state.reviews.create_in_transaction(conn, self.owner, self.team, src['id'], {
                'statement': '预算执行率考核权重调整为20%。', 'quote': '预算执行率考核权重调整为20%。', 'subject': '预算执行率考核权重',
            })
        review = self.app.state.reviews.detail(self.owner, rid)
        self.policy(review, user=self.users[1])
        self.admit(review)
        self.assertEqual(self.app.state.reviews.detail(self.owner, rid)['auto_approval_state'], 'eligible')
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE users SET is_admin=1 WHERE id=?', (self.owner['id'],))
        admin = {**self.owner, 'is_admin': True}
        self.app.state.group_answers.set_audience(admin, room_id, [self.owner['id'], self.users[2]['id']], complete=True)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT auto_approval_state FROM schedule_reviews WHERE id=?', (rid,)).fetchone()[0], 'fallback_manual')

    def test_reconsider_after_disputing_first_version_succeeds(self):
        self.settings('full_access')
        item = self.candidate(amount=800)
        self.assertTrue(self.gate.execute_auto_approvals_next())
        self.call('POST', f"/schedule/reviews/{item['id']}/dispute", self.users[1], {'reason': '首版存在争议'})
        with self.store.database.connect() as conn:
            rule = conn.execute('SELECT rule_key FROM schedule_reviews WHERE id=?', (item['id'],)).fetchone()[0]
        self.assertIsNone(self.current(rule))
        new_text = '修订后采购预算改为 750 元。'
        new_src = self.store.queue_import(self.users[1], self.project, uuid4().hex+'.md', new_text, [], 'project', uuid4().hex)['id']
        self.drain()
        reconsidered = self.app.state.reviews.reconsider(self.users[1], item['id'], new_src, {
            'statement': new_text, 'quote': new_text, 'subject': '采购规则',
        })
        self.assertEqual(reconsidered['status'], 'pending')

    def test_idle_replay_watermark_invalidates_when_team_memory_enabled(self):
        from harness.backend.__main__ import BackgroundWorker
        self.settings('manual')
        for amount in (600, 650, 700, 750):
            item = self.candidate(author=self.owner, amount=amount)
            self.vote(item, self.users[1])
            self.vote(item, self.users[2])
        self.settings('full_access', memory=False)
        worker = BackgroundWorker(self.store, self.app.state.qa)
        while worker.process_next():
            pass
        policies = self.call('GET', f'/projects/{self.project}/autonomy/policies')['items']
        self.assertEqual(policies[0]['status'], 'proposed')
        self.assertFalse(worker.process_next())
        # Enabling teamMemory must clear team watermark so idle worker promotes on next idle tick.
        self.settings('full_access', memory=True)
        self.assertTrue(self.gate.policies.replay_idle_next())
        policies = self.call('GET', f'/projects/{self.project}/autonomy/policies')['items']
        self.assertEqual(policies[0]['status'], 'active')
        self.assertFalse(self.gate.policies.replay_idle_next())
