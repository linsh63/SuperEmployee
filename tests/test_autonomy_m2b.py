"""Offline policy replay and governance contracts on real SQLite and HTTP."""

from concurrent.futures import ThreadPoolExecutor
import json
import unittest
from unittest.mock import patch
from uuid import uuid4

import test_schedule_reviews as schedule
from harness.backend.storage import Database
from harness.backend.store import StoreError


class PolicyMatchTests(unittest.TestCase):
    def test_partition_identity_scope_and_fail_closed_constraints(self):
        from harness.autonomy.replay import evaluate_policy_match
        policy = dict(team_id='t', project_id='p', visibility='project', authorized_user_id='u',
                      scope_kind='rule_key', scope_key='  Rule A ', constraints_json='{}')
        event = dict(team_id='t', project_id='p', visibility='project', initiator_user_id='u', rule_key='rule a')
        self.assertTrue(evaluate_policy_match(policy, event)[0])
        for field in ('team_id', 'project_id', 'visibility', 'initiator_user_id', 'rule_key'):
            with self.subTest(field=field):
                self.assertFalse(evaluate_policy_match(policy, {**event, field: 'other'})[0])
                self.assertFalse(evaluate_policy_match(policy, {k: v for k, v in event.items() if k != field})[0])
        for constraints in ('bad-json', '[]', '{"unknown":true}', '{"positive":[]}'):
            self.assertFalse(evaluate_policy_match({**policy, 'constraints_json': constraints}, event)[0])
        self.assertFalse(evaluate_policy_match({**policy, 'scope_kind': []}, event)[0])
        self.assertFalse(evaluate_policy_match(policy, None)[0])

    def test_generic_positive_negative_and_numeric_boundaries(self):
        from harness.autonomy.replay import evaluate_policy_match
        policy = dict(team_id='t', project_id='p', visibility='project', authorized_user_id='u',
                      scope_kind='domain', scope_key='finance', constraints_json=json.dumps({
                          'positive': {'currency': ['CNY']}, 'negative': {'outsourced': [True]},
                          'thresholds': {'amount': {'min': 0, 'max': 800}}, 'min_approvals': 2}))
        event = dict(team_id='t', project_id='p', visibility='project', initiator_user_id='u',
                     domain_key='finance', currency='CNY', outsourced=False, amount=800)
        self.assertTrue(evaluate_policy_match(policy, event)[0])
        for update in ({'outsourced': True}, {'amount': 801}, {'amount': True}, {'amount': float('nan')},
                       {'amount': 10 ** 1000},
                       {'currency': 'USD'}, {'amount': None}):
            self.assertFalse(evaluate_policy_match(policy, {**event, **update})[0])
        self.assertFalse(evaluate_policy_match(policy, {k: v for k, v in event.items() if k != 'outsourced'})[0])


class AutonomyPolicyTests(schedule.ScheduleFixture):
    def setUp(self):
        super().setUp()
        self.stamp = 1000.
        self.app.state.reviews.clock = lambda: self.stamp
        self.base = f'/projects/{self.project}/autonomy'

    def drain(self):
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

    def history(self, *, author=None, visibility='project', outcome='approved', opposed=False,
                domain='finance', subject=None, text=None):
        self.stamp += 10
        author = author or self.owner
        text = text or f'第{self.stamp}批：采购免审额度调整为800元，外包采购不适用。'
        source = self.store.queue_import(author, self.project, uuid4().hex+'.md', text, [], visibility, uuid4().hex)['id']
        self.drain()
        item = self.app.state.reviews.create(author, self.team, source, {
            'statement': '采购免审额度调整为800元，外包采购不适用。', 'quote': text,
            'subject': subject or '采购免审额度-'+visibility})
        self.drain()
        if opposed:
            self.vote(item, self.users[3], -1)
        voters = self.users[:3] if opposed else self.users[:2]
        result = item
        for voter in voters:
            result = self.vote(item, voter, -1 if outcome == 'rejected' else 1)
        self.assertEqual(result['status'], outcome)
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE schedule_reviews SET domain_key=? WHERE id=?', (domain, item['id']))
        return result

    def replay(self, **kwargs):
        return self.call('POST', self.base+'/replay', body=kwargs)

    def policies(self, user=None):
        return self.call('GET', self.base+'/policies', user)['items']

    def decision(self, policy, action, status=200):
        return self.call('POST', self.base+f"/policies/{policy['id']}/decision", body={'action': action}, status=status)

    def manual(self, **kwargs):
        return self.call('POST', self.base+'/policies', body={
            'authorized_user_id': self.users[1]['id'], 'visibility': 'project', 'scope_kind': 'rule_key',
            'scope_key': 'Purchase Rule', 'scope_label': '采购额度', 'summary': '显式授权采购规则', **kwargs}, status=201)

    def test_two_independent_approvals_propose_rule_and_replay_is_idempotent(self):
        for _ in range(2):
            self.history()
        result = self.replay()
        self.assertEqual(len(result['items']), 1)
        policy = result['items'][0]
        self.assertEqual((policy['status'], policy['origin'], policy['scope_kind']), ('proposed', 'dream_rsi', 'rule_key'))
        self.assertTrue(policy['live'])
        self.assertEqual(policy['replay_metrics']['replay_true_positive'], 2)
        self.assertEqual(policy['replay_metrics']['replay_false_allow'], 0)
        self.assertEqual(policy['replay_metrics']['walk_forward_false_allow'], 0)
        self.assertEqual(len(self.replay()['items']), 1)
        self.assertEqual(len(self.policies()), 1)
        self.decision(policy, 'approve')
        self.assertEqual(self.policies()[0]['status'], 'active')

    def test_domain_uses_persisted_domain_only_and_three_distinct_rules(self):
        for n in range(3):
            self.history(subject=f'规则{n}')
        # Default replay is rule_key-only; domain generalization is opt-in.
        self.assertEqual(self.replay()['items'], [])
        items = self.replay(include_domains=True)['items']
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['scope_kind'], 'domain')
        self.assertEqual(items[0]['scope_key'], 'finance')

    def test_opposition_rejection_and_reconsideration_veto_all_replay(self):
        for kind in ('oppose', 'rejected', 'reconsider'):
            with self.subTest(kind=kind):
                subject = 'veto-'+kind
                for _ in range(2):
                    self.history(subject=subject, domain=kind)
                bad = self.history(subject=subject, domain=kind,
                                   outcome='rejected' if kind == 'rejected' else 'approved', opposed=kind == 'oppose')
                if kind == 'reconsider':
                    source = self.source('仍需重新确认范围。')
                    self.drain()
                    self.app.state.reviews.reconsider(self.owner, bad['id'], source, {
                        'statement': '重新确认适用范围。', 'quote': '仍需重新确认范围。', 'subject': subject})
        result = self.replay()
        self.assertEqual(result['items'], [])
        self.assertTrue(all(x['replay_metrics']['replay_false_allow'] >= 1 for x in result['evaluations']))
        self.assertTrue(any(x['replay_metrics']['walk_forward_false_allow'] >= 1 for x in result['evaluations']))

    def test_owner_partition_never_leaks_to_members(self):
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE memberships SET role='owner' WHERE project_id=? AND user_id=?", (self.project, self.users[1]['id']))
        for _ in range(2):
            self.history(visibility='owners')
        items = self.replay()['items']
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['visibility'], 'owners')
        self.assertEqual(self.policies(self.users[2]), [])
        self.call('GET', self.base+'/policies?status=active', self.users[2])
        self.assertEqual(self.replay(visibility='project')['items'], [])
        self.call('POST', self.base+'/policies', body={
            'authorized_user_id': self.users[2]['id'], 'visibility': 'owners', 'scope_kind': 'rule_key',
            'scope_key': 'private', 'scope_label': '机密', 'summary': '机密授权'}, status=422)

    def test_source_edit_or_withdrawal_immediately_invalidates_evidence(self):
        a, _ = self.history(), self.history()
        policy = self.replay()['items'][0]
        self.decision(policy, 'approve')
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE sources SET digest=? WHERE id=?', (self.store.blobs.put(b'new version'), a['source_id']))
            self.assertFalse(self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, policy)[0])
        self.assertFalse(self.policies()[0]['live'])
        self.assertEqual(self.replay()['items'], [])

    def test_cooldown_blocks_recreation_until_explicit_clear(self):
        for _ in range(2):
            self.history()
        policy = self.replay()['items'][0]
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE project_policies SET status='tripped',trip_reason='test',tripped_at=1 WHERE id=?", (policy['id'],))
        self.assertEqual(self.replay()['items'], [])
        self.decision(policy, 'resume', 409)
        self.decision(policy, 'revoke', 409)
        self.call('POST', self.base+'/policies', body={
            'authorized_user_id': policy['authorized_user_id'], 'visibility': policy['visibility'],
            'scope_kind': policy['scope_kind'], 'scope_key': policy['scope_key'],
            'scope_label': '同键人工授权', 'summary': '不可绕过冷却'}, status=409)
        self.decision(policy, 'clear_cooldown')
        self.assertIsNotNone(self.policies()[0]['cooldown_cleared_at'])
        self.assertTrue(self.replay()['items'])

    def test_duplicate_source_digests_do_not_satisfy_two_approvals(self):
        for _ in range(2):
            self.history(text='同一份采购方案：额度800元。')
        result = self.replay()
        self.assertEqual(result['items'], [])
        self.assertTrue(all(e['replay_metrics']['replay_true_positive'] == 1 for e in result['evaluations']))

    def test_manual_and_auto_without_team_memory_never_auto_promote(self):
        for _ in range(4):
            self.history()
        for level, memory in (('manual', True), ('auto', True), ('full_access', False)):
            with self.subTest(level=level, memory=memory):
                self.call('PUT', f'/teams/{self.team}/bot-settings', body={
                    'autonomy_level': level, 'capabilities': {'teamMemory': memory}})
                self.assertTrue(all(p['status'] == 'proposed' for p in self.replay()['items']))

    def test_space_deletion_of_appended_evidence_immediately_invalidates_policy(self):
        first = self.history()
        self.history()
        policy = self.replay()['items'][0]
        extra = self.source('补充边界说明。')
        self.drain()
        with self.store.database.connect(write=True) as conn:
            digest = conn.execute('SELECT digest FROM sources WHERE id=?', (extra,)).fetchone()[0]
            conn.execute('INSERT INTO schedule_review_evidence VALUES (?,?,?,?,?)',
                         (first['id'], extra, digest, '补充边界说明。', self.stamp))
            self.assertTrue(self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, policy)[0])
        self.call('DELETE', f'/space/items/{extra}', status=204)
        with self.store.database.connect() as conn:
            self.assertFalse(self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, policy)[0])
        self.decision(policy, 'approve', 409)
        self.assertEqual(self.replay()['items'], [])

    def test_later_negative_history_invalidates_existing_policy_without_writing(self):
        self.history()
        self.history()
        policy = self.replay()['items'][0]
        self.decision(policy, 'approve')
        self.history(outcome='rejected')
        with self.store.database.connect() as conn:
            changes = conn.total_changes
            self.assertEqual(self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, policy),
                             (False, 'history_veto'))
            self.assertEqual(conn.total_changes, changes)

    def test_internal_partition_replay_is_scoped_and_has_no_actor_requirement(self):
        self.history()
        self.history()
        service = self.app.state.autonomy_policies
        with self.store.database.connect(write=True) as conn:
            result = service.replay_partition_in_transaction(conn, self.team, self.project, 'project')
            self.assertEqual(len(result['items']), 1)
            self.assertIsNone(conn.execute('SELECT actor_id FROM policy_audit').fetchone()[0])
            with self.assertRaises(StoreError):
                service.replay_partition_in_transaction(conn, 'another-team', self.project, 'project')

    def test_decision_and_list_cannot_cross_project_or_team_boundary(self):
        policy = self.manual()
        other = self.store.create_user('outsider@policy.test', 'fixture-password')
        self.tokens[other['id']] = self.store.login(other['email'], 'fixture-password')
        self.call('GET', self.base+'/policies', other, status=404)
        self.call('GET', self.base+'/policies?status=unknown', other, status=404)
        self.call('POST', self.base+'/replay', other, {}, 404)
        self.call('POST', self.base+f"/policies/{policy['id']}/decision", other, {'action': 'revoke'}, 404)
        self.call('GET', '/projects/unknown/autonomy/policies', status=404)
        self.call('POST', '/projects/unknown/autonomy/policies/'+policy['id']+'/decision',
                  body={'action': 'pause'}, status=404)

    def test_schema_bootstrap_is_additive_idempotent_and_preserves_settings_and_reviews(self):
        item = self.history()
        self.call('PUT', f'/teams/{self.team}/bot-settings', body={'autonomy_level': 'auto'})
        with self.store.database.connect(write=True) as conn:
            conn.execute('DROP TABLE policy_audit')
            conn.execute('DROP TABLE project_policy_evidence')
            conn.execute('DROP TABLE project_policies')
        Database(self.root)
        Database(self.root)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])
            self.assertEqual(conn.execute('SELECT count(*) FROM project_policies').fetchone()[0], 0)
            self.assertEqual(conn.execute('SELECT autonomy_level FROM team_bot_settings').fetchone()[0], 'auto')
            self.assertEqual(conn.execute('SELECT status FROM schedule_reviews WHERE id=?', (item['id'],)).fetchone()[0], 'approved')

    def test_reject_locks_candidate_and_pause_is_not_undone_by_replay(self):
        for _ in range(2):
            self.history()
        policy = self.replay()['items'][0]
        self.decision(policy, 'approve')
        self.decision(policy, 'pause')
        self.assertEqual(self.replay()['items'][0]['status'], 'paused')
        self.decision(policy, 'resume')
        self.decision(policy, 'reject', 409)
        self.decision(policy, 'revoke')
        self.assertEqual(self.replay()['items'], [])
        self.history()
        self.history()
        candidate = self.replay()['items'][0]
        self.decision(candidate, 'reject')
        self.decision(candidate, 'approve', 409)
        self.decision(candidate, 'resume', 409)

    def test_full_access_requires_memory_four_approvals_and_owner_or_live_role(self):
        self.call('PUT', f'/teams/{self.team}/bot-settings', body={
            'autonomy_level': 'full_access', 'capabilities': {'teamMemory': True}})
        for _ in range(3):
            self.history()
        self.assertTrue(all(p['status'] == 'proposed' for p in self.replay()['items']))
        self.history()
        auto = self.replay()['items']
        self.assertTrue(all(p['status'] == 'active' and p['origin'] == 'dream_rsi_auto' for p in auto))
        for _ in range(4):
            self.history(author=self.users[1], subject='成员采购', domain='member-finance')
        member = [p for p in self.replay()['items'] if p['authorized_user_id'] == self.users[1]['id']]
        self.assertTrue(member)
        self.assertTrue(all(p['status'] == 'proposed' for p in member))
        source = self.source('成员负责采购领域。')
        self.drain()
        self.app.state.operating_memory.record_role_memories(self.owner, self.project, source, [{
            'user_id': self.users[1]['id'], 'facet': 'role', 'domain': 'member-finance',
            'summary': '负责采购领域', 'quote': '成员负责采购领域。'}])
        member = [p for p in self.replay()['items'] if p['authorized_user_id'] == self.users[1]['id']]
        self.assertTrue(all(p['status'] == 'active' and p['origin'] == 'dream_rsi_auto' for p in member))
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE project_role_memories SET status='retracted' WHERE user_id=?", (self.users[1]['id'],))
            self.assertTrue(all(not self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, p)[0] for p in member))

    def test_same_timestamp_cannot_train_walk_forward_and_no_self_training(self):
        from harness.autonomy.replay import PolicyService
        policy = dict(team_id=self.team, project_id=self.project, visibility='project',
            authorized_user_id=self.owner['id'], scope_kind='rule_key', scope_key='rule', constraints_json='{}')
        events = [{**policy, 'initiator_user_id': self.owner['id'], 'rule_key': 'rule',
                   '_good': True, '_bad': False, '_votes': 2, 'source_digest': str(i), 'reviewed_at': 10.}
                  for i in range(3)]
        metrics, _ = PolicyService._measure(policy, events, 2)
        self.assertEqual(metrics['walk_forward_evaluated'], 0)
        events.append({**events[-1], '_good': False, '_bad': True, 'reviewed_at': 11.})
        metrics, _ = PolicyService._measure(policy, events, 2)
        self.assertEqual(metrics['walk_forward_evaluated'], 1)
        self.assertEqual(metrics['walk_forward_false_allow'], 1)
        self.history()
        item = self.history()
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE schedule_reviews SET approval_mode='policy_auto' WHERE id=?", (item['id'],))
        self.assertEqual(self.replay()['items'], [])
        self.history()
        policy = self.replay()['items'][0]
        self.assertEqual(policy['replay_metrics']['replay_true_positive'], 2)
        self.assertTrue(policy['live'])

    def test_source_dependency_update_and_reconsideration_invalidate_live_evidence(self):
        a, b = self.history(), self.history()
        policy = self.replay()['items'][0]
        dependency = self.source('关联采购范围文档。')
        self.drain()
        with self.store.database.connect(write=True) as conn:
            original = conn.execute('SELECT digest FROM sources WHERE id=?', (dependency,)).fetchone()[0]
            conn.execute('INSERT INTO schedule_review_dependencies VALUES (?,?,?)', (a['id'], dependency, original))
            self.assertTrue(self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, policy)[0])
            conn.execute('UPDATE sources SET digest=? WHERE id=?', (self.store.blobs.put(b'changed'), dependency))
            self.assertFalse(self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, policy)[0])
            conn.execute('UPDATE sources SET digest=? WHERE id=?', (original, dependency))
            conn.execute('INSERT INTO schedule_review_relations VALUES (?,?)', (b['id'], a['id']))
            self.assertFalse(self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, policy)[0])

    def test_feishu_recall_gate_invalidates_policy_in_the_tombstone_transaction(self):
        from harness.channels.base import digest
        self.history()
        second = self.history()
        policy = self.replay()['items'][0]
        key = digest(['app', 'tenant', 'chat', 'message'])
        with self.store.database.connect(write=True) as conn:
            # A projected document container exercises the actual PROJECTION_ACCESS tombstone view.
            container, segment = uuid4().hex, uuid4().hex
            source = conn.execute('SELECT * FROM sources WHERE id=?', (second['source_id'],)).fetchone()
            conn.execute('''INSERT INTO containers(id,name,kind,digest,fingerprint,actor_id,request_id,created_at,status)
                VALUES (?,?,'document',?,?,?,?,?,'classified')''',
                (container, '飞书文件', source['digest'], uuid4().hex, self.owner['id'], key, self.stamp))
            conn.execute('INSERT INTO container_readers VALUES (?,?)', (container, self.owner['id']))
            conn.execute('INSERT INTO container_projects VALUES (?,?,?)', (container, self.project, '{}'))
            conn.execute('INSERT INTO segments VALUES (?,?,?,?,?,?,?,?)',
                         (segment, container, 0, 'fact', 'fixture', json.dumps([self.project]), '{}', '[]'))
            conn.execute('INSERT INTO source_projections VALUES (?,?,0)', (source['id'], segment))
            self.assertTrue(self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, policy)[0])
            conn.execute('INSERT INTO feishu_message_recalls VALUES (?,?,?,?,?,?,?,?)',
                         (key, 'app', 'tenant', 'chat', 'message', 'event', self.stamp, self.stamp))
            self.assertFalse(self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, policy)[0])

    def test_manual_policy_state_machine_current_roles_and_audit(self):
        p = self.manual()
        self.assertEqual((p['status'], p['origin'], p['scope_key']), ('active', 'owner_manual', 'purchase rule'))
        self.assertTrue(p['live'])
        self.decision(p, 'approve', 409)
        self.decision(p, 'pause')
        self.decision(p, 'pause', 409)
        self.decision(p, 'resume')
        self.decision(p, 'revoke')
        self.decision(p, 'resume', 409)
        with self.store.database.connect() as conn:
            self.assertEqual([r[0] for r in conn.execute('SELECT operation FROM policy_audit WHERE policy_id=? ORDER BY id', (p['id'],))],
                             ['created', 'pause', 'resume', 'revoke'])
        q = self.manual(scope_key='new')
        with self.store.database.connect(write=True) as conn:
            conn.execute('DELETE FROM memberships WHERE project_id=? AND user_id=?', (self.project, self.users[1]['id']))
            self.assertFalse(self.app.state.autonomy_policies.is_policy_live_in_transaction(conn, q)[0])
        self.call('GET', self.base+'/policies', self.users[1], status=404)

    def test_nonowners_cannot_write_and_invalid_inputs_fail_closed(self):
        p = self.manual()
        for user in self.users[1:]:
            self.call('POST', self.base+'/replay', user, {}, 404)
            self.call('POST', self.base+'/policies', user, {}, 404)
            self.call('POST', self.base+f"/policies/{p['id']}/decision", user, {'action': 'pause'}, 404)
        self.call('POST', self.base+'/replay', body={'min_rule_approvals': 1}, status=422)
        self.call('POST', self.base+'/policies', body={
            'authorized_user_id': self.users[1]['id'], 'scope_kind': 'domain', 'scope_key': 'x',
            'visibility': 'project', 'scope_label': 'x', 'summary': 'x',
            'constraints': {'unknown': True}}, status=422)

    def test_concurrent_manual_creation_has_one_live_policy_and_transaction_rollback(self):
        service = self.app.state.autonomy_policies
        def create(_):
            try:
                return service.create_manual_policy(self.owner, self.project,
                    authorized_user_id=self.users[1]['id'], visibility='project', scope_kind='rule_key',
                    scope_key='same', scope_label='同一规则', summary='显式授权')['status']
            except StoreError as error:
                return error.status
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(create, range(2)))
        self.assertEqual(results.count('active'), 1)
        self.assertEqual(results.count(409), 1)
        with patch.object(Database, 'bump_revision', side_effect=RuntimeError('rollback')):
            with self.assertRaises(RuntimeError):
                service.create_manual_policy(self.owner, self.project, authorized_user_id=self.owner['id'],
                    visibility='project', scope_kind='domain', scope_key='rollback', scope_label='x', summary='x')
        self.assertEqual(len(self.policies()), 1)

    def test_member_voting_approves_rejects_withdraws_and_respects_acl_and_liveness(self):
        for _ in range(2):
            self.history()
        policy = self.replay()['items'][0]
        vote_url = self.base + f"/policies/{policy['id']}/votes"
        # First member agrees -> still proposed (net +1)
        first = self.call('POST', vote_url, self.users[1], {'vote': 'agree', 'request_id': 'pv-1'})
        self.assertEqual((first['status'], first['agree_count'], first['oppose_count'], first['net_votes'], first['my_vote']),
                         ('proposed', 1, 0, 1, 'agree'))
        # Idempotent replay returns same result; conflicting reuse returns 409
        again = self.call('POST', vote_url, self.users[1], {'vote': 'agree', 'request_id': 'pv-1'})
        self.assertEqual(again['net_votes'], 1)
        self.call('POST', vote_url, self.users[1], {'vote': 'oppose', 'request_id': 'pv-1'}, status=409)
        # Withdraw resets count to 0
        withdrawn = self.call('DELETE', vote_url, self.users[1])
        self.assertEqual((withdrawn['agree_count'], withdrawn['my_vote']), (0, None))
        # Two distinct project members agree -> activates policy
        self.call('POST', vote_url, self.users[1], {'vote': 'agree', 'request_id': 'pv-2'})
        activated = self.call('POST', vote_url, self.users[2], {'vote': 'agree', 'request_id': 'pv-3'})
        self.assertEqual((activated['status'], activated['agree_count'], activated['net_votes']), ('active', 2, 2))
        self.assertEqual(len(activated['votes']), 2)
        # Locked after activation
        self.call('POST', vote_url, self.users[3], {'vote': 'oppose', 'request_id': 'pv-4'}, status=409)
        self.call('DELETE', vote_url, self.users[1], status=409)

        # Opposing net -2 rejects and erects replay barrier
        for _ in range(2):
            self.history(subject='另一投票规则')
        second = [p for p in self.replay()['items'] if p['status'] == 'proposed'][0]
        url2 = self.base + f"/policies/{second['id']}/votes"
        self.call('POST', url2, self.users[1], {'vote': 'oppose', 'request_id': 'pv-r1'})
        rejected = self.call('POST', url2, self.users[2], {'vote': 'oppose', 'request_id': 'pv-r2'})
        self.assertEqual((rejected['status'], rejected['oppose_count'], rejected['net_votes']), ('rejected', 2, -2))
        # Replay must not immediately recreate rejected candidate
        self.assertFalse(any(p['scope_key'] == second['scope_key'] and p['status'] == 'proposed' for p in self.replay()['items']))

        # Owners-only proposed policy rejects normal member votes with 404
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE memberships SET role='owner' WHERE project_id=? AND user_id=?", (self.project, self.users[1]['id']))
        for _ in range(2):
            self.history(visibility='owners', subject='机密规则')
        priv = [p for p in self.replay()['items'] if p['visibility'] == 'owners'][0]
        self.call('POST', self.base + f"/policies/{priv['id']}/votes", self.users[2], {'vote': 'agree', 'request_id': 'pv-priv'}, status=404)

        # Stale evidence blocks member vote activation
        a, _ = self.history(subject='失效证据规则'), self.history(subject='失效证据规则')
        stale = [p for p in self.replay()['items'] if p['scope_label'] == '失效证据规则'][0]
        url3 = self.base + f"/policies/{stale['id']}/votes"
        self.call('POST', url3, self.users[1], {'vote': 'agree', 'request_id': 'pv-s1'})
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE sources SET digest=? WHERE id=?', (self.store.blobs.put(b'tampered'), a['source_id']))
        self.call('POST', url3, self.users[2], {'vote': 'agree', 'request_id': 'pv-s2'}, status=409)
