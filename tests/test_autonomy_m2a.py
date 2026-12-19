"""M2-A: real HTTP/SQLite settings and authenticated source-author provenance."""

from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
from unittest.mock import patch
from uuid import uuid4

import test_schedule_reviews as schedule
import test_chat_topic_state_machine as topics
from harness.backend.store import BackendStore, StoreError
from harness.backend.teams import TeamService


DEFAULT_CAPABILITIES = {
    'groupQaZeroLeak': True,
    'silentChangeMonitor': True,
    'autoArchiveMeetings': True,
    'permissionedFileSend': True,
    'teamMemory': False,
    'scheduledDigest': False,
}
AUDIT_COLUMNS = ('initiator_user_id', 'domain_key', 'approval_mode', 'policy_id', 'auto_approval_state')


class BotSettingsTests(schedule.ScheduleFixture):
    @property
    def settings_path(self):
        return f'/teams/{self.team}/bot-settings'

    def test_legacy_default_get_is_read_only_for_every_team_member(self):
        with self.store.database.connect() as conn:
            before = tuple(conn.execute('SELECT * FROM runtime').fetchone())
        for user in (self.owner, self.users[1]):
            value = self.call('GET', self.settings_path, user)
            self.assertEqual(value, {
                'team_id': self.team, 'autonomy_level': 'manual', 'capabilities': DEFAULT_CAPABILITIES,
                'revision': 0, 'updated_by': None, 'updated_at': None,
            })
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM team_bot_settings').fetchone()[0], 0)
            self.assertEqual(tuple(conn.execute('SELECT * FROM runtime').fetchone()), before)

    def test_member_forbidden_and_outsider_hidden_even_with_global_admin(self):
        self.call('PUT', self.settings_path, self.users[1], {'autonomy_level': 'auto'}, 403)
        outsider = self.store.bootstrap_admin('outside@m2a.test', 'fixture-password')
        self.tokens[outsider['id']] = self.store.login(outsider['email'], 'fixture-password')
        for method in ('GET', 'PUT'):
            self.call(method, self.settings_path, outsider,
                      {'autonomy_level': 'auto'} if method == 'PUT' else None, 404)
        self.call('GET', '/teams/does-not-exist/bot-settings', status=404)

    def test_owner_and_admin_patch_revision_and_cache_revision_atomically(self):
        with self.store.database.connect() as conn:
            revision = dict(conn.execute('SELECT * FROM runtime').fetchone())
        value = self.call('PUT', self.settings_path, body={
            'autonomy_level': 'auto', 'capabilities': {'teamMemory': True}, 'expected_revision': 0,
        })
        self.assertEqual(value['revision'], 1)
        self.assertEqual(value['updated_by'], self.owner['id'])
        self.assertEqual(value['capabilities'], {**DEFAULT_CAPABILITIES, 'teamMemory': True})
        self.assertIsInstance(value['updated_at'], (int, float))
        with self.store.database.connect() as conn:
            after = dict(conn.execute('SELECT * FROM runtime').fetchone())
        self.assertEqual(after['team_revision'], revision['team_revision'] + 1)
        self.assertEqual(after['access_revision'], revision['access_revision'])
        TeamService(self.store).change_member(self.owner, self.team, self.users[1]['id'], 'admin')
        updated = self.call('PUT', self.settings_path, self.users[1], {
            'capabilities': {'scheduledDigest': True}, 'expected_revision': 1,
        })
        self.assertEqual(updated['revision'], 2)
        self.assertEqual(updated['autonomy_level'], 'auto')
        self.assertTrue(updated['capabilities']['teamMemory'])
        self.assertTrue(updated['capabilities']['scheduledDigest'])
        self.assertEqual(updated['updated_by'], self.users[1]['id'])
        self.assertEqual(self.call('GET', self.settings_path, self.users[2]), updated)

    def test_conflicting_revision_and_invalid_payload_leave_database_unchanged(self):
        original = self.call('PUT', self.settings_path, body={'autonomy_level': 'manual', 'expected_revision': 0})
        self.call('PUT', self.settings_path, body={'autonomy_level': 'auto', 'expected_revision': 0}, status=409)
        for body in (
            {'autonomy_level': 'administrator'}, {'autonomyLevel': 'auto'}, {'capabilities': {'unknown': True}},
            {'capabilities': {'teamMemory': 'true'}}, {'capabilities': {'teamMemory': 1}},
            {'expected_revision': True}, {'expected_revision': -1}, {'capabilities': []},
        ):
            with self.subTest(body=body):
                self.call('PUT', self.settings_path, body=body, status=422)
        self.assertEqual(self.call('GET', self.settings_path), original)

    def test_concurrent_expected_revision_zero_has_one_winner(self):
        from harness.autonomy.settings import BotSettingsService
        service = BotSettingsService(self.store)
        def update(level):
            try:
                return service.update(self.owner, self.team, autonomy_level=level, expected_revision=0)['revision']
            except StoreError as error:
                return error.code
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(update, ('auto', 'full_access')))
        self.assertEqual(results.count(1), 1)
        self.assertEqual(results.count('bot_settings_conflict'), 1)
        self.assertEqual(self.call('GET', self.settings_path)['revision'], 1)

    def test_failed_team_revision_update_rolls_back_settings(self):
        from harness.autonomy.settings import BotSettingsService
        with self.store.database.connect() as conn:
            before = tuple(conn.execute('SELECT * FROM runtime').fetchone())
        service = BotSettingsService(self.store, clock=lambda: 123.5)
        with patch('harness.autonomy.settings.Database.bump_team_revision', side_effect=RuntimeError('fixture rollback')):
            with self.assertRaises(RuntimeError):
                service.update(self.owner, self.team, capabilities={'teamMemory': True}, expected_revision=0)
        self.assertEqual(service.get(self.owner, self.team)['revision'], 0)
        with self.store.database.connect() as conn:
            self.assertEqual(tuple(conn.execute('SELECT * FROM runtime').fetchone()), before)
        result = service.update(self.owner, self.team, expected_revision=0)
        self.assertEqual(result['updated_at'], 123.5)

    def test_team_partition_helpers_and_settings_do_not_activate_memory(self):
        from harness.autonomy.settings import team_memory_enabled, team_autonomy_level
        other = TeamService(self.store).create(self.owner, '另一团队', '')
        with self.store.database.connect() as conn:
            self.assertFalse(team_memory_enabled(conn, self.team))
            self.assertEqual(team_autonomy_level(conn, self.team), 'manual')
        self.call('PUT', self.settings_path, body={'autonomy_level': 'full_access', 'capabilities': {'teamMemory': True}})
        with self.store.database.connect() as conn:
            self.assertTrue(team_memory_enabled(conn, self.team))
            self.assertEqual(team_autonomy_level(conn, self.team), 'full_access')
            self.assertFalse(team_memory_enabled(conn, other['id']))
        with patch.dict('os.environ', {'HARNESS_OPERATING_MEMORY_AUTO_EXTRACT': '0', 'HARNESS_CHAT_MEMORY_CONTEXT': '0'}):
            self.source('普通文档没有变更。')
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM memory_extract_jobs').fetchone()[0], 0)


class ReviewInitiatorTests(schedule.ScheduleFixture):
    def drain(self):
        while self.app.state.mixed.process_next():
            pass
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

    def review_source(self, source, statement='预算执行率考核权重调整为20%。'):
        return self.app.state.reviews.create(self.owner, self.team, source,
            {'statement': statement, 'quote': statement, 'subject': '预算权重'})

    def native_chat(self, delegated=False):
        mixed = self.app.state.mixed
        with self.store.database.connect(write=True) as conn:
            room = mixed._enqueue(conn, self.owner, '项目群.json', 'chat',
                self.store.blobs.put(b'{"messages":[]}'), uuid4().hex,
                [self.project], [u['id'] for u in self.users], {}, {}, uuid4().hex)
            conn.execute("UPDATE containers SET status='classified' WHERE id=?", (room,))
            self.app.state.group_answers._save_audience(conn, room, [u['id'] for u in self.users], True)
            if delegated:
                conn.execute("UPDATE team_groups SET platform='feishu' WHERE id='finance' AND team_id=?", (self.team,))
                conn.execute('INSERT INTO feishu_rooms VALUES (?,?,?,?,?)', ('app', 'tenant', 'finance', room, self.project))
                conn.execute('UPDATE team_projects SET data_sources=? WHERE project_id=?', (json.dumps([{
                    'id': 'finance-source', 'kind': 'group_chat', 'provider': 'feishu', 'providerLabel': '飞书',
                    'name': '项目群', 'externalRefId': 'finance',
                }]), self.project))
        post = self.app.state.group_answers.post_message(self.users[1], room, uuid4().hex,
            '预算执行率考核权重调整为20%。', uuid4().hex,
            source_operator_id=self.owner['id'] if delegated else None)
        self.drain()
        with self.store.database.connect() as conn:
            row = conn.execute('''SELECT s.id,s.imported_by,m.actor_id FROM room_messages m
                JOIN segments g ON g.container_id=m.container_id JOIN source_projections p ON p.segment_id=g.id
                JOIN sources s ON s.id=p.source_id WHERE m.container_id=?''', (post['id'],)).fetchone()
        self.assertIsNotNone(row)
        return dict(row)

    def test_chat_initiator_is_speaker_not_the_review_creator(self):
        source = self.native_chat()
        item = self.review_source(source['id'])
        self.assertEqual(item['initiator_user_id'], self.users[1]['id'])
        self.assertEqual(item['approval_mode'], 'manual_vote')
        self.assertEqual(item['status'], 'pending')
        extra = self.source('预算执行率考核权重调整为20%。')
        self.drain()
        with self.store.database.connect(write=True) as conn:
            self.app.state.reviews.append_evidence(conn, self.owner, item['id'], extra, '预算执行率考核权重调整为20%。')
        updated = self.app.state.reviews.detail(self.owner, item['id'])
        self.assertEqual(updated['initiator_user_id'], item['initiator_user_id'])

    def test_source_author_metadata_does_not_bypass_source_acl(self):
        source = self.source('预算执行率考核权重调整为20%。', visibility='owners')
        item = self.review_source(source)
        self.assertEqual(item['initiator_user_id'], self.owner['id'])
        self.call('GET', f"/schedule/reviews/{item['id']}", self.users[1], status=404)

    def test_feishu_source_operator_is_not_the_authenticated_speaker(self):
        source = self.native_chat(delegated=True)
        self.assertNotEqual(source['imported_by'], source['actor_id'])
        self.assertEqual(source['imported_by'], self.owner['id'])
        item = self.review_source(source['id'])
        self.assertEqual(item['initiator_user_id'], self.users[1]['id'])
        self.assertNotEqual(item['initiator_user_id'], self.owner['id'])
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT initiator_user_id FROM schedule_reviews WHERE id=?', (item['id'],)).fetchone()[0], self.users[1]['id'])

    def test_meeting_transcript_never_uses_the_importer_as_initiator(self):
        meeting = self.app.state.mixed.submit(self.owner, filename_value='会议纪要.txt', kind='meeting',
            content='预算执行率考核权重调整为20%。', project_ids=[self.project], reader_ids=[u['id'] for u in self.users],
            aliases={}, request_id=uuid4().hex)
        self.drain()
        with self.store.database.connect() as conn:
            source = conn.execute('''SELECT p.source_id FROM segments g JOIN source_projections p ON p.segment_id=g.id
                WHERE g.container_id=?''', (meeting['id'],)).fetchone()[0]
        self.assertIsNone(self.review_source(source)['initiator_user_id'])

    def test_uploaded_and_space_document_use_the_authenticated_importer(self):
        source = self.source('预算执行率考核权重调整为20%。')
        self.assertEqual(self.review_source(source)['initiator_user_id'], self.owner['id'])
        doc = self.call('POST', '/space/documents', self.users[1], {
            'team_id': self.team, 'title': '成员文档', 'content': '另一预算考核权重调整为30%。', 'tags': ['财务项目'],
        }, 201)
        self.drain()
        with self.store.database.connect() as conn:
            sid = conn.execute('SELECT source_id FROM space_sources WHERE item_id=?', (doc['id'],)).fetchone()[0]
        item = self.review_source(sid, '另一预算考核权重调整为30%。')
        self.assertEqual(item['initiator_user_id'], self.users[1]['id'])

    def test_legacy_database_migrates_without_inventing_old_initiators(self):
        item = self.review()
        self.vote(item, self.users[1])
        with sqlite3.connect(self.root / 'harness.sqlite3') as conn:
            before = conn.execute('SELECT id,status,content_digest FROM schedule_reviews ORDER BY id').fetchall()
            votes = conn.execute('SELECT * FROM schedule_votes').fetchall()
            conn.execute('DROP TABLE team_bot_settings')
            for column in AUDIT_COLUMNS:
                conn.execute('ALTER TABLE schedule_reviews DROP COLUMN ' + column)
        reopened = BackendStore(self.root)
        with reopened.database.connect() as conn:
            self.assertEqual([tuple(r) for r in conn.execute('SELECT id,status,content_digest FROM schedule_reviews ORDER BY id')], before)
            self.assertEqual([tuple(r) for r in conn.execute('SELECT * FROM schedule_votes')], votes)
            self.assertEqual(conn.execute('SELECT count(*) FROM team_bot_settings').fetchone()[0], 0)
            migrated = conn.execute('SELECT initiator_user_id,approval_mode,domain_key,policy_id,auto_approval_state FROM schedule_reviews WHERE id=?', (item['id'],)).fetchone()
            self.assertEqual(tuple(migrated), (None, 'manual_vote', None, None, None))
            self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])
        BackendStore(self.root)


class WindowInitiatorTests(topics.ChatTopicFixture):
    def test_multi_author_support_keeps_primary_speaker_without_changing_flow(self):
        text = '采购免审额度调整为800元。'
        primary = self.post_chat(self.room_a, self.users[1], text)
        support = self.post_chat(self.room_a, self.owner, '同意，按这个方案提交审核。', advance_sec=1)
        self.model.handler = lambda *_: ({'topics': [{
            'topic_id': 'limit', 'subject': '采购额度', 'status': 'converged',
            'evidence_msg_ids': [primary, support],
            'emit_claim': {'statement': text, 'quote_msg_id': primary, 'quote': text, 'subject': '采购额度',
                'supporting_quotes': [{'msg_id': support, 'quote': '同意，按这个方案提交审核。'}]},
        }]}, {})
        self.now_ref[0] += 95
        self.assertTrue(self.app.state.writing.process_next())
        items = self.call('GET', f'/teams/{self.team}/schedule/reviews')['items']
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['source_id'], primary)
        self.assertEqual(items[0]['initiator_user_id'], self.users[1]['id'])
        self.assertEqual(items[0]['approval_mode'], 'manual_vote')
        self.assertEqual(items[0]['status'], 'pending')
        self.assertEqual(items[0]['evidence_count'], 2)
