"""Stage-0 lifecycle acceptance cases, intentionally red until the recorded gaps are fixed.

Run explicitly with ``python -m unittest discover -s tests -p audit_system_integrity.py -v``.
All databases, users, group rosters and transports are isolated fixtures. No live API is used.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.feishu import FeishuWorker
from harness.backend.feishu_setup import FeishuSetup
from harness.backend.store import BackendStore
from harness.backend.teams import TeamService
from harness.channels import FeishuAdapter
from harness.channels.base import ChannelInputError
from test_feishu_worker import AnswerModel, Embeddings


class FixtureTransport:
    """Mutable platform directory and roster; every outbound delivery is observable."""
    def __init__(self):
        self.groups = {'oc_a': ['ou_owner', 'ou_reader'], 'oc_b': ['ou_owner', 'ou_reader']}
        self.sent = []
        self.uploaded = []

    def __call__(self, request):
        if request.method != 'GET':
            self.sent.append(request)
            return {'code': 0, 'data': {'message_id': f'fixture-{len(self.sent)}'}}
        if request.path == '/open-apis/im/v1/chats':
            return {'code': 0, 'data': {'has_more': False, 'items': [
                {'chat_id': key, 'name': key, 'chat_mode': 'group', 'tenant_key': 'tenant-a'}
                for key in self.groups
            ]}}
        key = request.path.split('/chats/', 1)[1].split('/')[0]
        if key not in self.groups:
            return {'code': 230002, 'data': {}}
        if request.path.endswith('/members'):
            members = self.groups[key]
            return {'code': 0, 'data': {'has_more': False, 'member_total': len(members),
                'items': [{'member_id': member, 'member_id_type': 'open_id'} for member in members]}}
        return {'code': 0, 'data': {'chat_id': key, 'name': key,
                                  'chat_mode': 'group', 'tenant_key': 'tenant-a'}}

    def download(self, *_args):
        return b'original activity plan'

    def upload(self, name, stream):
        self.uploaded.append((name, stream.read()))
        return 'fixture-upload'


class AuditFixture(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory(prefix='se-audit-'))
        self.root = Path(folder)
        bootstrap = BackendStore(self.root)
        self.owner = bootstrap.create_user('owner@example.com', 'fixture-password')
        self.reader = bootstrap.create_user('reader@example.com', 'fixture-password')
        self.outsider = bootstrap.create_user('outsider@example.com', 'fixture-password')
        service = TeamService(bootstrap)
        self.team = service.create(self.owner, 'audit team', '')
        service.join(self.reader, self.team['inviteCode'])
        with bootstrap.database.connect(write=True) as conn:
            conn.execute('INSERT INTO team_feishu_identities(team_id, app_id, tenant_id, user_id, open_id) VALUES (?, ?, ?, ?, ?)',
                         (self.team['id'], 'app-a', 'tenant-a', self.owner['id'], 'ou_owner'))
        self.transport = FixtureTransport()
        self.adapter = FeishuAdapter(workspace_id='tenant-a', application_id='app-a',
                                     transport=self.transport, verify_ingress=lambda *_: True)
        self.setup = FeishuSetup(self.team['id'], self.adapter)
        self.app = create_app(self.root, qa_model=AnswerModel(), embedder=Embeddings(), feishu_setup=self.setup)
        self.store = self.app.state.store
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.owner_token = self.store.login('owner@example.com', 'fixture-password')
        self.reader_token = self.store.login('reader@example.com', 'fixture-password')
        self.outsider_token = self.store.login('outsider@example.com', 'fixture-password')
        self.project = self.request('POST', f'/teams/{self.team["id"]}/projects', self.owner_token,
            {'name': 'audit project', **self.binding('oc_a')}).json()['id']
        self.worker = FeishuWorker(app=self.app, adapter=self.adapter, operator_id=self.owner['id'],
            members={'ou_owner': self.owner['id'], 'ou_reader': self.reader['id']},
            bot_open_id='ou_bot', resources=self.transport)
        self.room = self.worker.bind_room('oc_a', 'audit group', [self.project])
        self.worker.sync_member(self.room, 'oc_a', 'ou_owner')
        self.worker.sync_member(self.room, 'oc_a', 'ou_reader')
        self.source = self.store.queue_import(self.owner, self.project, 'plan.md',
            '项目的预算为100元。', [], 'project', 'fixture-source')['id']
        self.drain()

    @staticmethod
    def binding(group):
        return {'bound_group_ids': [group], 'new_external_groups': [{
            'id': group, 'platform': 'feishu', 'platformLabel': '飞书',
            'groupName': group, 'isMultiProject': False}]}

    def request(self, method, path, token, body=None):
        return self.client.request(method, '/api/v1' + path,
            headers={'Authorization': f'Bearer {token}'}, json=body)

    def drain(self):
        for _ in range(100):
            work = self.store.process_next()
            work = self.app.state.mixed.process_next() or work
            work = self.app.state.qa.retriever.index_next() or work
            if not work:
                return
        self.fail('Fixture queue did not drain')

    def envelope(self, key, text='618项目资料已更新。', sender='ou_owner', kind='im.message.receive_v1'):
        header = {'event_type': kind, 'event_id': 'event-' + key,
                  'tenant_key': 'tenant-a', 'app_id': 'app-a', 'create_time': '1796745600000'}
        if kind == 'im.chat.member.user.deleted_v1':
            event = {'chat_id': 'oc_a', 'users': [{'user_id': {'open_id': 'ou_reader'}}]}
        else:
            event = {'sender': {'sender_type': 'user', 'sender_id': {'open_id': sender}},
                'message': {'chat_type': 'group', 'chat_id': 'oc_a', 'message_id': key,
                    'create_time': '1796745600000', 'message_type': 'text',
                    'content': json.dumps({'text': text}), 'mentions': []}}
        return {'header': header, 'event': event}

    def accept_message(self, key, text='618项目资料已更新。', sender='ou_owner'):
        event, = self.adapter.parse_inbound(json.dumps(self.envelope(key, text, sender)).encode())
        accepted = self.worker.accept(event)
        if accepted:
            self.assertTrue(self.worker.process_next())
        self.drain()
        return accepted


class LifecycleAcceptance(AuditFixture):
    def test_control_current_group_member_can_read_source(self):
        response = self.request('GET', f'/sources/{self.source}/raw', self.reader_token)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn('100', response.text)

    def test_control_unrelated_user_cannot_read_source(self):
        self.assertEqual(self.request('GET', f'/sources/{self.source}/raw', self.outsider_token).status_code, 404)

    def test_control_wrong_tenant_event_is_rejected(self):
        body = self.envelope('wrong-tenant')
        body['header']['tenant_key'] = 'tenant-b'
        with self.assertRaises(ChannelInputError):
            self.adapter.parse_inbound(json.dumps(body).encode())
        self.assertEqual(self.transport.sent, [])

    def test_control_repeated_message_is_idempotent_and_does_not_reply(self):
        self.assertTrue(self.accept_message('same-message'))
        self.assertFalse(self.accept_message('same-message'))
        with self.store.database.connect() as conn:
            count = conn.execute('SELECT count(*) FROM room_messages WHERE room_id = ?', (self.room,)).fetchone()[0]
        self.assertEqual(count, 1)
        self.assertEqual(self.transport.sent, [])

    def test_control_new_group_directory_appears_after_refresh(self):
        self.setup.refresh_groups()
        self.transport.groups['oc_new'] = ['ou_owner']
        self.setup.refresh_groups()
        self.assertIn('oc_new', {row['id'] for row in self.setup.list_groups('ou_owner')})
        self.assertNotIn('oc_new', {row['id'] for row in self.setup.list_groups('ou_reader')})

    def test_active_main_group_can_be_replaced_atomically(self):
        path = f'/teams/{self.team["id"]}/projects/{self.project}/groups'
        response = self.request('PUT', path, self.owner_token, self.binding('oc_b'))
        self.assertEqual(response.status_code, 204,
            'An authorized group replacement must work through the product API: ' + response.text)
        team = self.request('GET', '/teams', self.owner_token).json()[0]
        self.assertEqual(team['projects'][0]['boundGroupIds'], ['oc_b'])

    def test_departure_event_is_supported(self):
        payload = self.envelope('departure', kind='im.chat.member.user.deleted_v1')
        events = tuple(self.adapter.parse_inbound(json.dumps(payload).encode()))
        self.assertEqual(len(events), 1, 'User departure must become a supported inbound event, not disappear')

    def test_roster_removal_revokes_old_project_source_access(self):
        self.transport.groups['oc_a'] = ['ou_owner']
        self.assertTrue(self.accept_message('after-reader-left'))
        # A real inbound message has already caused an authoritative roster refresh.
        response = self.request('GET', f'/sources/{self.source}/raw', self.reader_token)
        self.assertEqual(response.status_code, 404,
            'Former group member can still fetch the old project file after roster refresh')

    def test_persisted_identity_is_used_without_startup_mapping(self):
        with self.store.database.connect() as conn:
            row = conn.execute('''SELECT user_id FROM team_feishu_identities
                WHERE team_id = ? AND app_id = 'app-a' AND tenant_id = 'tenant-a' AND open_id = 'ou_reader' ''',
                (self.team['id'],)).fetchone()
        self.assertEqual(row['user_id'], self.reader['id'])
        # Recreate the runtime with an old bootstrap map, preserving the verified database.
        self.worker = FeishuWorker(app=self.app, adapter=self.adapter, operator_id=self.owner['id'],
            members={'ou_owner': self.owner['id']}, bot_open_id='ou_bot', resources=self.transport)
        self.assertTrue(self.accept_message('persisted-reader', sender='ou_reader'),
            'Verified service-side identity is ignored unless duplicated in startup configuration')

    def test_two_messages_share_a_stable_space_archive(self):
        self.assertTrue(self.accept_message('first-archive', '618项目预算已确认。'))
        path = f'/space/items?team_id={self.team["id"]}'
        first = [row for row in self.request('GET', path, self.reader_token).json() if row['type'] == 'group_chat']
        self.assertEqual(len(first), 1)
        self.assertTrue(self.accept_message('second-archive', '618项目物料已就绪。'))
        second = [row for row in self.request('GET', path, self.reader_token).json() if row['type'] == 'group_chat']
        self.assertEqual(len(second), 1, 'One stable group archive should append the second message')
        self.assertEqual(second[0]['id'], first[0]['id'])
        self.assertIn('预算已确认', second[0]['content'])
        self.assertIn('物料已就绪', second[0]['content'])

    def test_control_current_roster_blocks_old_room_history(self):
        self.transport.groups['oc_a'] = ['ou_owner']
        self.assertTrue(self.accept_message('roster-history-check'))
        response = self.request('GET', f'/containers/{self.room}/messages', self.reader_token)
        self.assertEqual(response.status_code, 404,
            'The audience guard should already block a departed member from room history')


if __name__ == '__main__':
    unittest.main()
