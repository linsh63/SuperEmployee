import importlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from harness.backend import create_app
from test_chat import Embeddings, Model


class ChatCLITests(unittest.TestCase):
    def module(self):
        try:
            return importlib.import_module('harness.chat_cli')
        except ImportError:
            self.fail('Interactive Chat CLI is missing')

    def test_sse_keeps_multiline_json_and_ignores_heartbeats(self):
        m = self.module()
        lines = [': keepalive', '', 'data: {"type":"part",',
                 'data: "text":"已核对的正文"}', '', 'data: {"type":"done","answer":{}}', '']
        self.assertEqual(list(m.events(lines)), [
            {'type': 'part', 'text': '已核对的正文'}, {'type': 'done', 'answer': {}}])

    def test_missing_done_is_an_error_and_post_is_never_retried(self):
        m = self.module()
        requests = []
        def handle(request):
            requests.append(request)
            return httpx.Response(200, headers={'content-type': 'text/event-stream'},
                                  text='data: {"type":"progress","stage":"retrieval"}\n\n')
        with httpx.Client(transport=httpx.MockTransport(handle)) as http:
            api = m.ChatAPI('http://127.0.0.1:8000', token='PRIVATE_TOKEN', client=http)
            with self.assertRaises(m.CLIError) as caught:
                api.ask('team', 'session', '问题', lambda event: None)
        self.assertEqual(caught.exception.code, 'incomplete_stream')
        self.assertEqual(len(requests), 1)
        self.assertNotIn('PRIVATE', str(caught.exception))

    def test_done_returns_before_unfinished_title_and_error_is_safe(self):
        m = self.module()
        def handle(request):
            return httpx.Response(200, headers={'content-type': 'text/event-stream'},
                text='data: {"type":"done","answer":{"answer":"正文"}}\n\n'
                     'data: PRIVATE_TRAILING_INVALID_FRAME\n\n')
        with httpx.Client(transport=httpx.MockTransport(handle)) as http:
            api = m.ChatAPI('http://127.0.0.1:8000', token='PRIVATE_TOKEN', client=http)
            self.assertEqual(api.ask('team', 'session', '问题', lambda event: None)['answer'], '正文')
        def rejected(request):
            return httpx.Response(401, json={'code': 'unauthorized', 'detail': 'PRIVATE_TOKEN'})
        with httpx.Client(transport=httpx.MockTransport(rejected)) as http:
            api = m.ChatAPI('http://127.0.0.1:8000', token='PRIVATE_TOKEN', client=http)
            with self.assertRaises(m.CLIError) as caught:
                api.teams()
            self.assertEqual(caught.exception.code, 'unauthorized')
            self.assertNotIn('PRIVATE', str(caught.exception))
            self.assertIsNone(api.token)

    def test_renderer_ignores_unverified_deltas_and_does_not_duplicate_final_body(self):
        m = self.module()
        out, err = StringIO(), StringIO()
        renderer = m.Renderer(out, err)
        renderer.event({'type': 'delta', 'text': 'UNVERIFIED_DRAFT'})
        renderer.event({'type': 'summary', 'text': '简短概述'})
        renderer.event({'type': 'part', 'text': '新增返回201。', 'citation_ids': ['c1'],
                        'citations': [{'id': 'c1', 'display': {'title': '测试记录.md'}}]})
        renderer.finish({'status': 'answered', 'summary': '简短概述', 'answer': '新增返回201。',
                         'run_id': 'run1', 'citations': []})
        self.assertNotIn('UNVERIFIED', out.getvalue())
        self.assertEqual(out.getvalue().count('新增返回201。'), 1)
        self.assertEqual(out.getvalue().count('简短概述'), 1)
        self.assertIn('测试记录.md', out.getvalue())

    def test_reset_and_changed_final_answer_are_explicit(self):
        m = self.module()
        out = StringIO()
        renderer = m.Renderer(out, StringIO())
        renderer.event({'type': 'part', 'text': '先前内容', 'citations': []})
        renderer.event({'type': 'reset'})
        renderer.event({'type': 'part', 'text': '新内容', 'citations': []})
        renderer.finish({'answer': '最终核对结果', 'status': 'answered', 'citations': []})
        self.assertIn('重新核对', out.getvalue())
        self.assertIn('最终', out.getvalue())
        self.assertIn('最终核对结果', out.getvalue())

    def test_base_url_rejects_credentials_redirect_targets_and_remote_plaintext(self):
        m = self.module()
        for url in ['https://user:PRIVATE@example.com', 'https://example.com/?token=PRIVATE',
                    'http://remote.example.com', 'https://example.com/unrelated/path']:
            with self.subTest(url=url), self.assertRaises(ValueError):
                m.ChatAPI(url)

    def test_backend_cannot_inject_terminal_escape_sequences(self):
        m = self.module()
        out = StringIO()
        renderer = m.Renderer(out, StringIO())
        renderer.finish({'status': 'answered', 'answer': '结果\x1b[2J\x1b]52;c;ZmFrZQ==\x07',
                         'citations': []})
        self.assertNotIn('\x1b', out.getvalue())
        self.assertNotIn('\x07', out.getvalue())

    def test_cli_login_uses_hidden_prompt_and_logs_out_only_its_own_token(self):
        m = self.module()
        with (patch.dict('os.environ', {}, clear=True),
              patch.object(m, 'ChatAPI') as factory,
              patch.object(m, 'getpass', return_value='PRIVATE_PASSWORD') as secret,
              patch.object(m, 'Renderer'), patch('builtins.print') as printed):
            api = factory.return_value
            api.token = None
            api.owns_token = True
            api.teams.return_value = [{'id': 'team', 'name': '测试团队'}]
            api.ask.return_value = {'answer': '答复', 'status': 'answered'}
            self.assertEqual(m.main(['--email', 'owner@example.com', '--question', '问题']), 0)
            secret.assert_called_once()
            api.login.assert_called_once_with('owner@example.com', 'PRIVATE_PASSWORD')
            api.logout.assert_called_once()
            api.close.assert_called_once()
            self.assertNotIn('PRIVATE_PASSWORD', str(printed.call_args_list))


class ChatCLIBackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.model = Model()
        self.app = create_app(Path(self.temp.name), qa_model=self.model, embedder=Embeddings())
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(lambda: self.client.__exit__(None, None, None))
        self.store = self.app.state.store
        self.store.bootstrap_admin('owner@example.com', 'testing-password')

    def module(self):
        try:
            return importlib.import_module('harness.chat_cli')
        except ImportError:
            self.fail('Interactive Chat CLI is missing')

    def test_login_stream_history_and_team_revocation_use_real_api(self):
        m = self.module()
        api = m.ChatAPI('http://127.0.0.1:8000', client=self.client)
        api.login('owner@example.com', 'testing-password')
        headers = {'Authorization': 'Bearer ' + api.token}
        team = self.client.post('/api/v1/teams', headers=headers, json={'name': '测试团队'}).json()
        self.assertEqual(api.teams()[0]['id'], team['id'])
        source = self.client.post('/api/v1/projects/' + team['sharedProjectId'] + '/sources',
            headers=headers, json={'filename': '规则资料.md', 'content': '当前权重是20%。'})
        self.assertEqual(source.status_code, 202, source.text)
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        self.model.summarize_answer = lambda question, answer: '当前权重是20%。'
        seen = []
        result = api.ask(team['id'], 'terminal-session', '618营销 · 通用 权重是多少？', seen.append)
        self.assertEqual(result['status'], 'answered')
        self.assertTrue(result['citations'])
        self.assertIn('summary', result)
        self.assertTrue(any(event['type'] == 'summary' for event in seen))
        history = api.sessions(team['id'])
        self.assertEqual(history[0]['id'], 'terminal-session')
        self.assertEqual(history[0]['turns'][0]['reply']['answer'], result['answer'])
        self.client.post('/api/v1/auth/register', json={'email': 'peer@example.com', 'password': 'testing-password'})
        peer = m.ChatAPI('http://127.0.0.1:8000', client=self.client)
        peer.login('peer@example.com', 'testing-password')
        self.assertEqual(peer.teams(), [])
        with self.assertRaises(m.CLIError) as denied:
            peer.sessions(team['id'])
        self.assertEqual(denied.exception.status, 404)
        peer.request('POST', '/teams/join', json={'invite_code': team['inviteCode']})
        self.assertEqual(peer.sessions(team['id']), [])
        peer_id = peer.request('GET', '/auth/me')['id']
        api.request('DELETE', f"/teams/{team['id']}/members/{peer_id}")
        with self.assertRaises(m.CLIError) as revoked:
            peer.ask(team['id'], 'peer-session', '权重是多少？', lambda event: None)
        self.assertEqual(revoked.exception.status, 404)
        api.logout()
        self.assertIsNone(api.token)

    def test_terminal_reuses_team_and_session_and_never_echoes_password(self):
        m = self.module()
        api = m.ChatAPI('http://127.0.0.1:8000', client=self.client)
        api.login('owner@example.com', 'testing-password')
        team = self.client.post('/api/v1/teams', headers={'Authorization': 'Bearer ' + api.token},
                                json={'name': '测试团队'}).json()
        answers = []
        def ask(team_id, session_id, content, emit):
            answers.append((team_id, session_id, content))
            return {'status': 'clarify', 'answer': '请说明项目。', 'citations': []}
        out, err = StringIO(), StringIO()
        with patch.object(api, 'ask', side_effect=ask):
            m.interact(api, team['id'], 'initial-session', read=iter(['第一问', '第二问', '/new', '第三问', '/quit']).__next__,
                       out=out, err=err)
        self.assertEqual(answers[0][1], answers[1][1])
        self.assertNotEqual(answers[1][1], answers[2][1])
        self.assertNotIn('testing-password', out.getvalue() + err.getvalue())


if __name__ == '__main__':
    unittest.main()
