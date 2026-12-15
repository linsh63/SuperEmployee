"""Terminal client for the production Chat HTTP/SSE endpoints; no separate QA pipeline."""
import argparse
from getpass import getpass
import json
import os
import re
import sys
from urllib.parse import urlsplit
from uuid import uuid4

import httpx


_SESSION = re.compile(r'^[A-Za-z0-9_-]{1,96}$')
_CODE = re.compile(r'^[a-z][a-z0-9_]{0,79}$')
_ESCAPES = re.compile(r'\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]')
STAGES = {
    'intent_recognition': '理解问题', 'context_selection': '定位范围',
    'evidence_retrieval': '检索资料', 'reading_sources': '读取资料',
    'change_assessment': '核对变更', 'answer_generation': '整理回答',
    'citation_verification': '核对引用', 'summarizing': '提炼结论',
}


def clean(value):
    text = _ESCAPES.sub('', str(value))
    return ''.join(c for c in text if c in '\n\t' or (ord(c) >= 32 and ord(c) != 127))


class CLIError(Exception):
    def __init__(self, code, status=None):
        self.code = code if isinstance(code, str) and _CODE.fullmatch(code) else 'request_failed'
        self.status = status
        super().__init__(self.code + (f' / HTTP {status}' if status else ''))


def events(lines):
    """Decode SSE data frames; iter_lines handles arbitrary HTTP chunk boundaries."""
    data = []
    for line in lines:
        if line == '':
            if data:
                try:
                    event = json.loads('\n'.join(data))
                except ValueError:
                    raise CLIError('invalid_stream') from None
                if not isinstance(event, dict) or not isinstance(event.get('type'), str):
                    raise CLIError('invalid_stream')
                yield event
                data = []
        elif line.startswith('data:'):
            data.append(line[5:].removeprefix(' '))
    if data:
        # A frame must end with a blank line; don't accept truncated JSON as completion.
        raise CLIError('incomplete_stream')


class ChatAPI:
    def __init__(self, base_url, *, token=None, client=None, timeout=180):
        parsed = urlsplit(base_url)
        local = parsed.hostname in {'localhost', '127.0.0.1', '::1'}
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.scheme not in {'http', 'https'} or (parsed.scheme == 'http' and not local)
                or parsed.path.rstrip('/') not in {'', '/api/v1'}):
            raise ValueError('Use a loopback HTTP or HTTPS API base URL without credentials')
        root = base_url.rstrip('/')
        self.base_url = root if root.endswith('/api/v1') else root + '/api/v1'
        self.token, self.owns_token = token, False
        self.owns_client = client is None
        self.client = client if client is not None else httpx.Client(
            timeout=httpx.Timeout(timeout, connect=10), follow_redirects=False, trust_env=True)

    def close(self):
        if self.owns_client:
            self.client.close()

    def _headers(self):
        return {'Authorization': 'Bearer ' + self.token} if self.token else {}

    def _check(self, response):
        if 200 <= response.status_code < 300:
            return
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        if response.status_code == 401:
            self.token = None
        raise CLIError(payload.get('code', 'request_failed') if isinstance(payload, dict) else 'request_failed',
                       response.status_code)

    def request(self, method, path, **kwargs):
        try:
            response = self.client.request(method, self.base_url + path, headers=self._headers(), **kwargs)
            self._check(response)
            return response.json() if response.content else None
        except httpx.HTTPError:
            raise CLIError('connection_failed') from None
        except ValueError:
            raise CLIError('invalid_response') from None

    def login(self, email, password):
        result = self.request('POST', '/auth/login', json={'email': email, 'password': password})
        if not isinstance(result, dict) or not isinstance(result.get('access_token'), str):
            raise CLIError('invalid_response')
        self.token, self.owns_token = result['access_token'], True

    def logout(self):
        try:
            if self.token:
                self.request('POST', '/auth/logout')
        finally:
            self.token, self.owns_token = None, False

    def teams(self):
        return self.request('GET', '/teams')

    def sessions(self, team):
        return self.request('GET', '/chat/sessions', params={'team_id': team})

    def ask(self, team, session, content, emit):
        if not _SESSION.fullmatch(session):
            raise CLIError('invalid_session_id')
        if not content.strip() or len(content) > 4000:
            raise CLIError('invalid_question')
        try:
            with self.client.stream('POST', self.base_url + '/chat/ask/stream', headers={
                    **self._headers(), 'Accept': 'text/event-stream'}, json={
                    'team_id': team, 'session_id': session, 'content': content,
                    'include_timeline': False}) as response:
                if not 200 <= response.status_code < 300:
                    response.read()
                    self._check(response)
                if not response.headers.get('content-type', '').startswith('text/event-stream'):
                    raise CLIError('invalid_stream')
                for event in events(response.iter_lines()):
                    if event['type'] == 'error':
                        raise CLIError(event.get('code', 'chat_stream_failed'), event.get('status'))
                    if event['type'] == 'done':
                        answer = event.get('answer')
                        if not isinstance(answer, dict):
                            raise CLIError('invalid_stream')
                        # Titles may finish later; final answer does not depend on the title task.
                        return answer
                    emit(event)
        except httpx.HTTPError:
            # Never automatically retry a POST: the server may have already saved this turn.
            raise CLIError('connection_failed') from None
        raise CLIError('incomplete_stream')


class Renderer:
    def __init__(self, out=None, err=None):
        self.out = out if out is not None else sys.stdout
        self.err = err if err is not None else sys.stderr
        self.parts, self.summary, self.stages = [], '', set()

    def line(self, value='', *, progress=False):
        print(clean(value), file=self.err if progress else self.out, flush=True)

    def references(self, citations):
        for ref in citations:
            display = ref.get('display') or {}
            title = display.get('title') or ref.get('source_id', '来源')
            locator = ref.get('locator')
            self.line('  ↳ ' + str(title) + (' · ' + str(locator) if locator else ''))

    def event(self, event):
        kind = event['type']
        if kind == 'progress':
            stage = event.get('stage', '')
            names = event.get('source_names') or []
            label = STAGES.get(stage, stage)
            detail = label + ('：' + '、'.join(names) if names else '')
            if detail and detail not in self.stages:
                self.line('[工作] ' + detail, progress=True)
                self.stages.add(detail)
        elif kind == 'summary' and isinstance(event.get('text'), str):
            self.summary = event['text']
            self.line('\n' + self.summary + '\n')
        elif kind == 'part' and isinstance(event.get('text'), str):
            self.parts.append(event['text'])
            self.line(event['text'])
            self.references(event.get('citations') or [])
            self.line()
        elif kind == 'reset':
            if self.parts:
                self.line('（正在重新核对，以上内容以最终答复为准。）')
            self.parts, self.summary = [], ''
        # delta is a pre-verification draft. Never present it as the final answer.

    def finish(self, answer):
        summary = answer.get('summary') or ''
        if summary and summary != self.summary:
            self.line('\n' + summary + '\n')
        body = answer.get('answer') or ''
        if '\n\n'.join(self.parts) != body:
            if self.parts:
                self.line('最终答复（已核对）：')
            self.line(body)
            self.references(answer.get('citations') or [])
        status = answer.get('status', 'unknown')
        elapsed = answer.get('elapsed_ms')
        self.line(f"[状态] {status}" + (f' · {elapsed / 1000:.2f}s' if isinstance(elapsed, (int, float)) else '')
                  + (' · run_id=' + str(answer['run_id']) if answer.get('run_id') else ''), progress=True)


HELP = '''命令：/new 新会话；/chats 列出会话；/use ID 继续旧会话；/history 当前历史；
/trace 查看上一轮实际处理步骤；/help 帮助；/quit 退出。'''


def interact(api, team, session, *, read=None, out=None, err=None):
    out, err = out or sys.stdout, err or sys.stderr
    read = read or (lambda: input('你> '))
    last = None
    print(HELP, file=out)
    print('当前会话：' + session, file=out)
    while True:
        try:
            text = read().strip()
        except (EOFError, StopIteration):
            break
        except KeyboardInterrupt:
            print('\n输入已取消。/quit 退出。', file=err)
            continue
        if not text:
            continue
        try:
            if text == '/quit':
                break
            if text == '/help':
                print(HELP, file=out)
            elif text == '/new':
                session, last = 'cli-' + uuid4().hex, None
                print('当前会话：' + session, file=out)
            elif text == '/chats':
                for item in api.sessions(team):
                    print(clean(f"{item['id']}  {item['title']}  ({len(item['turns'])} 轮)"), file=out)
            elif text.startswith('/use '):
                target = text[5:].strip()
                if target not in {item['id'] for item in api.sessions(team)}:
                    raise CLIError('session_not_found')
                session, last = target, None
                print('当前会话：' + session, file=out)
            elif text == '/history':
                current = next((item for item in api.sessions(team) if item['id'] == session), None)
                for turn in current['turns'] if current else []:
                    print(clean('你> ' + turn['question']), file=out)
                    Renderer(out, err).finish(turn['reply'])
                if not current or not current['turns']:
                    print('当前会话没有可显示的历史。', file=out)
            elif text == '/trace':
                for step in (last or {}).get('processing_steps', []):
                    print(clean(json.dumps(step, ensure_ascii=False)), file=out)
                if last is None:
                    print('当前终端尚无已完成答复。', file=out)
            elif text.startswith('/'):
                print('未知命令。输入 /help 查看帮助。', file=err)
            else:
                renderer = Renderer(out, err)
                last = api.ask(team, session, text, renderer.event)
                renderer.finish(last)
        except KeyboardInterrupt:
            print('\n已断开等待，服务端可能继续完成。可用 /history 查看；不会自动重发。', file=err)
        except CLIError as error:
            print('请求未完成：' + str(error), file=err)
            if error.status == 401:
                return
    return session


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default=os.environ.get('SUPEREMPLOYEE_API_URL', 'http://127.0.0.1:8000'))
    parser.add_argument('--email', help='Account email; password is entered without echo')
    parser.add_argument('--team', help='Team ID; otherwise select from authorized teams')
    parser.add_argument('--session', default='cli-' + uuid4().hex, help='Continue a Chat session ID')
    parser.add_argument('--question', help='Ask one question, then exit')
    args = parser.parse_args(argv)
    if not _SESSION.fullmatch(args.session):
        parser.error('Invalid Chat session ID')
    try:
        api = ChatAPI(args.url, token=os.environ.get('SUPEREMPLOYEE_TOKEN'))
    except ValueError as error:
        parser.error(str(error))
    try:
        if not api.token:
            email = args.email or input('邮箱: ').strip()
            api.login(email, getpass('密码（输入不回显）: '))
        teams = api.teams()
        if not teams:
            raise CLIError('no_team_membership')
        if args.team:
            team = next((item for item in teams if item['id'] == args.team), None)
            if team is None:
                raise CLIError('team_not_found')
        elif len(teams) == 1:
            team = teams[0]
        else:
            for index, item in enumerate(teams, 1):
                print(clean(f"{index}. {item['name']} ({item['id']})"))
            choice = input('选择团队编号: ').strip()
            if not choice.isdigit() or not 1 <= int(choice) <= len(teams):
                raise CLIError('invalid_team_selection')
            team = teams[int(choice) - 1]
        print(clean('团队：' + team['name']))
        if args.question is not None:
            renderer = Renderer()
            renderer.finish(api.ask(team['id'], args.session, args.question, renderer.event))
        else:
            interact(api, team['id'], args.session)
        return 0
    except CLIError as error:
        print('请求未完成：' + str(error), file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print('\n已退出，当前会话保存在服务端。', file=sys.stderr)
        return 130
    finally:
        if api.owns_token:
            try:
                api.logout()
            except CLIError:
                pass
        api.close()


if __name__ == '__main__':
    raise SystemExit(main())
