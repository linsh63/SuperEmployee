"""Manage only this launcher's API/Worker/Vite processes; credentials stay in memory."""
import argparse
from contextlib import contextmanager
import fcntl
from getpass import getpass
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def default_data_dir():
    demo = ROOT / '.local/demo-trial-20261218/workspace'
    return demo if (demo / 'harness.sqlite3').is_file() else ROOT / '.local/k3-experience'


def configuration():
    data = Path(os.environ.get('K3_DATA_DIR') or default_data_dir()).resolve()
    return {
        'data': str(data), 'runtime': str(data / '.stack'),
        'frontend': str(Path(os.environ.get('K3_FRONTEND_DIR', ROOT.parent / 'super-employee/frontend')).resolve()),
        'python': sys.executable, 'node': shutil.which('node') or '/home/linsih/.local/bin/node',
        'api_port': int(os.environ.get('K3_API_PORT', '8000')),
        'web_port': int(os.environ.get('K3_WEB_PORT', '5173')),
        'feishu_enabled': os.environ.get('K3_FEISHU_ENABLED','1').strip().lower() not in ('0','false','off'),
    }


def process_stamp(pid):
    """Linux start time fences stale PID files against unrelated recycled PIDs."""
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except (OSError, IndexError):
        return None


def load_state(config):
    try:
        return json.loads((Path(config['runtime']) / 'state.json').read_text())
    except (OSError, ValueError):
        return {}


def alive(state):
    return bool(state.get('start_time') and process_stamp(state.get('pid')) == state['start_time'])


def save_state(config, state):
    root = Path(config['runtime'])
    with tempfile.NamedTemporaryFile('w', dir=root, prefix='state-', delete=False) as file:
        json.dump(state, file, ensure_ascii=False, indent=2)
        file.write('\n')
        name = file.name
    os.replace(name, root / 'state.json')


@contextmanager
def locked(config):
    root = Path(config['runtime'])
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / 'control.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('已有启动/停止操作正在执行，请稍后运行 status。') from None
        yield


def check_port(port):
    if not 1 <= port <= 65535:
        raise RuntimeError('端口必须在 1–65535 之间。')
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('127.0.0.1', port))
        except OSError:
            raise RuntimeError(f'127.0.0.1:{port} 已被占用；未停止或替换现有进程。') from None


def existing_accounts(config):
    database = Path(config['data']) / 'harness.sqlite3'
    if not database.exists():
        return []
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as connection:
        return [r[0] for r in connection.execute('SELECT email FROM users ORDER BY is_admin DESC,email')]


def feishu_configuration(config):
    """Reuse verified tenant identities and CURRENT database bindings, no secrets."""
    from harness.channels.feishu_live import Settings
    try:
        import lark_oapi  # noqa: F401: fail before prompting or starting any service
    except ImportError:
        raise RuntimeError('飞书 SDK 未就绪，请通过 bash scripts/k3.sh 启动以加载既有 SDK。') from None
    database = Path(config['data']) / 'harness.sqlite3'
    if not database.is_file():
        raise RuntimeError('飞书需要已有团队绑定，请使用带演示数据的工作区。')
    explicit = os.environ.get('K3_FEISHU_CONFIG')
    candidates = [Path(explicit)] if explicit else [
        Path(config['data'])/'feishu-preview.json', Path(config['data'])/'feishu.json',
        ROOT/'.local/final-demo-team-v1/feishu-preview.json',
    ]
    selected = next((p for p in candidates if p.is_file()),None)
    if selected is None:
        raise RuntimeError('未找到飞书本地配置，请设置 K3_FEISHU_CONFIG 指向原有配置。')
    try:
        original = Settings.model_validate_json(selected.read_bytes())
    except (OSError,ValueError):
        raise RuntimeError('飞书本地配置格式不正确，尚未启动服务。') from None
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as connection:
        connection.row_factory=sqlite3.Row
        apps=connection.execute('''SELECT DISTINCT i.team_id,i.app_id,i.tenant_id FROM team_feishu_identities i
            JOIN team_members m ON m.team_id=i.team_id AND m.user_id=i.user_id
            JOIN users u ON u.id=i.user_id WHERE i.tenant_id=? AND u.email=? AND m.role IN ('owner','admin')''',
            (original.tenant_key,original.operator_email)).fetchall()
        app_id=os.environ.get('FEISHU_APP_ID')
        team_id=os.environ.get('HARNESS_FEISHU_TEAM_ID')
        apps=[r for r in apps if (not app_id or r['app_id']==app_id) and (not team_id or r['team_id']==team_id)]
        if len(apps)!=1:
            raise RuntimeError('飞书应用/团队绑定不唯一或不可用，请核对 FEISHU_APP_ID 和 HARNESS_FEISHU_TEAM_ID。')
        app=apps[0]
        members={r['open_id']:r['email'] for r in connection.execute('''SELECT i.open_id,u.email
            FROM team_feishu_identities i JOIN users u ON u.id=i.user_id JOIN team_members m
            ON m.team_id=i.team_id AND m.user_id=i.user_id WHERE i.team_id=? AND i.app_id=? AND i.tenant_id=?''',
            (app['team_id'],app['app_id'],app['tenant_id']))}
        rooms=[{'chat_id':r['main_group_id'],'name':r['name'],'project_ids':[r['project_id']]} for r in connection.execute('''
            SELECT p.project_id,p.main_group_id,g.name FROM team_projects p JOIN team_groups g ON g.id=p.main_group_id
            WHERE p.team_id=? AND p.archived_at IS NULL AND g.platform='feishu' AND substr(g.id,1,3)='oc_'
            ORDER BY p.created_at,p.project_id''',(app['team_id'],))]
    try:
        settings=Settings(tenant_key=original.tenant_key,bot_open_id=original.bot_open_id,
                          operator_email=original.operator_email,members=members,rooms=rooms)
    except ValueError:
        raise RuntimeError('当前飞书成员/真实群绑定不完整，尚未启动服务。') from None
    return {'app_id':app['app_id'],'team_id':app['team_id'],'tenant_id':app['tenant_id'],
            'settings':settings.model_dump(),'ws_proxy':os.environ.get('K3_FEISHU_WS_PROXY','0')=='1'}


def credentials(config):
    feishu = feishu_configuration(config) if config.get('feishu_enabled') else None
    key = os.environ.get('DEEPSEEK_API_KEY', '').strip()
    if not key:
        if not sys.stdin.isatty():
            raise RuntimeError('请在服务器交互终端运行启动命令，输入 DeepSeek Key（不回显）。')
        key = getpass('DeepSeek API Key（仅输入一次，不回显）: ').strip()
    if not key:
        raise RuntimeError('未填写模型 Key，尚未启动服务。')
    secret = ''
    if feishu:
        secret=os.environ.get('FEISHU_APP_SECRET','').strip()
        if not secret:
            if not sys.stdin.isatty():
                raise RuntimeError('请在服务器交互终端填写飞书 App Secret（不回显）。')
            print('飞书 App ID：'+feishu['app_id'])
            secret=getpass('飞书 App Secret（仅输入一次，不回显）: ').strip()
        if not secret:raise RuntimeError('未填写飞书 App Secret，尚未启动服务。')
    accounts = existing_accounts(config)
    bootstrap = None
    if not accounts:
        if not sys.stdin.isatty():
            raise RuntimeError('首次启动需要在交互终端设置平台登录账号密码。')
        email = input('首次登录邮箱 [k3-owner@example.com]: ').strip() or 'k3-owner@example.com'
        password = getpass('设置平台登录密码（8–128 位，不回显）: ')
        if password != getpass('再次输入登录密码: '):
            raise RuntimeError('两次密码不一致，尚未启动服务。')
        from harness.backend.api import Credentials
        try:
            validated = Credentials(email=email, password=password)
        except ValueError:
            raise RuntimeError('邮箱或密码格式不符合要求，尚未启动服务。') from None
        bootstrap = {'email': validated.email, 'password': validated.password.get_secret_value()}
        accounts = [bootstrap['email']]
    demo_accounts = [email for email in ('demo-owner@example.com', 'demo-new@example.com') if email in accounts]
    return {'key': key, 'bootstrap': bootstrap,'feishu':feishu,'feishu_secret':secret}, demo_accounts or accounts[:5]


def commands(config):
    common = [config['python'], '-B', '-m', 'harness.backend', '--data-dir', config['data']]
    result = {
        'api': (common + ['serve', '--host', '127.0.0.1', '--port', str(config['api_port'])], ROOT),
        'worker': (common + ['worker', '--qa-index'], ROOT),
        'web': ([config['node'], 'node_modules/vite/bin/vite.js', '--host', '127.0.0.1',
                 '--port', str(config['web_port']), '--strictPort'], config['frontend']),
    }
    if config.get('feishu_enabled'):
        feishu=config['feishu']
        args=[config['python'],'-B','-m','harness.channels.feishu_live','--data-dir',config['data'],
              '--config',str(Path(config['runtime'])/'feishu.json'),'--meeting-team-id',feishu['team_id'],
              '--auto-join-bound-meetings']
        if feishu.get('ws_proxy'):args.append('--ws-proxy')
        result['feishu']=(args,ROOT)
    return result


def ready(url):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


def supervise(config, payload):
    """Detached foreground supervisor; no secret is written to state/log files."""
    stop = False
    children = {}
    handles = []
    log_offsets={}
    state = {'pid': os.getpid(), 'start_time': process_stamp(os.getpid()), 'status': 'starting',
             'api_port': config['api_port'], 'web_port': config['web_port'], 'children': {}}
    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, request_stop)
    try:
        config['feishu']=payload.pop('feishu',None)
        if config.get('feishu_enabled') and not config['feishu']:
            raise RuntimeError('缺少飞书启动配置，未启动部分服务。')
        save_state(config, state)
        if payload.get('bootstrap'):
            from harness.backend.store import BackendStore
            account = payload['bootstrap']
            BackendStore(Path(config['data'])).bootstrap_admin(account['email'], account['password'])
            account.clear()
        env = dict(os.environ)
        env['DEEPSEEK_API_KEY'] = payload.pop('key')
        if config.get('feishu_enabled'):
            feishu=config['feishu']
            env.update(FEISHU_APP_ID=feishu['app_id'],FEISHU_APP_SECRET=payload.pop('feishu_secret'),
                       HARNESS_FEISHU_TEAM_ID=feishu['team_id'],HARNESS_FEISHU_TENANT=feishu['tenant_id'])
            config_path=Path(config['runtime'])/'feishu.json'
            config_path.write_text(json.dumps(feishu['settings'],ensure_ascii=False,indent=2)+'\n')
            config_path.chmod(0o600)
        else:
            # Offline checks must not accidentally activate inherited live credentials.
            for name in ('FEISHU_APP_ID','FEISHU_APP_SECRET','HARNESS_FEISHU_TEAM_ID','HARNESS_FEISHU_TENANT'):
                env.pop(name,None)
        for name, (command, cwd) in commands(config).items():
            if stop:
                break
            child_env = env
            if name == 'feishu':
                # k3_stack already launches a dedicated `worker` process; disable the
                # embedded BackgroundWorker inside feishu_live to avoid duplicate polling/indexing.
                child_env = {**env, 'FEISHU_EMBEDDED_WORKER': '0'}
            elif name == 'web':
                child_env = {k: v for k, v in env.items() if not k.endswith('_API_KEY') and k != 'FEISHU_APP_SECRET'}
                child_env.update(VITE_DATA_MODE='api', VITE_CHAT_MODE='',
                                 VITE_API_PROXY_TARGET=f"http://127.0.0.1:{config['api_port']}")
            log = (Path(config['runtime']) / (name + '.log')).open('a')
            log.flush();log_offsets[name]=log.tell()
            handles.append(log)
            child = subprocess.Popen(command, cwd=cwd, env=child_env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children[name] = child
            state['children'][name] = {'pid': child.pid, 'start_time': process_stamp(child.pid)}
            save_state(config, state)
        env.pop('DEEPSEEK_API_KEY', None)
        env.pop('FEISHU_APP_SECRET',None)
        urls = [f"http://127.0.0.1:{config['api_port']}/healthz", f"http://127.0.0.1:{config['web_port']}/"]
        deadline = time.monotonic() + 90
        while not stop:
            failed = next((name for name, child in children.items() if child.poll() is not None), None)
            if failed:
                raise RuntimeError(f'{failed} 进程已退出，请查看 {failed}.log。')
            if state['status'] == 'starting':
                connected=True
                if config.get('feishu_enabled'):
                    with (Path(config['runtime'])/'feishu.log').open() as log:
                        log.seek(log_offsets['feishu'])
                        connected='Feishu long connection connected' in log.read()
                if connected and all(ready(url) for url in urls):
                    state['status'] = 'running'
                    save_state(config, state)
                elif time.monotonic() > deadline:
                    raise RuntimeError('服务启动超时，请查看 api.log / worker.log / web.log / feishu.log。')
            time.sleep(.25)
    except Exception as error:
        state.update(status='failed', error=str(error) if isinstance(error, RuntimeError) else type(error).__name__)
    finally:
        # Signal only child process groups created by this supervisor.
        for child in children.values():
            if child.poll() is None:
                try: os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError: pass
        for child in children.values():
            try: child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try: os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                child.wait()
        for handle in handles:
            handle.close()
        if state['status'] != 'failed':
            state['status'] = 'stopped'
        save_state(config, state)


def status(config):
    state = load_state(config)
    if not alive(state):
        print('未运行。' + (' 上次错误：' + state['error'] if state.get('error') else ''))
        return False
    print('运行中。' if state.get('status') == 'running' else '启动中。')
    for name, child in state.get('children', {}).items():
        print(f"  {name}: {'运行中' if alive(child) else '已退出'} (PID {child['pid']})")
    print(f"浏览器：http://127.0.0.1:{state['web_port']}\n日志：{config['runtime']}")
    return True


def stop_stack(config):
    state = load_state(config)
    if not alive(state):
        print('未运行，无需停止。')
        return
    os.kill(state['pid'], signal.SIGTERM)
    deadline = time.monotonic() + 35
    while alive(state) and time.monotonic() < deadline:
        time.sleep(.15)
    if alive(state):
        raise RuntimeError('停止尚未完成，请查看运行日志；未强杀其他进程。')
    print('API、Worker、前端及飞书监听已停止；数据保留。')


def start_stack(config):
    state=load_state(config)
    if alive(state):
        if config.get('feishu_enabled') and 'feishu' not in state.get('children',{}):
            raise RuntimeError('当前运行的是旧版三进程环境，请运行 bash scripts/k3.sh restart 启用飞书。')
        status(config)
        return
    frontend = Path(config['frontend'])
    if not (frontend / 'node_modules/vite/bin/vite.js').exists():
        raise RuntimeError(f'前端依赖未就绪：{frontend}/node_modules。')
    if config['api_port'] == config['web_port']:
        raise RuntimeError('API 和前端必须使用不同端口。')
    for port in (config['api_port'], config['web_port']):
        check_port(port)
    payload, accounts = credentials(config)
    log_path = Path(config['runtime']) / 'supervisor.log'
    with log_path.open('a') as log:
        child = subprocess.Popen([config['python'], '-B', str(Path(__file__).resolve()), '_serve'],
                                 stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                 env=os.environ, start_new_session=True, text=True)
        # Pipe is anonymous; credentials are absent from argv and persisted state.
        child.stdin.write(json.dumps(payload))
        child.stdin.close()
        payload.clear()
        deadline = time.monotonic() + 100
        try:
            while time.monotonic() < deadline:
                state = load_state(config)
                if state.get('pid') == child.pid and state.get('status') == 'running':
                    status(config)
                    print('登录账号：' + ', '.join(accounts))
                    print(f"自己电脑执行：ssh -N -L {config['web_port']}:127.0.0.1:{config['web_port']} 45-cn2")
                    return
                if child.poll() is not None:
                    raise RuntimeError(state.get('error', f'启动失败，请查看 {log_path}'))
                time.sleep(.25)
        except KeyboardInterrupt:
            child.terminate()
            raise
        child.terminate()
        raise RuntimeError('等待启动超时，请运行 status 查看状态。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', default='start', choices=('start', 'stop', 'status', 'restart', '_serve'))
    args = parser.parse_args()
    config = configuration()
    if args.action == '_serve':
        supervise(config, json.load(sys.stdin))
        return
    try:
        with locked(config):
            if args.action == 'status': status(config)
            elif args.action == 'stop': stop_stack(config)
            else:
                if args.action == 'restart': stop_stack(config)
                start_stack(config)
    except (RuntimeError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
