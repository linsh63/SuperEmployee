"""Real subprocess lifecycle checks; fake local services, no model or GPU calls."""
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch


MODULE = Path(__file__).resolve().parents[1] / 'scripts/k3_stack.py'
spec = importlib.util.spec_from_file_location('k3_stack', MODULE)
stack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stack)


class K3StackTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.runtime = self.root / '.stack'
        self.runtime.mkdir()
        frontend = self.root / 'frontend/node_modules/vite/bin'
        frontend.mkdir(parents=True)
        (frontend / 'vite.js').touch()
        def port():
            with socket.socket() as listener:
                listener.bind(('127.0.0.1', 0))
                return listener.getsockname()[1]
        self.config = {'data': str(self.root), 'runtime': str(self.runtime),
                       'frontend': str(self.root / 'frontend'), 'python': sys.executable,
                       'node': sys.executable, 'api_port': port(), 'web_port': port()}
        self.fake = self.root / 'service.py'
        self.fake.write_text('''import json,os,sys,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
role=sys.argv[1]
Path(role+'-env.json').write_text(json.dumps({'has_key':bool(os.environ.get('DEEPSEEK_API_KEY')),'has_feishu_secret':bool(os.environ.get('FEISHU_APP_SECRET')),'team_id':os.environ.get('HARNESS_FEISHU_TEAM_ID'),'embedded_worker':os.environ.get('FEISHU_EMBEDDED_WORKER')}))
if role in ('worker','feishu'):
 if role=='worker' and len(sys.argv)>2:raise SystemExit(3)
 if role=='feishu':
  if sys.argv[2]=='fail':raise SystemExit(4)
  time.sleep(float(sys.argv[2]));print('Feishu long connection connected',flush=True)
 while True:time.sleep(.1)
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  self.send_response(200);self.end_headers();self.wfile.write(b'{}')
 def log_message(self,*args):pass
HTTPServer(('127.0.0.1',int(sys.argv[2])),Handler).serve_forever()
''')
        self.wrapper = self.root / 'supervisor.py'
        self.wrapper.write_text('''import importlib.util,json,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('stack',sys.argv[1]);stack=importlib.util.module_from_spec(spec);spec.loader.exec_module(stack)
config=json.loads(sys.argv[2]);root=Path(config['data']);fake=str(root/'service.py')
stack.commands=lambda c:{'api':([sys.executable,fake,'api',str(c['api_port'])],root),
 'worker':([sys.executable,fake,'worker']+(['exit'] if c.get('fail') else []),root),
 'web':([sys.executable,fake,'web',str(c['web_port'])],root)}
original_commands=stack.commands
if config.get('feishu_enabled'):
 stack.commands=lambda c:{**original_commands(c),'feishu':([sys.executable,fake,'feishu',str(c.get('feishu_delay',0))],root)}
stack.supervise(config,json.load(sys.stdin))
''')
        self.supervisor = None

    def tearDown(self):
        if self.supervisor is not None:
            if self.supervisor.poll() is None:
                stack.stop_stack(self.config)
            self.supervisor.wait(timeout=10)

    def launch(self, *, fail=False, feishu=False, feishu_delay=0):
        self.config.update(fail=fail,feishu_enabled=feishu,feishu_delay=feishu_delay)
        self.supervisor = subprocess.Popen([sys.executable, '-B', str(self.wrapper), str(MODULE), json.dumps(self.config)],
                                           stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                           start_new_session=True, text=True)
        feishu_config={'app_id':'cli_fixture','team_id':'team_fixture','tenant_id':'tenant_fixture','settings':{'local':'configuration'}} if feishu else None
        self.supervisor.stdin.write(json.dumps({'key':'OFFLINE_SENTINEL_KEY','bootstrap':None,
            'feishu':feishu_config,'feishu_secret':'OFFLINE_FEISHU_SECRET'}))
        self.supervisor.stdin.close()
        deadline = time.monotonic()+10
        while time.monotonic()<deadline:
            state = stack.load_state(self.config)
            if state.get('status') in ('running','failed'):
                return state
            time.sleep(.05)
        self.fail('Supervisor startup timed out')

    def test_start_is_idempotent_stop_only_owns_its_children_and_no_key_is_persisted(self):
        unrelated = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(60)'])
        try:
            state = self.launch()
            self.assertEqual(state['status'],'running',state)
            self.assertEqual(set(state['children']),{'api','worker','web'})
            with patch.object(stack,'credentials',side_effect=AssertionError('Unexpected second credential prompt')):
                stack.start_stack(self.config)
            for role, expected in (('api',True),('worker',True),('web',False)):
                self.assertEqual(json.loads((self.root/(role+'-env.json')).read_text())['has_key'],expected)
            for path in self.root.rglob('*'):
                if path.is_file():self.assertNotIn('OFFLINE_SENTINEL_KEY',path.read_text())
            stack.stop_stack(self.config)
            self.supervisor.wait(timeout=10)
            for row in state['children'].values():self.assertFalse(stack.alive(row))
            self.assertIsNone(unrelated.poll())
            self.assertEqual(stack.load_state(self.config)['status'],'stopped')
        finally:
            unrelated.terminate();unrelated.wait(timeout=5)

    def test_child_failure_stops_the_entire_owned_stack(self):
        state = self.launch(fail=True)
        self.assertEqual(state['status'],'failed',state)
        self.supervisor.wait(timeout=10)
        for row in state['children'].values():self.assertFalse(stack.alive(row))
        self.assertIn('worker',state['error'])

    def test_recycled_pid_is_never_stopped(self):
        state = {'pid':__import__('os').getpid(),'start_time':'invalid-old-process-start','status':'running'}
        stack.save_state(self.config,state)
        stack.stop_stack(self.config)
        self.assertFalse(stack.alive(state))
        self.assertIsNotNone(stack.process_stamp(state['pid']))

    def test_occupied_port_fails_before_credentials_or_process_start(self):
        with socket.socket() as listener:
            listener.bind(('127.0.0.1',self.config['api_port']))
            with patch.object(stack,'credentials',side_effect=AssertionError('Unexpected credential prompt')):
                with self.assertRaisesRegex(RuntimeError,'已被占用'):
                    stack.start_stack(self.config)
            self.assertFalse((self.runtime/'state.json').exists())

    def test_existing_demo_is_default_and_explicit_data_path_is_preserved(self):
        import os
        demo=self.root/'.local/demo-trial-20261218/workspace'
        with patch.object(stack,'ROOT',self.root),patch.dict(os.environ,{},clear=True):
            self.assertEqual(stack.default_data_dir(),self.root/'.local/k3-experience')
            demo.mkdir(parents=True)
            (demo/'harness.sqlite3').touch()
            self.assertEqual(stack.configuration()['data'],str(demo))
            with patch.dict(os.environ,{'K3_DATA_DIR':str(self.root/'explicit')}):
                self.assertEqual(stack.configuration()['data'],str(self.root/'explicit'))

    def test_feishu_is_a_fourth_process_and_both_secrets_are_excluded_from_frontend(self):
        state=self.launch(feishu=True)
        self.assertEqual(state['status'],'running',state)
        self.assertEqual(set(state['children']),{'api','worker','web','feishu'})
        for role in ('api','worker','feishu'):
            env=json.loads((self.root/(role+'-env.json')).read_text())
            self.assertTrue(env['has_key']);self.assertTrue(env['has_feishu_secret'])
            self.assertEqual(env['team_id'],'team_fixture')
            if role == 'feishu':
                self.assertEqual(env['embedded_worker'], '0')
        web=json.loads((self.root/'web-env.json').read_text())
        self.assertFalse(web['has_key']);self.assertFalse(web['has_feishu_secret'])
        for path in self.root.rglob('*'):
            if path.is_file():
                self.assertNotIn('OFFLINE_SENTINEL_KEY',path.read_text())
                self.assertNotIn('OFFLINE_FEISHU_SECRET',path.read_text())
        self.assertEqual(json.loads((self.runtime/'feishu.json').read_text()),{'local':'configuration'})
        stack.stop_stack(self.config);self.supervisor.wait(timeout=10)
        for child in state['children'].values():self.assertFalse(stack.alive(child))

    def test_old_feishu_log_is_not_a_successful_connection_for_the_new_launch(self):
        (self.runtime/'feishu.log').write_text('Feishu long connection connected\n')
        started=time.monotonic()
        state=self.launch(feishu=True,feishu_delay=.7)
        self.assertEqual(state['status'],'running',state)
        self.assertGreaterEqual(time.monotonic()-started,.65)

    def test_listener_failure_stops_the_other_three_processes(self):
        state=self.launch(feishu=True,feishu_delay='fail')
        self.assertEqual(state['status'],'failed',state)
        self.assertIn('feishu',state['error'])
        self.supervisor.wait(timeout=10)
        for child in state['children'].values():self.assertFalse(stack.alive(child))

    def test_listener_command_enables_meetings_and_uses_the_shared_workspace(self):
        config={**self.config,'feishu_enabled':True,'feishu':{'team_id':'team','ws_proxy':True}}
        commands=stack.commands(config)
        command=commands['feishu'][0]
        self.assertIn('harness.channels.feishu_live',command)
        self.assertIn('--auto-join-bound-meetings',command)
        self.assertIn('--ws-proxy',command)
        self.assertEqual(command[command.index('--meeting-team-id')+1],'team')
        for role in ('api','worker','feishu'):
            args=commands[role][0]
            self.assertEqual(args[args.index('--data-dir')+1],self.config['data'])

    def test_both_credentials_are_requested_once_and_never_added_to_configuration(self):
        import os
        feishu={'app_id':'cli_fixture','team_id':'team','tenant_id':'tenant','settings':{}}
        with patch.dict(os.environ,{},clear=True),patch.object(stack,'feishu_configuration',return_value=feishu),\
             patch.object(stack,'existing_accounts',return_value=['demo-owner@example.com']),\
             patch.object(sys.stdin,'isatty',return_value=True),patch.object(stack,'getpass',side_effect=['model-secret','app-secret']) as prompt:
            config={**self.config,'feishu_enabled':True}
            payload,accounts=stack.credentials(config)
            self.assertEqual(prompt.call_count,2)
            self.assertEqual(payload['key'],'model-secret');self.assertEqual(payload['feishu_secret'],'app-secret')
            self.assertNotIn('model-secret',json.dumps(config));self.assertNotIn('app-secret',json.dumps(config))

    def test_feishu_configuration_follows_current_database_group_and_identity_bindings(self):
        import os,sqlite3,types
        config_path=self.root/'feishu.json'
        config_path.write_text(json.dumps({'tenant_key':'tenant','bot_open_id':'ou_bot','operator_email':'owner@example.com',
            'members':{'ou_owner':'owner@example.com'},'rooms':[{'chat_id':'oc_old','name':'old','project_ids':['project']}]}))
        with sqlite3.connect(self.root/'harness.sqlite3') as c:
            c.executescript("""CREATE TABLE users(id TEXT,email TEXT);
                CREATE TABLE team_members(team_id TEXT,user_id TEXT,role TEXT);
                CREATE TABLE team_feishu_identities(team_id TEXT,user_id TEXT,app_id TEXT,tenant_id TEXT,open_id TEXT);
                CREATE TABLE team_projects(team_id TEXT,project_id TEXT,main_group_id TEXT,archived_at REAL,created_at REAL);
                CREATE TABLE team_groups(id TEXT,platform TEXT,name TEXT);
                INSERT INTO users VALUES('owner','owner@example.com'),('reader','reader@example.com');
                INSERT INTO team_members VALUES('team','owner','owner'),('team','reader','member');
                INSERT INTO team_feishu_identities VALUES('team','owner','app','tenant','ou_owner'),('team','reader','app','tenant','ou_reader');
                INSERT INTO team_groups VALUES('oc_new','feishu','new group'),('virtual','internal','virtual');
                INSERT INTO team_projects VALUES('team','project','oc_new',NULL,0),('team','virtual-project','virtual',NULL,0);
            """)
        with patch.dict(os.environ,{'K3_FEISHU_CONFIG':str(config_path)},clear=True),\
             patch.dict(sys.modules,{'lark_oapi':types.ModuleType('lark_oapi')}):
            settings=stack.feishu_configuration(self.config)
            self.assertEqual(settings['settings']['rooms'],[{'chat_id':'oc_new','name':'new group','project_ids':['project']}])
            self.assertEqual(len(settings['settings']['members']),2)
            with patch.dict(os.environ,{'FEISHU_APP_ID':'wrong-app'}):
                with self.assertRaisesRegex(RuntimeError,'不唯一或不可用'):stack.feishu_configuration(self.config)


if __name__ == '__main__':unittest.main()
