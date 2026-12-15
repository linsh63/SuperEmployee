"""Exercise the real upstream SDK and serializers against a loopback HTTP fixture."""

import importlib.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('hindsight_client'), 'optional pinned Hindsight SDK not installed')
class OfficialSDKContractTests(unittest.TestCase):
    def test_service_sdk_is_safe_across_request_threads_and_async_shutdown(self):
        import asyncio
        from harness.backend import create_app  # noqa: F401
        from harness.backend.store import BackendStore
        from harness.memory.config import configured_memory
        calls=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append(body)
                data=json.dumps({'results':[{'id':'fact','text':'Project release is at 09:40 UTC.',
                                              'type':'world','document_id':'doc'}]}).encode()
                self.send_response(200)
                self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        serving=Thread(target=server.serve_forever,daemon=True)
        serving.start()
        memory=None
        try:
            with TemporaryDirectory() as tmp,patch.dict(os.environ,{
                'HARNESS_PROJECT_MEMORY_ENABLED':'1',
                'HINDSIGHT_URL':f'http://127.0.0.1:{server.server_port}',
                'HINDSIGHT_TIMEOUT':'1'}):
                memory=configured_memory(BackendStore(Path(tmp)))
                results,errors=[],[]
                def request():
                    try:
                        results.append(memory.read_client.recall(bank_id='thread-fixture',query='release'))
                    except Exception as error:
                        errors.append(type(error).__name__)
                for _ in range(2):
                    worker=Thread(target=request)
                    worker.start()
                    worker.join(timeout=10)
                    self.assertFalse(worker.is_alive())
                self.assertEqual(errors,[])
                self.assertEqual(len(results),2)
                async def async_caller():
                    result=memory.read_client.recall(bank_id='thread-fixture',query='release')
                    self.assertEqual(result.results[0].document_id,'doc')
                    memory.close()
                asyncio.run(async_caller())
                self.assertEqual(len(calls),3)
        finally:
            if memory is not None:
                memory.close()
            server.shutdown()
            server.server_close()
            serving.join(timeout=5)

    def test_thread_bound_transport_supports_native_retain_batch(self):
        from harness.memory.transport import ThreadBoundHindsight
        from types import SimpleNamespace
        seen=[]
        transport=ThreadBoundHindsight(lambda:SimpleNamespace(
            retain_batch=lambda **kw:seen.append(kw) or {'success':True},close=lambda:None),wait_timeout=2)
        try:
            value=transport.retain_batch(bank_id='fixture',items=[{'content':'fact'}],retain_async=False)
            self.assertTrue(value['success'])
            self.assertEqual(seen[0]['items'][0]['content'],'fact')
        finally:
            transport.close()

    def test_real_sdk_serialization_round_trip_and_source_mapping(self):
        from hindsight_client import Hindsight
        from evaluation.public_benchmarks.hindsight import HindsightMemory
        calls = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append((self.path, body))
                if self.path.endswith('/recall'):
                    document_id = calls[0][1]['items'][0]['document_id']
                    result = {'results': [{'id': 'fact-1', 'text': 'The user works at Acme.',
                                           'type': 'world', 'document_id': document_id}]}
                else:
                    bank = self.path.split('/banks/')[1].split('/')[0]
                    result = {'success': True, 'bank_id': bank, 'items_count': 1, 'async': False}
                encoded = json.dumps(result).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = Hindsight(base_url=f'http://127.0.0.1:{server.server_port}', timeout=5, max_attempts=1)
        reader = SimpleNamespace(complete_json=lambda *a, **k: ({'answer': 'Acme'}, {}))
        adapter = HindsightMemory(client, reader, namespace='sdk-contract')
        view = {'question': 'Where do I work?', 'question_date': '2023/05/10 (Wed) 12:00',
                'sessions': [{'id': 'opaque-1', 'date': '2023/05/08 (Mon) 12:00',
                              'messages': [{'role': 'user', 'content': 'I work at Acme.'}]}]}
        try:
            answer = adapter.answer(view)
            self.assertEqual(answer['hypothesis'], 'Acme')
            self.assertEqual(answer['contexts'][0]['session_id'], 'opaque-1')
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][1]['items'][0]['update_mode'], 'replace')
            self.assertEqual(calls[1][1]['types'], ['world', 'experience'])
            self.assertNotIn('Where do I work?', json.dumps(calls[0]))
        finally:
            adapter.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
