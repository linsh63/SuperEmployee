"""Terminal memory trials use normal authentication and never expose credentials."""

from contextlib import redirect_stdout
from io import StringIO
import os
import unittest
from unittest.mock import patch

import httpx
from harness.memory.__main__ import main


class MemoryCLITests(unittest.TestCase):
    def run_cli(self, command, *, external=False, fail=False):
        seen=[]
        def respond(request):
            seen.append(request)
            if request.url.path.endswith('/auth/login'):
                return httpx.Response(200,json={'access_token':'PRIVATE_TOKEN'})
            if request.url.path.endswith('/auth/logout'):
                return httpx.Response(204)
            if fail:
                return httpx.Response(403,json={'private':'must not print'})
            return httpx.Response(200,json={'memories':[{'text':'untrusted\u001b[31m text'}]})
        client=httpx.Client(base_url='http://fixture/api/v1',transport=httpx.MockTransport(respond))
        output=StringIO()
        env={'SUPEREMPLOYEE_TOKEN':'PRIVATE_EXTERNAL'} if external else {}
        with (patch.dict(os.environ,env,clear=True),patch('harness.memory.__main__.httpx.Client',return_value=client),
              patch('harness.memory.__main__.getpass',return_value='PRIVATE_PASSWORD'),redirect_stdout(output)):
            code=main(['--email','member@example.com',*command])
        return code,seen,output.getvalue()

    def test_own_session_is_logged_out_and_terminal_control_data_is_escaped(self):
        code,seen,output=self.run_cli(['recall','project-A','policy'])
        self.assertEqual(code,0)
        self.assertEqual([request.url.path for request in seen],
                         ['/api/v1/auth/login','/api/v1/projects/project-A/memory/recall','/api/v1/auth/logout'])
        self.assertNotIn('PRIVATE',output)
        self.assertNotIn('\u001b',output)
        self.assertEqual(seen[1].headers['Authorization'],'Bearer PRIVATE_TOKEN')

    def test_external_session_is_not_logged_out_and_http_errors_do_not_print_response_body(self):
        code,seen,output=self.run_cli(['status','source-A'],external=True,fail=True)
        self.assertEqual(code,1)
        self.assertEqual(len(seen),1)
        self.assertNotIn('PRIVATE',output)
        self.assertNotIn('must not print',output)
        self.assertIn('403',output)


if __name__=='__main__':
    unittest.main()
