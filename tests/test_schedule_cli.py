"""Terminal trial uses the same API and preserves caller-provided sessions."""

from contextlib import redirect_stdout
from io import StringIO
import os
import unittest
from unittest.mock import patch

import httpx

from harness.chat_cli import ChatAPI
from harness.schedule.__main__ import main


class ScheduleCLITests(unittest.TestCase):
    def test_vote_fetches_the_immutable_review_and_uses_authenticated_http(self):
        calls=[]

        def handler(request):
            calls.append(request)
            self.assertEqual(request.headers['Authorization'],'Bearer fixture-session')
            if request.method=='GET':
                return httpx.Response(200,json={'content_digest':'a'*64})
            return httpx.Response(200,json={'status':'pending','net_votes':1})

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            api=ChatAPI('http://127.0.0.1:8000',token='fixture-session',client=client)
            with patch('harness.schedule.__main__.ChatAPI',return_value=api),redirect_stdout(StringIO()) as output:
                self.assertEqual(main(['vote','review-one','agree','--request-id','one']),0)
            self.assertIn('pending',output.getvalue())
        self.assertEqual([r.method for r in calls],['GET','POST'])
        self.assertNotIn('/auth/logout',[r.url.path for r in calls])
        self.assertIn(b'"content_digest"',calls[1].content)


if __name__=='__main__':
    unittest.main()
