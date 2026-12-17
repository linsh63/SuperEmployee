"""Standalone clients must not import the HTTP app while loading model providers."""
from pathlib import Path
import subprocess
import sys
import unittest


class BackendImportTests(unittest.TestCase):
    def test_model_provider_import_can_precede_http_application_import(self):
        code='''from harness.qa.providers import configured_model
from harness.backend import create_app
from harness.backend.api import create_app as direct
assert callable(configured_model) and create_app is direct
'''
        result=subprocess.run([sys.executable,'-B','-c',code],cwd=Path(__file__).resolve().parents[1],
            capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_app_factory_keeps_the_existing_public_export(self):
        code='''from harness.backend import create_app
from harness.backend.api import create_app as direct
assert create_app is direct
import harness.backend
assert not hasattr(harness.backend,"unknown_factory")
'''
        result=subprocess.run([sys.executable,'-B','-c',code],cwd=Path(__file__).resolve().parents[1],
            capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
