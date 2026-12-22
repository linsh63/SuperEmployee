"""Small real SQLite run protects the scale harness without remote models."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from evaluation.retrieval_components.k2_scale_benchmark import run_case,document
from harness.qa.chunking import chunk_document

class K2ScaleBenchmarkTests(unittest.TestCase):
    def test_small_fixture_runs_real_stack_and_permission_guards(self):
        self.assertEqual(len(chunk_document(document(1,7),filename='bulk.md')),7)
        with TemporaryDirectory() as tmp:
            r=run_case(Path(tmp)/'scale',documents=80,entities=12,rules=5,samples=3,baseline=False)
            self.assertEqual(r['paid_llm_calls'],0)
            self.assertEqual(r['seed']['counts']['documents'],80)
            self.assertEqual(r['seed']['counts']['chunks'],560)
            self.assertEqual(r['seed']['counts']['entities'],12)
            self.assertEqual(r['seed']['counts']['rules'],5)
            self.assertEqual(r['optimized']['governance_1']['samples'],3)
            self.assertTrue(r['all_safety_passed'],r['checks'])

if __name__=='__main__':unittest.main()
