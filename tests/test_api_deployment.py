"""API deployment must work without loading local model runtimes or weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


class APIDeploymentTests(unittest.TestCase):
    def test_fresh_process_indexes_and_reranks_without_local_model_imports(self):
        source = textwrap.dedent('''
            import sys, tempfile, json, os
            from pathlib import Path
            import importlib.abc
            class NoLocalModels(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in {'fastembed', 'onnxruntime', 'torch', 'transformers', 'tokenizers', 'huggingface_hub'}:
                        raise AssertionError('Local model dependency accessed: ' + fullname)
            sys.meta_path.insert(0, NoLocalModels())
            import httpx
            from fastapi.testclient import TestClient
            from harness.backend import create_app
            from harness.qa.siliconflow import SiliconFlowEmbedding, SiliconFlowReranker
            from harness.qa.retrieval import SQLiteRetriever
            def handle(request):
                data = json.loads(request.content)
                if request.url.path.endswith('/embeddings'):
                    return httpx.Response(200, json={'data': [
                        {'index': i, 'embedding': [1., .2]} for i in range(len(data['input']))]})
                return httpx.Response(200, json={'results': [
                    {'index': i, 'relevance_score': .9} for i in range(len(data['documents']))]})
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with SiliconFlowEmbedding('fake', expected_dimensions=2, transport=httpx.MockTransport(handle)) as embedder, \
                     SiliconFlowReranker('fake', transport=httpx.MockTransport(handle)) as reranker:
                    app = create_app(root, embedder=embedder)
                    app.state.qa.retriever.reranker.close()
                    app.state.qa.retriever.reranker = reranker
                    with TestClient(app):
                        store = app.state.store
                        owner = store.bootstrap_admin('owner@example.com', 'testing-password')
                        project = store.create_project(owner, '测试项目')['id']
                        store.queue_import(owner, project, 'rules.md', '新增返回201，删除返回204。', [], 'project', 'test')
                        while store.process_next(): pass
                        retriever = app.state.qa.retriever
                        while retriever.index_next(): pass
                        evidence, trace = retriever.search(owner, [project], '新增和删除的状态码')
                        assert evidence and trace['reranked'] and not trace['degraded'], trace
                        assert not (root/'models').exists()
            print('API deployment: no local model imports, no weights, authorized indexing and reranking succeeded')
        ''')
        env = {**os.environ, 'HARNESS_EMBEDDING_PROVIDER': 'siliconflow',
               'HARNESS_RERANK_PROVIDER': 'siliconflow', 'SILICONFLOW_API_KEY': 'fake',
               'SILICONFLOW_MIN_INTERVAL_SECONDS': '0', 'CUDA_VISIBLE_DEVICES': ''}
        env.pop('HARNESS_EMBEDDING_CACHE', None)
        env.pop('HARNESS_RERANK_CACHE', None)
        result = subprocess.run([sys.executable, '-B', '-c', source], env=env,
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('no local model imports', result.stdout)


if __name__ == '__main__':
    unittest.main()
