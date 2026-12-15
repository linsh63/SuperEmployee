import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from harness.backend import create_app
from harness.qa.providers import LocalBGE, EmbeddingUnavailable


class LocalEmbeddingGPUTests(unittest.TestCase):
    def fake(self, providers):
        return SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(get_providers=lambda: providers)),
                               embed=lambda texts: (np.array([1., .5]) for text in texts))

    def test_cuda_is_selected_and_actual_provider_is_checked(self):
        with (patch.dict(os.environ, {'HARNESS_EMBEDDING_DEVICE': 'cuda'}),
              patch.object(LocalBGE, '_cuda_available', return_value=True, create=True),
              patch('fastembed.TextEmbedding', return_value=self.fake(['CUDAExecutionProvider'])) as load):
            model = LocalBGE(Path('/tmp/cache'))
            self.assertEqual(model.embed(['中文资料']), [[1., .5]])
            self.assertEqual(model.device, 'cuda')
            self.assertEqual(load.call_args.kwargs['providers'][0][0], 'CUDAExecutionProvider')
            self.assertEqual(load.call_args.kwargs['providers'][0][1]['use_tf32'], '0')

    def test_explicit_cuda_does_not_silently_run_on_cpu(self):
        with (patch.dict(os.environ, {'HARNESS_EMBEDDING_DEVICE': 'cuda'}),
              patch.object(LocalBGE, '_cuda_available', return_value=True, create=True),
              patch('fastembed.TextEmbedding', return_value=self.fake(['CPUExecutionProvider']))):
            model = LocalBGE(Path('/tmp/cache'))
            with self.assertRaises(EmbeddingUnavailable):
                model.embed(['中文资料'])
            self.assertIsNone(model._model)

    def test_unavailable_cuda_fails_before_loading_model(self):
        with (patch.dict(os.environ, {'HARNESS_EMBEDDING_DEVICE': 'cuda'}),
              patch.object(LocalBGE, '_cuda_available', return_value=False, create=True),
              patch('fastembed.TextEmbedding') as load):
            with self.assertRaises(EmbeddingUnavailable):
                LocalBGE(Path('/tmp/cache')).embed(['资料'])
            load.assert_not_called()

    def test_default_cpu_and_auto_fallback_remain_explicit(self):
        with (patch.dict(os.environ, {'HARNESS_EMBEDDING_DEVICE': 'auto'}),
              patch.object(LocalBGE, '_cuda_available', return_value=False, create=True),
              patch('fastembed.TextEmbedding', return_value=self.fake(['CPUExecutionProvider'])) as load):
            model = LocalBGE(Path('/tmp/cache'))
            model.embed(['资料'])
            self.assertEqual(model.device, 'cpu')
            self.assertEqual(load.call_args.kwargs['providers'], ['CPUExecutionProvider'])
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(LocalBGE(Path('/tmp/cache')).requested_device, 'cpu')

    def test_device_change_keeps_the_same_model_space_identity(self):
        with patch.dict(os.environ, {'HARNESS_EMBEDDING_DEVICE': 'cpu'}):
            a = LocalBGE(Path('/tmp/cache'))
        with patch.dict(os.environ, {'HARNESS_EMBEDDING_DEVICE': 'cuda'}):
            b = LocalBGE(Path('/tmp/cache'))
        self.assertEqual(a.name, b.name)

    def test_invalid_device_is_rejected(self):
        with patch.dict(os.environ, {'HARNESS_EMBEDDING_DEVICE': 'cdua'}):
            with self.assertRaises(ValueError):
                LocalBGE(Path('/tmp/cache'))


if __name__ == '__main__':
    unittest.main()
