import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from server_model import DEFAULT_VLM, check_config, model_source
from server_planner import merge_cache


class ModelSourceTests(unittest.TestCase):
    @patch.dict(os.environ, {"HF_TOKEN": "invalid-test-token"}, clear=True)
    def test_public_default_does_not_use_ambient_token(self):
        self.assertEqual(model_source(), (DEFAULT_VLM, "main", False))

    @patch.dict(os.environ, {"VLM_PATH": "example/private", "VLM_HF_AUTH": "1"}, clear=True)
    def test_auth_requires_opt_in(self):
        self.assertEqual(model_source(), ("example/private", "main", True))

    def test_local_model_needs_a_config(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"VLM_PATH": tmp}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "missing config.json"):
                check_config()
            config = Path(tmp) / "config.json"
            config.write_text("{}")
            self.assertEqual(check_config(), config)

    def test_feature_cache_preserves_instruction_order(self):
        with TemporaryDirectory() as tmp:
            a, b, out = (Path(tmp) / f"{name}.npz" for name in ("a", "b", "out"))
            np.savez(a, row=[0], x=[[1., 2.]], y=[[1, 0, 1]])
            np.savez(b, row=[1, 2], x=[[3., 4.], [5., 6.]], y=[[0, 1, 0], [1, 1, 0]])
            merge_cache(out, (a, b), 3)
            with np.load(out) as cache:
                np.testing.assert_array_equal(cache["x"], [[1., 2.], [3., 4.], [5., 6.]])
                np.testing.assert_array_equal(cache["y"], [[1, 0, 1], [0, 1, 0], [1, 1, 0]])
            with self.assertRaisesRegex(RuntimeError, "original instruction order"):
                merge_cache(out, (b, a), 3)
