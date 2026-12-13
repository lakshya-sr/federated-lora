"""Select the prepared Hugging Face cache without overriding user settings."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fedlora.local_cache import CACHE_VARIABLES, use_prepared_hf_cache


class PreparedCacheTests(unittest.TestCase):
    def test_selects_the_repository_cache_when_no_cache_is_configured(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "outputs" / "hf-cache"
            (cache / "hub").mkdir(parents=True)
            environment = {name: value for name, value in os.environ.items() if name not in CACHE_VARIABLES}
            with patch.dict(os.environ, environment, clear=True):
                selected = use_prepared_hf_cache(root)
                self.assertEqual(selected, cache.resolve())
                self.assertEqual(os.environ["HF_HOME"], str(cache.resolve()))

    def test_leaves_a_configured_cache_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "outputs" / "hf-cache" / "hub").mkdir(parents=True)
            with patch.dict(os.environ, {"HF_HOME": "/custom/cache"}, clear=False):
                self.assertIsNone(use_prepared_hf_cache(root))
                self.assertEqual(os.environ["HF_HOME"], "/custom/cache")

    def test_leaves_the_default_when_the_prepared_cache_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            environment = {name: value for name, value in os.environ.items() if name not in CACHE_VARIABLES}
            with patch.dict(os.environ, environment, clear=True):
                self.assertIsNone(use_prepared_hf_cache(root))
                self.assertNotIn("HF_HOME", os.environ)


if __name__ == "__main__":
    unittest.main()
