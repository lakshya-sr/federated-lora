"""Point model loading at the repository's prepared Hugging Face cache."""

import os
from pathlib import Path

# Any of these may already select a cache; do not override a user's choice.
CACHE_VARIABLES = ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE")


def use_prepared_hf_cache(root: Path | None = None) -> Path | None:
    """Use ``outputs/hf-cache`` when no Hugging Face cache is configured.

    The project keeps downloaded weights and tokenizers in ``outputs/hf-cache``
    so offline runs do not depend on the home directory. This returns the
    selected cache, or ``None`` when an existing setting or a missing cache
    leaves the library defaults in place.
    """
    if any(os.environ.get(name) for name in CACHE_VARIABLES):
        return None
    cache = ((root or Path.cwd()) / "outputs" / "hf-cache").resolve()
    if not (cache / "hub").is_dir():
        return None
    os.environ["HF_HOME"] = str(cache)
    return cache
