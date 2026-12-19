"""Field extraction module: `from extraction import extract_fields`."""

from .extractor import extract_fields   # → makes extract_fields importable directly from the package

__all__ = ["extract_fields"]            # → what "from extraction import *" exposes
