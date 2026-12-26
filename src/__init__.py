"""RQ1 Visual KV-Cache Staleness & Reuse measurement package."""

# On Windows, importing pyarrow before torch avoids a known C++ DLL load-order conflict.
try:
    import pyarrow as _pa  # noqa: F401
except Exception:
    pass

from .config import ModelSpec, RQ1Config

__all__ = ["ModelSpec", "RQ1Config"]
