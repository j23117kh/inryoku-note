"""Request-exact embedding cache in participant memory only."""

import hashlib
import json

import numpy as np


_SCHEMA_VERSION = 1


def request_key(*, text, model, dim, style, task_type, use_task_type):
    """A digest of the exact request, including styles and task-type mode.

    Caller passes build_request()'s final text (including any formatted title).
    Deliberately keeps legacy and documented embeddings separate even when
    the resulting text happens to be identical.
    """
    payload = {
        "cache_schema": _SCHEMA_VERSION,
        "model": str(model),
        "dim": int(dim),
        "style": str(style),
        "final_text": str(text),
        "task_type": str(task_type) if use_task_type else None,
        "use_task_type": bool(use_task_type),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


from src.study_memory import current_session


def read(key, dim):
    value = current_session().vectors.get(key)
    if value is not None and len(value) == dim:
        return value.copy()
    return None


def write(key, vector, dim):
    value = np.asarray(vector, dtype=np.float64)
    if value.ndim != 1 or len(value) != dim or not np.isfinite(value).all():
        return False
    cache = current_session().vectors
    if len(cache) >= 128:
        cache.pop(next(iter(cache)))
    cache[key] = value.copy()
    return True
