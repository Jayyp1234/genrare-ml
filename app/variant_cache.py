"""
Local genomic-metrics cache for the 38 core atlas variants.

Pelumi's fix #4: live parallel queries to gnomAD / ClinVar / UniProt /
Ensembl within an 8-second demo window are a high network-risk. If any
of the four times out or 5xx's, the frontend either freezes or shows
partial data — terrible for a hackathon demo.

This module gives `variant_lookup.py` a deterministic offline floor:

  1. Successful live responses are persisted to `app/data/variant_cache.json`
     (one record per rsID, with per-source success/failure metadata).
  2. On subsequent calls where a live source returns None, the cache
     back-fills it. The frontend sees a complete response.
  3. The cache is repo-shipped, so the demo always has *some* data even
     on first boot before any live calls have happened.

The cache is intentionally simple JSON (not SQLite). At 38 variants × 4
sources × ~1 KB per response, the whole file is ~150 KB — fits in memory
and survives container restarts via the Railway persistent volume.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("genrare.variant_cache")

# Cache file lives in the same data dir as the model — already on the
# Railway persistent volume mount.
_CACHE_PATH = Path(__file__).parent / "data" / "variant_cache.json"

# In-process lock prevents partial writes when the FastAPI worker pool
# processes concurrent requests for the same rsID.
_LOCK = threading.Lock()

# In-memory mirror of the on-disk file. Loaded lazily on first access.
_CACHE: dict[str, dict[str, Any]] | None = None


def _load() -> dict[str, dict[str, Any]]:
    """Lazy load. Returns empty dict on fresh deploy."""
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    if _CACHE_PATH.exists():
        try:
            _CACHE = json.loads(_CACHE_PATH.read_text())
            logger.info("Loaded variant cache: %d entries from %s", len(_CACHE), _CACHE_PATH)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Cache file unreadable, starting empty: %s", e)
            _CACHE = {}
    else:
        _CACHE = {}
    return _CACHE


def _save() -> None:
    """Persist current cache to disk. Called after every successful enrichment."""
    if _CACHE is None:
        return
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(_CACHE, indent=2, default=str))
        os.replace(tmp, _CACHE_PATH)  # atomic on POSIX
    except OSError as e:
        # Cache is best-effort — never fail a request because we couldn't persist.
        logger.warning("Failed to persist variant cache: %s", e)


# ─── Public API ─────────────────────────────────────────────────────────────

def fill_misses(
    rsid: str,
    gnomad: Optional[dict] = None,
    clinvar: Optional[dict] = None,
    uniprot: Optional[dict] = None,
    ensembl: Optional[dict] = None,
) -> tuple[Optional[dict], Optional[dict], Optional[dict], Optional[dict]]:
    """
    For each None argument, return the last cached value (if any).
    For each non-None argument, return as-is AND update the cache.

    This is the "graceful degradation" layer: live data is preferred, but a
    transient failure on any single source is invisible to the frontend.

    Demo guarantee: even if ALL FOUR live sources fail simultaneously, the
    response still contains atlas-grade data for any rsID we've ever seen.
    """
    rsid_key = rsid.lower()

    with _LOCK:
        cache = _load()
        existing = cache.get(rsid_key, {})

        # Build the result tuple
        result_gnomad  = gnomad  or existing.get("gnomad")
        result_clinvar = clinvar or existing.get("clinvar")
        result_uniprot = uniprot or existing.get("uniprot")
        result_ensembl = ensembl or existing.get("ensembl")

        # Update cache with any new successful responses
        dirty = False
        if gnomad is not None:
            existing["gnomad"] = gnomad
            dirty = True
        if clinvar is not None:
            existing["clinvar"] = clinvar
            dirty = True
        if uniprot is not None:
            existing["uniprot"] = uniprot
            dirty = True
        if ensembl is not None:
            existing["ensembl"] = ensembl
            dirty = True

        if dirty:
            cache[rsid_key] = existing
            _save()

        return result_gnomad, result_clinvar, result_uniprot, result_ensembl


def persist(rsid: str, full_response: dict) -> None:
    """
    Store the full composite response (after acmg + protein_context have
    been computed). Used as a second-tier fallback for fully-offline mode.
    """
    rsid_key = rsid.lower()
    with _LOCK:
        cache = _load()
        cache.setdefault(rsid_key, {})["_composite"] = full_response
        _save()


def cached_composite(rsid: str) -> Optional[dict]:
    """Last successful composite response for this rsID, if any."""
    return _load().get(rsid.lower(), {}).get("_composite")


def warm_from_disk() -> int:
    """Force-load the cache from disk and return entry count."""
    return len(_load())


def stats() -> dict:
    """Diagnostics for the /health endpoint."""
    c = _load()
    return {
        "total_rsids":         len(c),
        "with_gnomad":         sum(1 for v in c.values() if v.get("gnomad")),
        "with_clinvar":        sum(1 for v in c.values() if v.get("clinvar")),
        "with_uniprot":        sum(1 for v in c.values() if v.get("uniprot")),
        "with_ensembl":        sum(1 for v in c.values() if v.get("ensembl")),
        "with_composite":      sum(1 for v in c.values() if v.get("_composite")),
        "cache_path":          str(_CACHE_PATH),
    }
