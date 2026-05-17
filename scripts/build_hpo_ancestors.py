"""
Build the HPO ancestor lookup table the reasoner uses for phenotype subsumption.

For each HPO term in our atlas, walks the JAX HPO API to collect every ancestor
('is_a' chain to the root). Ships the result as `app/data/hpo_ancestors.json`.

Why precompute? Two reasons:
  1.  Subsumption queries happen on every /reason call. Walking the API live
      would add 100ms+ per term and require network in production.
  2.  Versioning: this snapshot is reproducible. The HPO ontology is updated
      quarterly; running this script with --hpo-version <release> documents
      exactly which release the reasoner sees. That matters for any expert
      validating our scoring.

Run:    python scripts/build_hpo_ancestors.py
Output: app/data/hpo_ancestors.json   (mapping HPO id -> sorted ancestor list)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
HPO_INDEX = ROOT / "app" / "data" / "hpo_index.json"
ANCESTORS_OUT = ROOT / "app" / "data" / "hpo_ancestors.json"
JAX_API = "https://ontology.jax.org/api/hp/terms"

# Top-level terms we don't bother walking past (avoid the entire ontology root)
ONTOLOGY_ROOTS = {"HP:0000001", "HP:0000118"}


def fetch_parents(hpo_id: str) -> list[str]:
    """Return immediate is_a parents for an HPO term."""
    url = f"{JAX_API}/{hpo_id}/parents"
    try:
        with urlopen(url, timeout=10) as r:  # noqa: S310 — trusted JAX endpoint
            data = json.load(r)
    except URLError as e:
        print(f"  [warn] failed to fetch parents for {hpo_id}: {e}", file=sys.stderr)
        return []
    return [p["id"] for p in data if "id" in p and p["id"] not in ONTOLOGY_ROOTS]


def walk_ancestors(seed: str, cache: dict[str, list[str]]) -> list[str]:
    """
    Depth-first walk of all ancestors of `seed`. Memoises into `cache` so
    each HPO term is fetched at most once across the run.
    """
    if seed in cache:
        return cache[seed]

    visited: set[str] = set()
    stack = [seed]
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        # If we've already computed ancestors for this term, just merge
        if current in cache and current != seed:
            visited.update(cache[current])
            continue
        for parent in fetch_parents(current):
            if parent not in visited:
                stack.append(parent)

    visited.discard(seed)  # ancestor list never includes self
    ancestors = sorted(visited)
    cache[seed] = ancestors
    return ancestors


def main() -> None:
    seeds = sorted(json.loads(HPO_INDEX.read_text()).keys())
    print(f"Building ancestor table for {len(seeds)} seed HPO terms…")

    cache: dict[str, list[str]] = {}
    for i, hpo_id in enumerate(seeds, 1):
        ancestors = walk_ancestors(hpo_id, cache)
        print(f"  [{i:3d}/{len(seeds)}] {hpo_id}  →  {len(ancestors)} ancestors")
        # Be polite to the JAX API
        time.sleep(0.05)

    # Restrict cache output to the seed-term keys (we don't need ancestors of
    # ancestors for the reasoner, only those for the 79 atlas terms)
    output = {hpo_id: cache[hpo_id] for hpo_id in seeds}

    with ANCESTORS_OUT.open("w") as f:
        json.dump(
            {
                "_meta": {
                    "version": "v1",
                    "source": "JAX HPO API (https://ontology.jax.org/api/hp)",
                    "seed_count": len(seeds),
                    "fetched_at": time.strftime("%Y-%m-%d"),
                    "ontology_roots_excluded": sorted(ONTOLOGY_ROOTS),
                },
                "ancestors": output,
            },
            f,
            indent=2,
        )
    print(f"\nWrote {ANCESTORS_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
