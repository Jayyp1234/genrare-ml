"""
GenRARE Africa — UniProt protein context.

For a given gene symbol, fetches the canonical reviewed UniProt entry and
extracts the structured biology a clinician needs to interpret a variant:

  • Accession + protein name + length
  • Domain layout (start, end, description)
  • Binding sites (e.g. heme-binding for HBB)
  • Active sites (catalytic residues for enzymes)
  • Post-translational modification sites

When a variant position is supplied, we additionally compute which
features overlap that position — answering the clinician's actual question:
"is this variant in a functional domain?"

API: https://rest.uniprot.org/uniprotkb/search
Caching: small in-process LRU since gene → UniProt is a stable mapping.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache
from typing import Optional

logger = logging.getLogger("genrare.uniprot")

UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"

# Fields we ask for. Restricting the response keeps payloads under 5kb per gene.
_FIELDS = ",".join([
    "accession",
    "id",
    "protein_name",
    "length",
    "ft_domain",
    "ft_region",
    "ft_binding",
    "ft_act_site",
    "ft_mod_res",
    "cc_function",
])


@lru_cache(maxsize=128)
def lookup_by_gene(gene: str, timeout: float = 5.0) -> Optional[dict]:
    """
    Return a compact UniProt summary for a human gene symbol.

    Output shape (all keys optional):
      {
        "accession": "P68871",
        "id":        "HBB_HUMAN",
        "name":      "Hemoglobin subunit beta",
        "length":    147,
        "function":  "Involved in oxygen transport ...",
        "domains":     [{"start": 3, "end": 147, "description": "Globin"}],
        "binding_sites": [{"start": 2, "end": 2, "description": "heme"}, ...],
        "active_sites":  [...],
        "modifications": [{"start": 8, "end": 8, "description": "N6-acetyl-lysine"}],
        "url":       "https://www.uniprot.org/uniprotkb/P68871/entry"
      }
    """
    if not gene or not gene.strip():
        return None
    g = gene.strip().split("/")[0].split(" ")[0]  # tolerate "HBB / HBA1" style

    params = urllib.parse.urlencode({
        "query": f"gene_exact:{g} AND organism_id:9606 AND reviewed:true",
        "fields": _FIELDS,
        "format": "json",
        "size": "1",
    })
    try:
        with urllib.request.urlopen(f"{UNIPROT_SEARCH}?{params}", timeout=timeout) as r:  # noqa: S310
            data = json.load(r)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        logger.warning("UniProt lookup for %s failed: %s", g, e)
        return None

    results = data.get("results") or []
    if not results:
        return None

    entry = results[0]
    accession = entry.get("primaryAccession")
    if not accession:
        return None

    # ── Protein name (deeply nested in UniProt's schema) ──
    name = (
        entry.get("proteinDescription", {})
        .get("recommendedName", {})
        .get("fullName", {})
        .get("value", "")
    )

    seq = entry.get("sequence") or {}
    length = seq.get("length")

    # ── Function comment (free text) ──
    function = ""
    for c in entry.get("comments", []):
        if c.get("commentType") == "FUNCTION":
            texts = c.get("texts") or []
            if texts:
                function = texts[0].get("value", "")[:400]
                break

    # ── Features: bin by type ──
    domains: list[dict] = []
    binding_sites: list[dict] = []
    active_sites: list[dict] = []
    modifications: list[dict] = []

    for f in entry.get("features") or []:
        ftype = f.get("type", "")
        loc = f.get("location") or {}
        start = (loc.get("start") or {}).get("value")
        end = (loc.get("end") or {}).get("value")
        desc = f.get("description") or ""
        if start is None or end is None:
            continue
        feat = {"start": start, "end": end, "description": desc}

        if ftype in ("Domain", "Region"):
            domains.append(feat)
        elif ftype == "Binding site":
            binding_sites.append(feat)
        elif ftype == "Active site":
            active_sites.append(feat)
        elif ftype == "Modified residue":
            modifications.append(feat)

    return {
        "accession": accession,
        "id": entry.get("uniProtkbId"),
        "name": name,
        "length": length,
        "function": function,
        "domains": domains[:8],
        "binding_sites": binding_sites[:10],
        "active_sites": active_sites[:6],
        "modifications": modifications[:6],
        "url": f"https://www.uniprot.org/uniprotkb/{accession}/entry",
    }


def overlapping_features(uniprot: dict, position: int) -> list[dict]:
    """
    Given a UniProt summary and a residue position, return every feature
    (domain / binding site / active site / modification) that contains the
    position. Empty list if the variant falls outside annotated regions.
    """
    if not uniprot or not isinstance(position, int) or position < 1:
        return []
    out: list[dict] = []
    for kind in ("domains", "binding_sites", "active_sites", "modifications"):
        for f in uniprot.get(kind) or []:
            if f["start"] <= position <= f["end"]:
                out.append({
                    **f,
                    "kind": kind.rstrip("s") if kind != "modifications" else "modification",
                })
    return out


def parse_protein_position(consequence: str) -> Optional[int]:
    """
    Extract the residue position from a protein-level HGVS-like string.
    Handles: 'p.Glu6Val', 'Glu6Val', 'p.E6V'. Returns None on no match.
    """
    if not consequence:
        return None
    import re
    m = re.search(r"\b(?:p\.)?[A-Z][a-z]{2}(\d+)[A-Z][a-z]{2}\b", consequence)
    if m:
        return int(m.group(1))
    m = re.search(r"\bp\.[A-Z](\d+)[A-Z*]\b", consequence)
    if m:
        return int(m.group(1))
    return None
