"""
GenRARE Africa — Ensembl genomic context.

Two integrations:

  1.  /variation/human/{rsid} — given an rsID, return the canonical Ensembl
      record: most-severe consequence, genomic mappings, var_class, ancestral
      allele, allele string. Used to render the "Genomic context" panel
      in the Workbench and to upgrade HGVS confidence from medium → high
      when the variation exists in Ensembl.

  2.  /vep/human/hgvs/{notation} — given an HGVS notation, validate it and
      return predicted consequences across transcripts. Used by the Workbench
      search input to provide *real* HGVS canonicalization (replacing the
      regex-only parser used today).

API: https://rest.ensembl.org
Caching: in-process LRU; Ensembl variation records are stable across releases.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache
from typing import Optional

logger = logging.getLogger("genrare.ensembl")

ENSEMBL_REST = "https://rest.ensembl.org"


def _ensembl_get(path: str, timeout: float = 5.0) -> Optional[dict]:
    """GET helper that always sets the JSON Accept header and tolerates failure."""
    try:
        req = urllib.request.Request(f"{ENSEMBL_REST}{path}", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return json.load(r)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        logger.warning("Ensembl GET %s failed: %s", path, e)
        return None


@lru_cache(maxsize=256)
def variation_lookup(rsid: str, timeout: float = 5.0) -> Optional[dict]:
    """
    Compact summary for a dbSNP rsID. Empty-keys when Ensembl doesn't
    populate them (e.g. ancestral_allele often missing for indels).
    """
    if not rsid or not rsid.lower().startswith("rs"):
        return None
    data = _ensembl_get(f"/variation/human/{rsid}", timeout=timeout)
    if not data:
        return None

    mappings = data.get("mappings") or []
    return {
        "ensembl_name": data.get("name"),
        "var_class": data.get("var_class"),
        "most_severe_consequence": data.get("most_severe_consequence"),
        "minor_allele": data.get("minor_allele"),
        "minor_allele_freq": data.get("MAF"),
        "synonyms": (data.get("synonyms") or [])[:5],
        "mappings": [
            {
                "location": m.get("location"),
                "assembly_name": m.get("assembly_name"),
                "ancestral_allele": m.get("ancestral_allele"),
                "allele_string": m.get("allele_string"),
                "strand": m.get("strand"),
            }
            for m in mappings[:3]
        ],
        "url": f"https://www.ensembl.org/Homo_sapiens/Variation/Explore?v={rsid}",
    }


@lru_cache(maxsize=256)
def vep_hgvs(hgvs_notation: str, timeout: float = 6.0) -> Optional[dict]:
    """
    Validate + annotate an HGVS notation via Ensembl VEP. Returns the most
    significant consequence record (top-1) when the notation parses, or None.

    Useful for upgrading HGVS confidence in the Workbench parser:
      - regex parse → "medium" confidence
      - Ensembl returns a transcript_consequences hit → "high" confidence
    """
    if not hgvs_notation:
        return None
    encoded = urllib.parse.quote(hgvs_notation)
    data = _ensembl_get(f"/vep/human/hgvs/{encoded}", timeout=timeout)
    if not data:
        return None

    record = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else None)
    if not record:
        return None

    txc = record.get("transcript_consequences") or []
    canonical = next((t for t in txc if t.get("canonical")), txc[0] if txc else None)

    return {
        "input": record.get("input"),
        "id": record.get("id"),
        "most_severe_consequence": record.get("most_severe_consequence"),
        "canonical_transcript": (canonical or {}).get("transcript_id"),
        "gene_symbol": (canonical or {}).get("gene_symbol"),
        "biotype": (canonical or {}).get("biotype"),
        "consequence_terms": (canonical or {}).get("consequence_terms"),
        "amino_acids": (canonical or {}).get("amino_acids"),
        "protein_start": (canonical or {}).get("protein_start"),
        "sift_prediction": (canonical or {}).get("sift_prediction"),
        "sift_score": (canonical or {}).get("sift_score"),
        "polyphen_prediction": (canonical or {}).get("polyphen_prediction"),
        "polyphen_score": (canonical or {}).get("polyphen_score"),
    }


def severity_tone(consequence: str | None) -> str:
    """
    Map Ensembl SO consequence terms to UI tone classes
    (used by the frontend severity badge).
    """
    if not consequence:
        return "unknown"
    high = {
        "transcript_ablation", "splice_acceptor_variant", "splice_donor_variant",
        "stop_gained", "frameshift_variant", "stop_lost", "start_lost",
        "transcript_amplification",
    }
    moderate = {
        "inframe_insertion", "inframe_deletion", "missense_variant",
        "protein_altering_variant",
    }
    if consequence in high:
        return "high"
    if consequence in moderate:
        return "moderate"
    return "low"
