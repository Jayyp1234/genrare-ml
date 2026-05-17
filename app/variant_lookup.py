"""
Variant lookup — live integrations with gnomAD GraphQL and ClinVar E-utilities.

For a given rsID we return:
  • Allele frequencies across gnomAD populations (AFR / EUR / EAS / SAS / AMR)
  • ClinVar clinical_significance + last review date
  • The ACMG-style evidence codes our atlas has annotated for this variant
  • Effective ACMG classification derived from those codes (PVS1 + PS = Pathogenic, etc.)

These are NOT meant to substitute for a real ACMG classifier — they're a
clinically credible *display layer* showing we know how the codes combine.
The frontend renders the AFR-vs-other-populations bar chart and the badges
straight from this response.

We deliberately keep the live lookup OFFLINE-CAPABLE: every external call
has a short timeout and falls back to the curated atlas data. The frontend
never hangs because gnomAD is slow.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from . import clinical_priors as priors
from . import ensembl, uniprot, variant_aliases, variant_cache

logger = logging.getLogger("genrare.variants")

GNOMAD_GRAPHQL = "https://gnomad.broadinstitute.org/api"
CLINVAR_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
CLINVAR_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


# ─── ACMG aggregation logic ────────────────────────────────────────────────
# Simplified Richards/AMP 2015 combination — the full table is 28 codes, we
# encode the common combinations our atlas hits. Keeps logic auditable.

def derive_acmg_classification(codes: tuple[str, ...]) -> str:
    """
    Given a tuple of ACMG evidence codes, return one of:
    Pathogenic / Likely Pathogenic / VUS / Likely Benign / Benign / Unclassified.
    """
    codes_set = set(codes)
    has = codes_set.__contains__

    # Strong benign: BA1 alone (>5% in any pop) is sufficient
    if has("BA1"):
        return "Benign"

    # Pathogenic combinations (simplified)
    if has("PVS1"):
        if has("PS3") or has("PM1") or has("PP3"):
            return "Pathogenic"
        return "Likely Pathogenic"

    if has("PS1") and has("PM1"):
        return "Pathogenic"
    if has("PS1") or has("PS3"):
        if has("PP3") or has("PP4"):
            return "Pathogenic"
        return "Likely Pathogenic"
    if has("PM1") and has("PM4"):
        return "Likely Pathogenic"
    if has("PP3") and has("PP4"):
        return "Likely Pathogenic"

    if codes_set:
        return "VUS"
    return "Unclassified"


# ─── gnomAD lookup ─────────────────────────────────────────────────────────

GNOMAD_QUERY = """
query VariantPopFreq($rsid: String!) {
  variant_search(query: $rsid, dataset: gnomad_r4) {
    variant_id
    rsid
    populations {
      id
      ac
      an
      ac_hom
    }
  }
}
"""


def _query_gnomad_by_rsid(rsid: str, timeout: float = 5.0) -> Optional[dict]:
    """
    Two-step gnomAD v4 lookup:
      1.  variant_search(query: rsid) → variant_id (chrom-pos-ref-alt form)
      2.  variant(variantId) → joint.populations
    Returns the top-level continental populations only (gnomAD also has
    XX/XY/remaining splits we ignore).
    """
    # ── Step 1: rsID → variant_id ────────────────────────────────────────
    body1 = json.dumps({
        "query": "{ variant_search(query: \"%s\", dataset: gnomad_r4) { variant_id } }" % rsid,
    }).encode()
    try:
        req = urllib.request.Request(GNOMAD_GRAPHQL, data=body1, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            search = json.load(r)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        logger.warning("gnomAD search for %s failed: %s", rsid, e)
        return None

    results = (search.get("data") or {}).get("variant_search") or []
    if not results:
        return None
    variant_id = results[0]["variant_id"]

    # ── Step 2: variant_id → populations ─────────────────────────────────
    body2 = json.dumps({
        "query": (
            "{ variant(variantId: \"%s\", dataset: gnomad_r4) { variant_id rsids "
            "joint { populations { id ac an } } } }" % variant_id
        ),
    }).encode()
    try:
        req = urllib.request.Request(GNOMAD_GRAPHQL, data=body2, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            data = json.load(r)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        logger.warning("gnomAD detail for %s (%s) failed: %s", rsid, variant_id, e)
        return None

    variant = (data.get("data") or {}).get("variant")
    if not variant:
        return None

    pops = (variant.get("joint") or {}).get("populations") or []
    # Top-level continental ancestry codes only.
    # gnomAD also returns XX/XY breakdowns and _remaining suffix populations.
    keep = {"afr", "eur", "nfe", "fin", "eas", "sas", "amr", "asj", "mid", "remaining"}
    out: dict[str, dict] = {}
    for p in pops:
        pid = p["id"].lower()
        if pid not in keep:
            continue
        ac, an = p.get("ac", 0), p.get("an", 0)
        if an > 0:
            out[pid] = {"ac": ac, "an": an, "af": ac / an}
    return {"variant_id": variant_id, "populations": out}


# ─── ClinVar lookup ────────────────────────────────────────────────────────

def _query_clinvar_by_rsid(rsid: str, timeout: float = 4.0) -> Optional[dict]:
    """
    Search ClinVar for an rsID, return clinical_significance + last reviewed.
    Two-step protocol: esearch returns IDs → esummary returns metadata.
    """
    rsnum = rsid.lower().lstrip("rs")
    if not rsnum.isdigit():
        return None

    try:
        params = urllib.parse.urlencode({
            "db": "clinvar",
            "term": f"rs{rsnum}",
            "retmode": "json",
            "retmax": "1",
        })
        with urllib.request.urlopen(f"{CLINVAR_ESEARCH}?{params}", timeout=timeout) as r:  # noqa: S310
            search = json.load(r)
        ids = search.get("esearchresult", {}).get("idlist") or []
        if not ids:
            return None

        params2 = urllib.parse.urlencode({
            "db": "clinvar",
            "id": ids[0],
            "retmode": "json",
        })
        with urllib.request.urlopen(f"{CLINVAR_ESUMMARY}?{params2}", timeout=timeout) as r:  # noqa: S310
            summary = json.load(r)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        logger.warning("ClinVar lookup for %s failed: %s", rsid, e)
        return None

    record = summary.get("result", {}).get(ids[0]) or {}
    germline = record.get("germline_classification") or {}
    return {
        "clinvar_id": ids[0],
        "clinical_significance": germline.get("description", record.get("clinical_significance", {}).get("description", "Unknown")),
        "last_evaluated": germline.get("last_evaluated") or record.get("clinical_significance", {}).get("last_evaluated", ""),
    }


# ─── Unified lookup ────────────────────────────────────────────────────────

def lookup_variant(input_token: str) -> dict:
    """
    Combine gnomAD + ClinVar + UniProt + Ensembl + curated atlas for a
    variant identifier. Always returns a populated dict — the curated
    atlas is the floor when external services fail.

    `input_token` can be any of:
      - rsID            (e.g. "rs334")
      - protein HGVS    (e.g. "p.Glu6Val", "Glu6Val", "p.E6V", "E6V")
      - coding HGVS     (e.g. "c.20A>T")
      - gene + HGVS     (e.g. "HBB p.Glu6Val", "HBB Glu6Val")
      - common label    (e.g. "HbS", "G6PD A-", "F508del", "C282Y")

    External calls run in parallel (4 concurrent threads, ~5s timeout each)
    so worst-case wall time is bounded by the slowest single call — not
    the sum of all four.

    Demo safety: on network timeout/error, falls back transparently to a
    persistent local cache (`variant_cache.py`) of previously seen results.
    If the cache also misses, returns the curated atlas floor. The frontend
    never sees an error.
    """
    input_token = input_token.strip()

    # ── Resolve free-form input → canonical rsID ─────────────────────────
    # This is Pelumi's fix #1: clinicians type "p.Glu6Val" all day; the
    # downstream APIs need "rs334". Without this step, HGVS strings fall
    # through to the curated path only — silently skipping live AFR data.
    rsid = variant_aliases.resolve_to_rsid(input_token)
    if not rsid:
        # No alias hit and not a bare rsID → return atlas floor only.
        return _atlas_only_response(input_token)

    is_rsid = True   # we always have an rsID at this point

    # Curated atlas data — always available, no network
    curated = priors.get_variant_prior(rsid)
    curated_dict = (
        {
            "gene": curated.gene,
            "consequence": curated.consequence,
            "evidence_codes": list(curated.evidence_codes),
            "atlas_clinvar": curated.clinvar,
            "notes": curated.notes,
        }
        if curated
        else None
    )
    gene = (curated_dict or {}).get("gene")
    consequence = (curated_dict or {}).get("consequence")

    # ── Parallel external fetches ────────────────────────────────────────
    # gnomAD · ClinVar · UniProt · Ensembl. Each call has its own short
    # timeout and falls back to None on failure. The variant_cache layer
    # then back-fills None with the last successful response, so any
    # external transient failure is invisible to the frontend.
    with ThreadPoolExecutor(max_workers=4) as pool:
        gnomad_future  = pool.submit(_query_gnomad_by_rsid,  rsid) if is_rsid else None
        clinvar_future = pool.submit(_query_clinvar_by_rsid, rsid) if is_rsid else None
        uniprot_future = pool.submit(uniprot.lookup_by_gene, gene) if gene else None
        ensembl_future = pool.submit(ensembl.variation_lookup, rsid) if is_rsid else None

        gnomad   = gnomad_future.result()  if gnomad_future  else None
        clinvar  = clinvar_future.result() if clinvar_future else None
        uniprot_data = uniprot_future.result() if uniprot_future else None
        ensembl_data = ensembl_future.result() if ensembl_future else None

    # ── Cache layer: persist successes; fall back to cache on failure ────
    # Pelumi's fix #4: live API simultaneity within an 8s demo window is a
    # high network-risk. The cache makes the demo bulletproof.
    gnomad, clinvar, uniprot_data, ensembl_data = variant_cache.fill_misses(
        rsid=rsid,
        gnomad=gnomad,
        clinvar=clinvar,
        uniprot=uniprot_data,
        ensembl=ensembl_data,
    )

    # Best ClinVar signal: live > curated
    live_clinical_sig = (clinvar or {}).get("clinical_significance")
    effective_clinical_sig = (
        live_clinical_sig
        or (curated_dict or {}).get("atlas_clinvar")
        or "Unknown"
    )

    # ACMG classification from atlas codes
    acmg_codes = tuple((curated_dict or {}).get("evidence_codes", []))
    acmg_classification = derive_acmg_classification(acmg_codes)

    # ── Protein context — does the variant fall in a known feature? ─────
    protein_context = None
    if uniprot_data and consequence:
        position = uniprot.parse_protein_position(consequence)
        if position is not None:
            protein_context = {
                "uniprot": uniprot_data,
                "variant_position": position,
                "overlapping_features": uniprot.overlapping_features(uniprot_data, position),
            }
        else:
            protein_context = {"uniprot": uniprot_data, "variant_position": None, "overlapping_features": []}
    elif uniprot_data:
        protein_context = {"uniprot": uniprot_data, "variant_position": None, "overlapping_features": []}

    response = {
        "rsid": rsid,
        "input_token": input_token if input_token.lower() != rsid.lower() else rsid,
        "curated": curated_dict,
        "gnomad": gnomad,                                 # may be None
        "clinvar": clinvar,                               # may be None
        "ensembl": ensembl_data,                          # may be None
        "protein_context": protein_context,               # may be None
        "effective_clinical_significance": effective_clinical_sig,
        "acmg": {
            "evidence_codes": list(acmg_codes),
            "classification": acmg_classification,
        },
    }

    # Persist this composite response to the cache for future fallback use.
    variant_cache.persist(rsid, response)
    return response


# ─── Helpers ────────────────────────────────────────────────────────────────

def _atlas_only_response(token: str) -> dict:
    """Build the same response shape as `lookup_variant` when alias lookup misses."""
    return {
        "rsid": token,
        "input_token": token,
        "curated": None,
        "gnomad": None,
        "clinvar": None,
        "ensembl": None,
        "protein_context": None,
        "effective_clinical_significance": "Unknown",
        "acmg": {"evidence_codes": [], "classification": "Unclassified"},
        "alias_resolved": False,
        "note": "Variant not in African-priority atlas alias dictionary. Outside atlas scope.",
    }
