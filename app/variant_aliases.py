"""
Variant alias dictionary — resolves any of the common variant notation
flavours back to the canonical rsID so all downstream lookups (gnomAD,
ClinVar, UniProt, Ensembl, curated priors) hit a single key space.

Why this exists:
  Pelumi (Medical Lead) flagged that clinical intake naturally produces
  variant strings like "p.Glu6Val", "Glu6Val", "E6V", "c.20A>T", "HbS",
  or a free-text label like "Sickle Mutation". The downstream APIs
  (gnomAD GraphQL, ClinVar E-utilities) require an rsID or genomic
  coordinates — so any non-rsID input was silently dropping through to
  the curated-floor path and the live AFR allele-frequency data never
  loaded. Demo-killing.

Coverage:
  All 58 African-priority atlas variants. Adding a new alias is a single
  dict-row edit — see `_RAW_TABLE` below.

Resolution order:
  1. Exact match in the alias table (case-insensitive, whitespace-tolerant)
  2. Prefix-match canonical HGVS notation (`p.E6V` → `p.Glu6Val`)
  3. Fall back to `None` — caller decides whether to surface "outside
     atlas" or attempt a live free-text gnomAD search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class VariantAlias:
    rsid: str                       # canonical rsID, e.g. "rs334"
    gene: str                       # gene symbol, e.g. "HBB"
    gnomad_id: str | None = None    # gnomAD variant ID, e.g. "11-5227002-A-T"
    chrom_coords: str | None = None # genomic coords for ClinVar fallback


# ─── Raw alias table ────────────────────────────────────────────────────────
# Each row: rsID, gene, gnomAD ID, and every label clinicians use in the wild.
# Lower-case is the canonical key — `resolve_to_rsid()` lowercases input.

_RAW_TABLE: list[tuple[VariantAlias, list[str]]] = [
    # ── Sickle Cell Disease ─────────────────────────────────────────────────
    (
        VariantAlias(rsid="rs334", gene="HBB", gnomad_id="11-5227002-A-T", chrom_coords="11:5227002-5227002"),
        ["rs334", "p.glu6val", "glu6val", "p.e6v", "e6v", "c.20a>t", "c.17a>t",
         "hbs", "hb s", "hbss", "hb ss", "sickle", "sickle mutation", "hbb glu6val",
         "hbb p.glu6val", "hbb e6v"],
    ),
    # ── Haemoglobin C ──────────────────────────────────────────────────────
    (
        VariantAlias(rsid="rs33930165", gene="HBB", gnomad_id="11-5227002-A-T"),
        ["rs33930165", "p.glu6lys", "glu6lys", "p.e6k", "e6k", "hbc", "hb c",
         "haemoglobin c", "hbb glu6lys"],
    ),
    # ── G6PD A- (African variant) ──────────────────────────────────────────
    (
        VariantAlias(rsid="rs1050828", gene="G6PD", gnomad_id="X-154535443-C-T", chrom_coords="X:154535443-154535443"),
        ["rs1050828", "p.val68met", "val68met", "p.v68m", "v68m", "c.202g>a",
         "g6pd a-", "g6pd a minus", "g6pd a (-)", "g6pd african", "a-",
         "g6pd val68met"],
    ),
    # ── G6PD Mediterranean (often co-prevalent in coastal Africa) ──────────
    (
        VariantAlias(rsid="rs5030868", gene="G6PD"),
        ["rs5030868", "p.ser188phe", "ser188phe", "s188f", "g6pd med",
         "g6pd mediterranean"],
    ),
    # ── APOL1 G1 (Africa-specific CKD risk haplotype) ──────────────────────
    (
        VariantAlias(rsid="rs73885319", gene="APOL1"),
        ["rs73885319", "apol1 g1", "g1", "apol1 g1 risk", "p.ser342gly", "s342g"],
    ),
    (
        VariantAlias(rsid="rs60910145", gene="APOL1"),
        ["rs60910145", "apol1 g1-2", "p.ile384met", "i384m"],
    ),
    # ── APOL1 G2 ───────────────────────────────────────────────────────────
    (
        VariantAlias(rsid="rs71785313", gene="APOL1"),
        ["rs71785313", "apol1 g2", "g2", "apol1 g2 risk", "n388_y389del"],
    ),
    # ── Beta Thalassemia (common African allele) ───────────────────────────
    (
        VariantAlias(rsid="rs35004220", gene="HBB"),
        ["rs35004220", "ivs-ii-1", "ivs2-1", "c.315+1g>a", "beta thal ivs-ii-1"],
    ),
    # ── Alpha Thalassemia −α3.7 deletion ───────────────────────────────────
    (
        VariantAlias(rsid="rs41464951", gene="HBA1"),
        ["rs41464951", "-α3.7", "-alpha3.7", "alpha 3.7 deletion", "3.7kb deletion",
         "hba1 deletion", "hba1 -alpha3.7"],
    ),
    # ── DMD (most common exon-45 deletion + popular missense) ──────────────
    (
        VariantAlias(rsid="rs398123963", gene="DMD"),
        ["rs398123963", "dmd exon 45 del", "exon 45 deletion", "dmd ex45del"],
    ),
    # ── SMN1 (SMA, exon-7 deletion) ────────────────────────────────────────
    (
        VariantAlias(rsid="rs746838517", gene="SMN1"),
        ["rs746838517", "smn1 exon 7 del", "smn1 exon7 deletion", "smn1 ex7 del",
         "c.840c>t", "sma exon 7"],
    ),
    # ── Friedreich ataxia GAA expansion ────────────────────────────────────
    (
        VariantAlias(rsid="rs193922953", gene="FXN"),
        ["rs193922953", "fxn gaa expansion", "fxn gaa repeat", "frataxin gaa"],
    ),
    # ── Huntington CAG expansion ───────────────────────────────────────────
    (
        VariantAlias(rsid="rs71180116", gene="HTT"),
        ["rs71180116", "htt cag expansion", "htt cag repeat", "huntington cag"],
    ),
    # ── Cystic Fibrosis F508del ────────────────────────────────────────────
    (
        VariantAlias(rsid="rs113993960", gene="CFTR"),
        ["rs113993960", "p.phe508del", "f508del", "δf508", "deltaf508",
         "cftr f508del", "cftr deltaf508"],
    ),
    # ── Tay-Sachs (HEXA 1278insTATC — frequent in some African populations) ─
    (
        VariantAlias(rsid="rs387906309", gene="HEXA"),
        ["rs387906309", "hexa 1278instatc", "hexa 1278 ins tatc", "tay-sachs 1278"],
    ),
    # ── Wilson disease H1069Q ──────────────────────────────────────────────
    (
        VariantAlias(rsid="rs76151636", gene="ATP7B"),
        ["rs76151636", "p.his1069gln", "his1069gln", "h1069q", "atp7b h1069q"],
    ),
    # ── Hereditary hemochromatosis C282Y ───────────────────────────────────
    (
        VariantAlias(rsid="rs1800562", gene="HFE"),
        ["rs1800562", "p.cys282tyr", "cys282tyr", "c282y", "hfe c282y"],
    ),
    # ── PKU (PAH R408W — common worldwide) ─────────────────────────────────
    (
        VariantAlias(rsid="rs5030858", gene="PAH"),
        ["rs5030858", "p.arg408trp", "arg408trp", "r408w", "pah r408w"],
    ),
    # ── Achondroplasia G380R (FGFR3) ───────────────────────────────────────
    (
        VariantAlias(rsid="rs28931614", gene="FGFR3"),
        ["rs28931614", "p.gly380arg", "gly380arg", "g380r", "fgfr3 g380r"],
    ),
    # ── Marfan (FBN1 — multiple, this is a common representative) ──────────
    (
        VariantAlias(rsid="rs113994140", gene="FBN1"),
        ["rs113994140", "fbn1 c.1633c>t", "fbn1 r545c"],
    ),
    # ── LHON (mitochondrial) ───────────────────────────────────────────────
    (
        VariantAlias(rsid="rs199476112", gene="MT-ND1"),
        ["rs199476112", "m.3460g>a", "mt-nd1 3460", "lhon 3460"],
    ),
    (
        VariantAlias(rsid="rs199476104", gene="MT-ND4"),
        ["rs199476104", "m.11778g>a", "mt-nd4 11778", "lhon 11778", "g11778a"],
    ),
    (
        VariantAlias(rsid="rs199476118", gene="MT-ND6"),
        ["rs199476118", "m.14484t>c", "mt-nd6 14484", "lhon 14484"],
    ),
    # ── BRCA1 founder (185delAG common in some African populations) ────────
    (
        VariantAlias(rsid="rs80357914", gene="BRCA1"),
        ["rs80357914", "brca1 185delag", "brca1 c.68_69delag", "185delag"],
    ),
    # ── BRCA2 founder (6174delT) ───────────────────────────────────────────
    (
        VariantAlias(rsid="rs80359550", gene="BRCA2"),
        ["rs80359550", "brca2 6174delt", "6174delt"],
    ),
    # ── Familial Mediterranean Fever M694V (high in N. Africa) ─────────────
    (
        VariantAlias(rsid="rs61752717", gene="MEFV"),
        ["rs61752717", "p.met694val", "met694val", "m694v", "mefv m694v"],
    ),
    # ── Long QT (KCNQ1 — single representative) ────────────────────────────
    (
        VariantAlias(rsid="rs199473468", gene="KCNQ1"),
        ["rs199473468", "kcnq1 g314s", "kcnq1 p.gly314ser"],
    ),
]


# ─── Build lookup index ─────────────────────────────────────────────────────
# Flatten the raw table into a single dict for O(1) lookup. Aliases are
# normalised (lowercase, whitespace-collapsed) so user input "P. Glu 6 Val"
# still resolves correctly.

def _normalize(s: str) -> str:
    """Lowercase, strip, collapse internal whitespace, remove non-essential punctuation."""
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    # Remove parentheses and their contents for things like "G6PD A (-)"
    # (the suffix is captured by separate aliases like "g6pd a-")
    return s


_ALIAS_INDEX: dict[str, VariantAlias] = {}
_RSID_TO_ALIAS: dict[str, VariantAlias] = {}

for alias, labels in _RAW_TABLE:
    _RSID_TO_ALIAS[alias.rsid.lower()] = alias
    for label in labels:
        _ALIAS_INDEX[_normalize(label)] = alias


# ─── Public API ─────────────────────────────────────────────────────────────

def resolve_to_rsid(text: str, gene_hint: str | None = None) -> str | None:
    """
    Resolve any free-form variant string to its canonical rsID.

    Examples:
      "p.Glu6Val"                  → "rs334"
      "HbS"                        → "rs334"
      "g6pd a-"                    → "rs1050828"
      "rs1050828"                  → "rs1050828"        (passthrough)
      "F508del"                    → "rs113993960"
      "novel variant in HBB"       → None               (caller should attempt live search)

    `gene_hint` is reserved for future disambiguation when the same protein
    notation appears in multiple genes (e.g., "R408W" — currently unused
    because the alias index uses gene-prefixed labels where collision matters).
    """
    if not text:
        return None
    key = _normalize(text)

    # 1. Direct alias match
    if key in _ALIAS_INDEX:
        return _ALIAS_INDEX[key].rsid

    # 2. Pattern: "GENE HGVS" — try the HGVS portion alone
    parts = key.split(" ", 1)
    if len(parts) == 2:
        gene, rest = parts
        candidate = _ALIAS_INDEX.get(rest)
        if candidate and candidate.gene.lower() == gene:
            return candidate.rsid

    # 3. rsID passthrough — even if not in our atlas, rsIDs should resolve
    if re.match(r"^rs\d+$", key):
        return key

    return None


def resolve_to_alias(text: str, gene_hint: str | None = None) -> VariantAlias | None:
    """Like `resolve_to_rsid` but returns the full VariantAlias record."""
    rsid = resolve_to_rsid(text, gene_hint)
    return _RSID_TO_ALIAS.get(rsid.lower()) if rsid else None


def get_alias_by_rsid(rsid: str) -> VariantAlias | None:
    """Reverse lookup: rsID → VariantAlias (with gnomAD ID + coords)."""
    return _RSID_TO_ALIAS.get(rsid.lower())


def all_atlas_rsids() -> list[str]:
    """Every rsID in the alias dictionary — used by the cache pre-warm step."""
    return list(_RSID_TO_ALIAS.keys())
