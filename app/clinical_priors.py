"""
GenRARE Africa — Clinical priors loader.

Wraps the curated `disease_metadata.json` and `hpo_ancestors.json` files into
typed accessors used by the reasoner. Loaded once at startup; downstream code
never reads JSON directly.

Why a separate module?
  - Keeps reasoner.py focused on scoring math.
  - Lets us add new clinical metadata (e.g. test discrimination tables, drug
    interactions) without touching graph or reasoner code.
  - Single auditable point for "what does the system know about a disease?"
    — useful when an expert asks for our data provenance.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger("genrare.priors")


# ─── Inheritance code constants ────────────────────────────────────────────
INH_AR = "AR"     # autosomal recessive
INH_AD = "AD"     # autosomal dominant
INH_XLR = "XLR"   # X-linked recessive
INH_XLD = "XLD"   # X-linked dominant
INH_MITO = "MITO" # mitochondrial
INH_MULTI = "MULTI"
INH_POLY = "POLY"
INH_UNK = "UNK"

MENDELIAN = {INH_AR, INH_AD, INH_XLR, INH_XLD, INH_MITO}


@dataclass(frozen=True)
class DiseasePrior:
    """All curated metadata for one disease."""
    name: str
    inheritance: str                      # one of INH_*
    onset_min_years: float
    onset_max_years: float
    subtype_notes: Optional[str] = None

    def is_age_compatible(self, patient_age_years: Optional[float]) -> bool:
        """
        True if the patient's age falls within (or near) this disease's typical
        onset window. We add a 20% slack on the upper bound to account for
        late-presenting variants — chronic diseases that "started" earlier but
        are diagnosed later still match.

        If patient age is unknown (None), we conservatively return True
        (don't filter when we lack information).
        """
        if patient_age_years is None:
            return True
        slack = max(2.0, 0.2 * self.onset_max_years)
        return self.onset_min_years <= patient_age_years <= (self.onset_max_years + slack)


@dataclass(frozen=True)
class VariantPrior:
    """ACMG-style evidence codes and ClinVar classification for a variant."""
    variant_id: str
    gene: str
    consequence: str
    evidence_codes: tuple[str, ...]
    clinvar: str
    notes: str

    @property
    def is_pathogenic(self) -> bool:
        return self.clinvar.lower() in {"pathogenic", "likely pathogenic"}


# ─── Loader ────────────────────────────────────────────────────────────────

_disease_priors: dict[str, DiseasePrior] = {}
_variant_priors: dict[str, VariantPrior] = {}
_hpo_ancestors: dict[str, frozenset[str]] = {}
_meta: dict = {}


def load(metadata_path: Path, ancestors_path: Path) -> None:
    """Load both files. Idempotent — safe to call from FastAPI lifespan."""
    global _disease_priors, _variant_priors, _hpo_ancestors, _meta

    md = json.loads(metadata_path.read_text())
    _meta = md.get("_meta", {})

    _disease_priors = {
        name: DiseasePrior(
            name=name,
            inheritance=info.get("inheritance", INH_UNK),
            onset_min_years=float(info.get("onset_min_years", 0)),
            onset_max_years=float(info.get("onset_max_years", 100)),
            subtype_notes=info.get("subtype_notes"),
        )
        for name, info in md.get("diseases", {}).items()
    }

    _variant_priors = {
        vid: VariantPrior(
            variant_id=vid,
            gene=info.get("gene", ""),
            consequence=info.get("consequence", ""),
            evidence_codes=tuple(info.get("evidence_codes", [])),
            clinvar=info.get("clinvar", "Unknown"),
            notes=info.get("notes", ""),
        )
        for vid, info in md.get("variant_acmg", {}).items()
    }

    anc = json.loads(ancestors_path.read_text())
    _hpo_ancestors = {hpo: frozenset(parents) for hpo, parents in anc.get("ancestors", {}).items()}

    logger.info(
        "Clinical priors loaded: %d diseases, %d variants, %d HPO ancestor chains",
        len(_disease_priors), len(_variant_priors), len(_hpo_ancestors),
    )


# ─── Public accessors ──────────────────────────────────────────────────────

def get_disease_prior(name: str) -> Optional[DiseasePrior]:
    """Lookup by exact disease name; returns None if absent."""
    return _disease_priors.get(name)


def get_variant_prior(variant_id: str) -> Optional[VariantPrior]:
    return _variant_priors.get(variant_id)


def expand_with_ancestors(hpo_ids: list[str]) -> set[str]:
    """
    Return the union of input HPO IDs and their ancestors (subsumption).

    A patient coded with `HP:0011902` (Severe anemia) should match diseases
    annotated only with `HP:0001903` (Anemia). This is the standard
    phenotype-propagation move used in Phenomizer/LIRICAL/AMELIE.
    """
    result: set[str] = set(hpo_ids)
    for hpo in hpo_ids:
        result.update(_hpo_ancestors.get(hpo, frozenset()))
    return result


def get_meta() -> dict:
    """Return provenance metadata (versions, sources, dates)."""
    return _meta


def all_diseases() -> dict[str, DiseasePrior]:
    return dict(_disease_priors)


def all_variants() -> dict[str, VariantPrior]:
    return dict(_variant_priors)
