"""
Infectious overlay — pre-filter that separates infectious/acute phenotypes
from the input phenotype set BEFORE the genetic graph traversal runs.

Pelumi's fix #2: when input mixes a genetic case with acute-infectious
phenotypes (e.g. HbSS crisis triggered by malaria, or G6PD haemolysis on
typhoid), the graph traversal hits a null because infectious symptoms
aren't manifested by HBB / G6PD pathways. The reasoner crashes or returns
nonsense ranks.

Solution: pre-filter. Any HPO code in the infectious_set is removed from
the genetic-reasoner input and reported separately in the response as
"infectious overlay candidates." The frontend renders them as a parallel
"clinical context" panel — clinician sees both tracks side by side.

This is deliberately conservative — a single HPO code being on this list
removes only that code, not the whole case. We never refuse to reason on
the genetic side just because malaria is in the picture.
"""

from __future__ import annotations

from dataclasses import dataclass


# ─── HPO codes flagged as acute / infectious / environmental ───────────────
#
# These codes shouldn't drive a genetic differential on their own. They
# point to acute pathology that is more likely to be tropical-infectious
# or environmental in our cohort context.
#
# Curated list — extend conservatively. Each entry includes the HPO label
# and the clinical category for the overlay panel.

@dataclass(frozen=True)
class OverlayHpo:
    hpo_id: str
    label: str
    category: str   # one of: 'infectious', 'environmental', 'inflammatory'


_OVERLAY_HPOS: dict[str, OverlayHpo] = {
    # ── Acute infectious presentation ──────────────────────────────────────
    "HP:0001945": OverlayHpo("HP:0001945", "Fever",                       "infectious"),
    "HP:0011109": OverlayHpo("HP:0011109", "Rigors",                      "infectious"),
    "HP:0001959": OverlayHpo("HP:0001959", "Hemoglobinuria",              "infectious"),
    "HP:0002099": OverlayHpo("HP:0002099", "Asthma",                      "inflammatory"),
    "HP:0030856": OverlayHpo("HP:0030856", "Productive cough",            "infectious"),
    "HP:0002896": OverlayHpo("HP:0002896", "Hepatitis",                   "infectious"),
    "HP:0040277": OverlayHpo("HP:0040277", "Fever of unknown origin",     "infectious"),
    "HP:0011950": OverlayHpo("HP:0011950", "Bronchopneumonia",            "infectious"),
    "HP:0010326": OverlayHpo("HP:0010326", "Splenitis",                   "infectious"),

    # ── Specific tropical contexts ─────────────────────────────────────────
    # Malaria-suggestive presentation (no direct HPO for "malaria" — proxied)
    "HP:0001993": OverlayHpo("HP:0001993", "Ketoacidosis",                "inflammatory"),  # often confused with SCD crisis
    "HP:0001978": OverlayHpo("HP:0001978", "Hyperammonemia",              "environmental"),  # acute liver

    # ── Drug-reaction / environmental haemolysis triggers ──────────────────
    # G6PD haemolysis is *triggered* by infection / drugs — these flag the
    # trigger separately so the genetic differential doesn't down-weight.
    "HP:0001873": OverlayHpo("HP:0001873", "Thrombocytopenia",            "inflammatory"),
    "HP:0001876": OverlayHpo("HP:0001876", "Splenomegaly",                "infectious"),
    # NOTE: HP:0001876 is also a real SCD phenotype — we leave it OFF the
    # default exclusion list (commented out) because removing splenomegaly
    # would harm SCD scoring. Uncomment if you want strict overlay.

    # ── Generic systemic inflammation ──────────────────────────────────────
    "HP:0040106": OverlayHpo("HP:0040106", "Elevated CRP",                "inflammatory"),
    "HP:0011900": OverlayHpo("HP:0011900", "Elevated ESR",                "inflammatory"),
}

# By default, splenomegaly and thrombocytopenia overlap with genetic SCD
# manifestations. Treat them as SHARED — present in BOTH tracks — rather
# than excluded.
_SHARED_HPOS = {"HP:0001876", "HP:0001873"}


@dataclass(frozen=True)
class OverlayResult:
    genetic_hpos: list[str]             # HPO codes to feed the genetic reasoner
    overlay_hpos: list[OverlayHpo]      # HPO codes parked in the overlay
    shared_hpos: list[OverlayHpo]       # HPO codes present in BOTH tracks
    likely_co_infection: bool           # heuristic: 3+ infectious phenotypes


def partition(hpo_codes: list[str]) -> OverlayResult:
    """
    Split a flat HPO list into genetic vs infectious-overlay tracks.

    Rules:
      • If a code is in `_OVERLAY_HPOS` and NOT in `_SHARED_HPOS`, it goes
        to the overlay track only — the genetic reasoner doesn't see it.
      • If a code is shared, it goes to BOTH tracks (genetic reasoner still
        uses it, but the overlay panel also lists it for context).
      • Otherwise: stays in the genetic track.

    Co-infection flag fires when ≥3 distinct infectious codes are present
    — a strong signal that the case should be triaged as an acute
    presentation first, with the genetic differential as second-tier.
    """
    genetic: list[str] = []
    overlay: list[OverlayHpo] = []
    shared:  list[OverlayHpo] = []
    infectious_count = 0

    for code in hpo_codes:
        meta = _OVERLAY_HPOS.get(code)
        if meta is None:
            genetic.append(code)
            continue
        if code in _SHARED_HPOS:
            shared.append(meta)
            genetic.append(code)   # still feed to genetic reasoner
            if meta.category == "infectious":
                infectious_count += 1
        else:
            overlay.append(meta)
            if meta.category == "infectious":
                infectious_count += 1

    return OverlayResult(
        genetic_hpos=genetic,
        overlay_hpos=overlay,
        shared_hpos=shared,
        likely_co_infection=infectious_count >= 3,
    )


def is_overlay_hpo(hpo: str) -> bool:
    """True if this HPO code is in the infectious-overlay set."""
    return hpo in _OVERLAY_HPOS
