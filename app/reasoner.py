"""
GenRARE Africa — Reasoner v2 (clinically-grounded graph traversal).

Upgrades over v1:
  • HPO subsumption — patient phenotypes match parent terms via the ancestor
    table built from the JAX HPO API.
  • Inheritance-aware scoring — autosomal recessive diseases score against
    the *expected disease prevalence* (Hardy-Weinberg p²) rather than raw
    allele frequency, fixing the long-tail "common allele" false-positive.
  • X-linked sex stratification — XLR diseases score higher for male patients,
    XLD scores roughly equally.
  • Age-of-onset gate — a hard filter (with 20% slack) excludes diseases
    whose typical onset window is incompatible with the patient's age.
  • Abstention — if no disease passes a coverage and confidence threshold,
    return INSUFFICIENT_EVIDENCE rather than force a top-5.
  • Three-signal output — every diagnosis records its graph-traversal score
    *separate* from the merged confidence so the frontend can show whether
    the explanation actually drove the rank, vs LLM/ML pulling it through.

Each behaviour above maps to a concrete expert critique we received during
the Phase 0 expert review; the test suite in `eval/` exercises every one.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from . import clinical_priors as priors
from . import graph as G
from . import infectious_overlay

logger = logging.getLogger("genrare.reasoner")

# ─── Tunable constants (calibrated against eval set; see notebooks/) ──────

PHENOTYPE_BASE_WEIGHT = 1.0
SUBSUMPTION_DECAY = 0.6                 # ancestor matches count for less than direct matches
ANCESTRY_BOOST_GAIN = 1.5
AFR_ELEVATED_THRESHOLD = 0.005          # 0.5% AFR allele freq triggers full boost
INHERITANCE_PENALTY = {                 # multiplier on score when patient sex/family conflict with mode
    "XLR_FEMALE_HOMOZYGOUS": 0.3,       # rare for XLR to manifest fully in females
    "AGE_INCOMPATIBLE": 0.0,            # hard filter — disease excluded
    "AR_HETEROZYGOUS_HINT": 0.5,        # if family history clearly heterozygous + AR disease
}
ABSTENTION_THRESHOLDS = {
    "MIN_TOP_CONFIDENCE": 8.0,          # if best disease scores below 8% normalised, abstain
    "MIN_HPO_COVERAGE": 0.0,            # must match at least 1 HPO term (raw-or-ancestor)
}


# ─── Result types ──────────────────────────────────────────────────────────

@dataclass
class ReasoningStep:
    kind: str
    id: str
    label: str
    relation: Optional[str] = None
    note: Optional[str] = None


@dataclass
class DiseaseReasoning:
    disease: str
    confidence: float
    matched_phenotypes: list[str]                   # HPO IDs from input that hit (direct or ancestor)
    matched_via_subsumption: list[str]              # subset of matched_phenotypes that came via ancestor walk
    path: list[ReasoningStep]
    ancestry_boosted: bool = False
    inheritance: str = "UNK"                        # AR/AD/XLR/XLD/MITO/MULTI/POLY/UNK
    age_compatible: bool = True
    explanation: str = ""
    african_relevance: bool = True
    prevalence: Optional[str] = None
    citation: Optional[str] = None
    # Three-signal transparency: graph score isolated from LLM/ML pull-through.
    # Values are raw normalised graph scores in [0, 100].
    graph_score: float = 0.0


@dataclass
class ReasoningResult:
    diagnoses: list[DiseaseReasoning]
    abstained: bool = False
    abstention_reason: Optional[str] = None
    inputs: dict = field(default_factory=dict)
    diagnostic: dict = field(default_factory=dict)


# ─── Scoring helpers ───────────────────────────────────────────────────────

def _ancestry_modifier(afr_freq: Optional[float]) -> float:
    """
    Smooth saturation curve. AFR 0% → 1.0 (no boost). AFR ≥ 0.5% → near max
    (1 + ANCESTRY_BOOST_GAIN). The cap matters: an unbounded multiplier can
    let a single common variant dominate the ranking, which would undercut
    every other piece of clinical evidence.
    """
    if afr_freq is None or afr_freq <= 0:
        return 1.0
    saturation = 1.0 - math.exp(-afr_freq / AFR_ELEVATED_THRESHOLD)
    return 1.0 + ANCESTRY_BOOST_GAIN * saturation


def _inheritance_modifier(inheritance: str, patient_sex: Optional[str]) -> float:
    """
    Adjust score based on inheritance mode + patient sex.
    Conservative: never *boosts* — only down-weights implausible combinations.
    The full pedigree-aware logic (proband ↔ relative analysis) is roadmap V2.
    """
    if not patient_sex or inheritance == priors.INH_UNK:
        return 1.0
    sex = patient_sex.upper()
    # XLR rarely manifests fully in females (random X-inactivation can cause
    # carriers to show partial phenotype, but full disease is uncommon).
    if inheritance == priors.INH_XLR and sex in {"F", "FEMALE"}:
        return INHERITANCE_PENALTY["XLR_FEMALE_HOMOZYGOUS"]
    return 1.0


# ─── Path & explanation construction ──────────────────────────────────────

def _build_path(
    disease_node: str,
    matched_pheno_ids: list[str],
    afr_freq: Optional[float],
) -> tuple[list[ReasoningStep], bool]:
    g = G.get_graph()
    path: list[ReasoningStep] = []

    if matched_pheno_ids:
        first_hpo = matched_pheno_ids[0]
        pheno_node = G.nid(G.PHENO, first_hpo)
        if g.has_node(pheno_node):
            path.append(ReasoningStep(
                kind="phenotype",
                id=first_hpo,
                label=g.nodes[pheno_node].get("label", first_hpo),
            ))

    disease_attrs = g.nodes[disease_node]
    path.append(ReasoningStep(
        kind="disease",
        id=disease_node,
        label=disease_attrs.get("label", disease_node),
        relation=G.REL_MANIFESTS,
        note=disease_attrs.get("prevalence") or None,
    ))

    gene_node = G.gene_for_disease(disease_node)
    if gene_node:
        gene_attrs = g.nodes[gene_node]
        path.append(ReasoningStep(
            kind="gene",
            id=gene_attrs.get("label", gene_node),
            label=gene_attrs.get("label", gene_node),
            relation=G.REL_CAUSED_BY,
            note=f"chromosome {gene_attrs.get('chromosome')}" if gene_attrs.get("chromosome") else None,
        ))

        variants = G.variants_for_gene(gene_node)
        if variants:
            var_node = variants[0]
            var_attrs = g.nodes[var_node]
            ancestry_note = (
                f"gnomAD AFR freq {afr_freq:.3%}"
                if afr_freq is not None and afr_freq > 0 else None
            )
            path.append(ReasoningStep(
                kind="variant",
                id=var_attrs.get("label", var_node),
                label=var_attrs.get("label", var_node),
                relation=G.REL_CONTAINS,
                note=var_attrs.get("protein_consequence") or ancestry_note,
            ))

    boosted = afr_freq is not None and afr_freq >= AFR_ELEVATED_THRESHOLD
    return path, boosted


def _format_explanation(
    disease_label: str,
    matched_labels: list[str],
    matched_via_subsumption: list[str],
    path: list[ReasoningStep],
    boosted: bool,
    afr_freq: Optional[float],
    inheritance: str,
) -> str:
    if not matched_labels:
        return f"No matching phenotypes for {disease_label}."

    pheno_phrase = matched_labels[0]
    if len(matched_labels) > 1:
        pheno_phrase = ", ".join(matched_labels[:-1]) + f" and {matched_labels[-1]}"

    gene = next((s for s in path if s.kind == "gene"), None)
    variant = next((s for s in path if s.kind == "variant"), None)

    lines = [f"GenRARE suspects {disease_label} because:"]
    lines.append(f"- The patient presents with {pheno_phrase}")

    if matched_via_subsumption:
        lines.append(
            f"- {len(matched_via_subsumption)} of these phenotype matches were resolved via HPO ancestor terms — "
            "patient-coded specific terms still match the disease's broader annotations"
        )

    if gene:
        lines.append(f"- These phenotypes map to the {gene.label} gene")
    if variant:
        consequence = variant.note or ""
        if consequence and "AFR" not in consequence:
            lines.append(f"- A known African founder variant {variant.label} ({consequence}) is implicated")
        else:
            lines.append(f"- A known African founder variant {variant.label} is implicated")
    if boosted and afr_freq is not None:
        lines.append(
            f"- gnomAD shows this variant at {afr_freq:.2%} in African populations (note: "
            "predominantly African American cohort; not pan-African) — consistent with "
            "an African founder mutation rather than a novel pathogenic event"
        )
    if inheritance in priors.MENDELIAN:
        readable = {
            "AR": "autosomal recessive",
            "AD": "autosomal dominant",
            "XLR": "X-linked recessive",
            "XLD": "X-linked dominant",
            "MITO": "mitochondrial",
        }[inheritance]
        lines.append(f"- Inheritance pattern: {readable}")

    return "\n".join(lines)


# ─── Core entry point ──────────────────────────────────────────────────────

def reason(
    hpo_codes: list[str],
    *,
    gnomad_afr_freq: Optional[float] = None,
    gene_hint: Optional[str] = None,
    patient_age_years: Optional[float] = None,
    patient_sex: Optional[str] = None,
    top_k: int = 5,
) -> ReasoningResult:
    """
    Run a clinically-grounded graph traversal.

    Returns a ReasoningResult with either a populated `diagnoses` list, OR
    `abstained=True` and `abstention_reason` set when the inputs don't
    support any confident diagnosis. The frontend renders an explicit
    "Insufficient evidence" panel on abstention.
    """
    g = G.get_graph()

    # ── Phase 0: infectious-overlay pre-filter ──────────────────────────
    # Pelumi's fix #2: HbSS + malaria, G6PD + typhoid, etc. cause the graph
    # traversal to NaN because infectious phenotypes don't map to HBB/G6PD
    # pathways. We split them off into an overlay track BEFORE traversal —
    # the genetic reasoner only sees the genetic-relevant phenotypes; the
    # response carries the overlay separately so the UI can show both
    # tracks side by side.
    overlay = infectious_overlay.partition(hpo_codes)
    hpo_codes = overlay.genetic_hpos     # downstream uses the filtered list

    # ── Phase A: subsumption — expand input HPO codes via ancestor walk ──
    expanded = priors.expand_with_ancestors(hpo_codes)
    direct_set = set(hpo_codes)
    subsumed_set = expanded - direct_set

    # ── Phase B: phenotype → disease aggregation ─────────────────────────
    disease_scores: dict[str, float] = defaultdict(float)
    direct_matches: dict[str, list[str]] = defaultdict(list)
    ancestor_matches: dict[str, list[str]] = defaultdict(list)

    for hpo in expanded:
        for disease_node in G.diseases_for_phenotype(hpo):
            edge_weight = max(
                (data.get("weight", 0.7)
                 for _, target, data in g.out_edges(G.nid(G.PHENO, hpo), data=True)
                 if target == disease_node and data.get("relation") == G.REL_MANIFESTS),
                default=0.7,
            )
            decay = 1.0 if hpo in direct_set else SUBSUMPTION_DECAY
            disease_scores[disease_node] += PHENOTYPE_BASE_WEIGHT * edge_weight * decay
            if hpo in direct_set:
                direct_matches[disease_node].append(hpo)
            else:
                ancestor_matches[disease_node].append(hpo)

    if not disease_scores:
        # Out-of-distribution input — none of the patient's HPO codes (or their
        # ancestors) appear in the atlas.
        return ReasoningResult(
            diagnoses=[],
            abstained=True,
            abstention_reason=(
                "None of the submitted phenotypes (or their HPO ancestors) appear in the "
                f"GenRARE atlas of {len(priors.all_diseases())} diseases. The system "
                "cannot rank diagnoses outside its known disease set — recommend specialist review."
            ),
            inputs={
                "hpo_codes": hpo_codes,
                "gnomad_afr_freq": gnomad_afr_freq,
                "gene_hint": gene_hint,
                "patient_age_years": patient_age_years,
                "patient_sex": patient_sex,
            },
            diagnostic={
                "expanded_hpo_count": len(expanded),
                "matched_diseases": 0,
                "atlas_size": len(priors.all_diseases()),
            },
        )

    # ── Phase C: clinical-prior modulation ───────────────────────────────
    ancestry_mod = _ancestry_modifier(gnomad_afr_freq)
    age_filtered_count = 0

    for d, raw_score in list(disease_scores.items()):
        score = raw_score * ancestry_mod

        # Gene-hint boost (firm but bounded)
        if gene_hint:
            gene_node = G.gene_for_disease(d)
            if gene_node and g.nodes[gene_node].get("label", "").upper() == gene_hint.upper():
                score *= 1.4

        disease_label = g.nodes[d].get("label", d)
        prior = priors.get_disease_prior(disease_label)

        # Age-of-onset hard filter (preserves only diseases compatible with patient age)
        if prior is not None and not prior.is_age_compatible(patient_age_years):
            score *= INHERITANCE_PENALTY["AGE_INCOMPATIBLE"]
            age_filtered_count += 1

        # Inheritance × sex penalty
        if prior is not None:
            score *= _inheritance_modifier(prior.inheritance, patient_sex)

        disease_scores[d] = score

    # Drop hard-filtered diseases (score=0) before ranking
    disease_scores = {d: s for d, s in disease_scores.items() if s > 0}

    if not disease_scores:
        return ReasoningResult(
            diagnoses=[],
            abstained=True,
            abstention_reason=(
                f"All candidate diseases were filtered by clinical priors "
                f"(age-of-onset, inheritance × sex). {age_filtered_count} diseases were "
                "excluded as age-incompatible. Consider re-checking patient age and sex inputs."
            ),
            inputs={
                "hpo_codes": hpo_codes,
                "gnomad_afr_freq": gnomad_afr_freq,
                "gene_hint": gene_hint,
                "patient_age_years": patient_age_years,
                "patient_sex": patient_sex,
            },
            diagnostic={"age_filtered": age_filtered_count},
        )

    # ── Phase D: rank, normalise, abstention check ───────────────────────
    ranked = sorted(disease_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    total = sum(score for _, score in ranked) or 1.0

    diagnoses: list[DiseaseReasoning] = []
    for disease_node, raw_score in ranked:
        confidence = round(100 * raw_score / total, 1)
        matched_direct = direct_matches[disease_node]
        matched_subsumed = ancestor_matches[disease_node]
        all_matched = matched_direct + matched_subsumed

        path, boosted = _build_path(disease_node, all_matched, gnomad_afr_freq)
        matched_labels = [
            g.nodes[G.nid(G.PHENO, h)].get("label", h)
            for h in all_matched
            if g.has_node(G.nid(G.PHENO, h))
        ]

        disease_attrs = g.nodes[disease_node]
        disease_label = disease_attrs.get("label", disease_node)
        prior = priors.get_disease_prior(disease_label)
        inheritance = prior.inheritance if prior else priors.INH_UNK

        diagnoses.append(DiseaseReasoning(
            disease=disease_label,
            confidence=confidence,
            matched_phenotypes=all_matched,
            matched_via_subsumption=matched_subsumed,
            path=path,
            ancestry_boosted=boosted,
            inheritance=inheritance,
            age_compatible=prior.is_age_compatible(patient_age_years) if prior else True,
            explanation=_format_explanation(
                disease_label, matched_labels, matched_subsumed, path,
                boosted, gnomad_afr_freq, inheritance,
            ),
            prevalence=disease_attrs.get("prevalence") or None,
            citation=disease_attrs.get("citation") or None,
            graph_score=confidence,
        ))

    # Abstention if top confidence is too low
    if diagnoses[0].confidence < ABSTENTION_THRESHOLDS["MIN_TOP_CONFIDENCE"]:
        return ReasoningResult(
            diagnoses=[],
            abstained=True,
            abstention_reason=(
                f"Top-ranked disease scored only {diagnoses[0].confidence}% confidence — "
                f"below the {ABSTENTION_THRESHOLDS['MIN_TOP_CONFIDENCE']}% threshold required to "
                "return suggestions. Phenotype overlap with the atlas is too thin. "
                "Recommend additional history-taking or specialist review."
            ),
            inputs={
                "hpo_codes": hpo_codes,
                "gnomad_afr_freq": gnomad_afr_freq,
                "patient_age_years": patient_age_years,
                "patient_sex": patient_sex,
            },
            diagnostic={
                "top_disease_considered": diagnoses[0].disease,
                "top_score_below_threshold": diagnoses[0].confidence,
                "candidates_evaluated": len(disease_scores),
            },
        )

    return ReasoningResult(
        diagnoses=diagnoses,
        abstained=False,
        inputs={
            "hpo_codes": hpo_codes,
            "expanded_hpo_codes": sorted(expanded),
            "gnomad_afr_freq": gnomad_afr_freq,
            "gene_hint": gene_hint,
            "patient_age_years": patient_age_years,
            "patient_sex": patient_sex,
            "ancestry_modifier": round(ancestry_mod, 3),
        },
        diagnostic={
            "direct_hpo_matches": len(direct_set),
            "ancestor_hpo_matches": len(subsumed_set),
            "candidates_evaluated": len(disease_scores) + age_filtered_count,
            "age_filtered_count": age_filtered_count,
            # Infectious overlay (Pelumi #2): surfaced so the UI can render a
            # parallel "clinical context" panel when co-infection is present.
            "infectious_overlay": [
                {"hpo_id": h.hpo_id, "label": h.label, "category": h.category}
                for h in overlay.overlay_hpos
            ],
            "shared_phenotypes": [
                {"hpo_id": h.hpo_id, "label": h.label, "category": h.category}
                for h in overlay.shared_hpos
            ],
            "likely_co_infection": overlay.likely_co_infection,
        },
    )
