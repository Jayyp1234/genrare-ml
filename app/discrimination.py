"""
GenRARE Africa — Phenocopy Discrimination.

When the reasoner returns several diseases at similar confidence (e.g.
Sickle Cell Disease vs Beta Thalassemia vs Hemoglobin SC), the clinician's
next move isn't to pick one — it's to order the test that *discriminates*
between them.

Given a top-K list of disease nodes, this module returns:

  • The set of phenotypes that are *unique* to each disease in the top-K
    (i.e. annotated to that disease but not the others).
  • Suggested confirmatory tests per disease (mapped from variant + gene).
  • A `discriminator_summary` line a clinician can act on:
      "Order hemoglobin electrophoresis — discriminates SCD from β-thal."

Logic is deliberately simple: set-difference over the graph's manifests
edges. No probabilistic discrimination — that requires a likelihood model
we don't have validation data for yet.
"""

from __future__ import annotations

import logging
from typing import Iterable

from . import graph as G

logger = logging.getLogger("genrare.discrimination")


# ─── Test suggestions keyed by gene ────────────────────────────────────────
# Curated map: gene → confirmatory test(s) most clinicians would order.
# Sourced from GeneReviews "Diagnosis" sections + standard hematology
# practice references. Not exhaustive — covers the African priority set.

CONFIRMATORY_TEST_BY_GENE: dict[str, list[str]] = {
    "HBB":      ["Hemoglobin electrophoresis", "HPLC", "Sickle solubility test", "DNA sequencing of HBB"],
    "HBA1":     ["Hemoglobin electrophoresis", "DNA gap-PCR for α-globin deletions"],
    "HBA2":     ["Hemoglobin electrophoresis", "DNA gap-PCR for α-globin deletions"],
    "HBA1/HBA2": ["Hemoglobin electrophoresis", "DNA gap-PCR for α-globin deletions"],
    "G6PD":     ["G6PD enzyme activity assay (post-hemolytic crisis)", "Targeted genotyping of rs1050828"],
    "DMD":      ["Serum CK", "Multiplex ligation-dependent probe amplification (MLPA) of DMD", "Muscle biopsy with dystrophin IHC"],
    "SMN1":     ["MLPA for SMN1 exon 7 (note: 50% false-negative rate in African populations — sequence required)"],
    "OCA2":     ["Targeted DNA sequencing of OCA2 / TYR / SLC45A2"],
    "CYP21A2":  ["17-OH progesterone (after 24 hours of life)", "Synthetic ACTH stimulation test"],
    "GALT":     ["Urinary reducing substances", "RBC galactose-1-phosphate uridyltransferase activity"],
    "APOL1":    ["Targeted genotyping for G1/G2 risk alleles"],
    "PKD1":     ["Renal ultrasound", "DNA sequencing of PKD1 / PKD2"],
    "PKD2":     ["Renal ultrasound", "DNA sequencing of PKD1 / PKD2"],
    "PKHD1":    ["Renal ultrasound (perinatal)", "DNA sequencing of PKHD1"],
    "MTHFR":    ["Maternal serum folate / B12", "MTHFR C677T genotyping"],
    "NAT2":     ["NAT2 acetylator phenotyping (caffeine clearance)", "NAT2 genotyping"],
}


def confirmatory_tests_for(gene: str | None) -> list[str]:
    if not gene:
        return []
    return CONFIRMATORY_TEST_BY_GENE.get(gene, [])


# ─── Phenotype set lookup per disease ──────────────────────────────────────

def _phenotypes_for_disease(disease_node: str) -> set[str]:
    """Return the set of HPO ids annotated as manifesting the given disease."""
    g = G.get_graph()
    return {
        src for src, _, data in g.in_edges(disease_node, data=True)
        if data.get("relation") == G.REL_MANIFESTS and src.startswith(f"{G.PHENO}:")
    }


def _hpo_label(hpo_node: str) -> str:
    g = G.get_graph()
    if g.has_node(hpo_node):
        return g.nodes[hpo_node].get("label", hpo_node)
    return hpo_node


# ─── Public API ────────────────────────────────────────────────────────────

def discriminate_top_k(disease_labels: Iterable[str]) -> dict:
    """
    For each disease in the top-K, return:
      • `unique_phenotypes`: HPO terms annotated to this disease but NO other in top-K
      • `confirmatory_tests`: clinician-actionable tests for the gene(s) involved
      • `summary`: prose recommendation for the next action

    The frontend renders this as the "Discriminating evidence" panel.
    """
    g = G.get_graph()
    disease_nodes: list[tuple[str, str]] = []  # (label, node_id)
    for label in disease_labels:
        node = G.nid(G.DISEASE, label)
        if g.has_node(node):
            disease_nodes.append((label, node))

    if len(disease_nodes) < 2:
        return {
            "discriminating_phenotypes": [],
            "next_actions": [],
            "summary": "Top-K too narrow for discrimination — proceed with the leading hypothesis.",
        }

    # Compute phenotype sets and their pairwise differences.
    pheno_sets = {label: _phenotypes_for_disease(node) for label, node in disease_nodes}

    discriminating: list[dict] = []
    for label, _ in disease_nodes:
        others = set().union(*(s for k, s in pheno_sets.items() if k != label))
        unique = pheno_sets[label] - others
        unique_terms = [
            {"hpo_id": h.replace(f"{G.PHENO}:", ""), "label": _hpo_label(h)}
            for h in sorted(unique)
        ]

        # Tests that confirm THIS disease specifically.
        gene_node = G.gene_for_disease(G.nid(G.DISEASE, label))
        gene = g.nodes[gene_node].get("label") if gene_node else None
        tests = confirmatory_tests_for(gene)

        discriminating.append({
            "disease": label,
            "gene": gene,
            "unique_phenotypes": unique_terms,
            "confirmatory_tests": tests,
        })

    # Build a 1-line summary highlighting the most useful next action.
    # Heuristic: if the top-1 has unique phenotypes, surface "ask about X to
    # confirm". Otherwise, fall back to the top-1's confirmatory test.
    summary = _build_summary(discriminating)

    return {
        "discriminating_phenotypes": discriminating,
        "summary": summary,
    }


def _build_summary(discriminating: list[dict]) -> str:
    if not discriminating:
        return "Insufficient overlap for a discrimination recommendation."

    leader = discriminating[0]
    others = discriminating[1:]
    other_names = ", ".join(d["disease"] for d in others) or "alternative diagnoses"

    unique = leader.get("unique_phenotypes", [])
    tests = leader.get("confirmatory_tests", [])

    if unique:
        labels = ", ".join(p["label"] for p in unique[:3])
        return (
            f"Ask the patient specifically about {labels} — these phenotypes are documented "
            f"for {leader['disease']} but not for {other_names}."
        )
    if tests:
        return (
            f"Order {tests[0]} — this is the standard confirmatory test for "
            f"{leader['disease']} and will distinguish from {other_names}."
        )
    return f"Top hypotheses share most phenotypes; gene-targeted sequencing of {leader.get('gene')} is the next step."
