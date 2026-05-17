"""
GenRARE Africa — Biomedical Knowledge Graph (Phase 1 of Option B).

Builds a directed multigraph from disease_atlas.csv with four node types:

    Phenotype (HPO)  ──manifests──▶  Disease
    Disease          ──caused_by──▶  Gene
    Gene             ──contains──▶   Variant
    Variant          ──implicates──▶ Disease

Each edge carries a base weight (clinical evidence strength). Variant→Disease
edges are dynamically modulated at query time by ancestry frequency
(see reasoner.score_path). The graph is loaded once at FastAPI startup and
held in memory.

This module deliberately avoids Neo4j for speed — NetworkX is enough at this
scale (58 diseases, ~80 phenotypes, ~50 genes, ~50 variants ≈ 250 nodes).
A future migration to Neo4j is straightforward: edges + node attributes are
already structured for Cypher import.
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import networkx as nx

logger = logging.getLogger("genrare.graph")

# ─── Node-type prefixes (so a single graph can hold heterogeneous nodes) ───
PHENO = "PHENO"
GENE = "GENE"
VARIANT = "VAR"
DISEASE = "DIS"


def nid(kind: str, key: str) -> str:
    """Stable namespaced node id, e.g. 'PHENO:HP:0001903'."""
    return f"{kind}:{key}"


# ─── Edge-relation labels ──────────────────────────────────────────────────
REL_MANIFESTS = "manifests"      # phenotype → disease
REL_CAUSED_BY = "caused_by"      # disease   → gene
REL_CONTAINS = "contains"        # gene      → variant
REL_IMPLICATES = "implicates"    # variant   → disease


# ─── Parsing helpers ───────────────────────────────────────────────────────

# Matches "HP:0001903 (Anemia)" → ("HP:0001903", "Anemia")
_HPO_RX = re.compile(r"(HP:\d{7})\s*\(([^)]+)\)")

# Matches "HBB (Chr 11p15.5)" → ("HBB", "11p15.5")
_GENE_RX = re.compile(r"^([A-Z0-9/-]+(?:\s*[A-Z0-9-]+)*?)\s*\(Chr\s*([^\)]+)\)")

# Matches "rs334 (Glu6Val)" or "rs1050828" or "-α3.7 deletion"
_VAR_RX_RSID = re.compile(r"(rs\d+)")
_VAR_RX_HGVS = re.compile(r"\(([^)]+)\)")  # captures protein consequence


def parse_hpo_terms(cell: str) -> list[tuple[str, str]]:
    """Extract every (HP-id, label) pair from the CSV's HPO column."""
    return _HPO_RX.findall(cell or "")


def parse_gene(cell: str) -> Optional[tuple[str, str]]:
    """Pull (gene_symbol, chromosome) from 'HBB (Chr 11p15.5)' style cells."""
    if not cell:
        return None
    m = _GENE_RX.match(cell.strip())
    if m:
        return m.group(1).strip(), m.group(2).strip()
    # Fall back: take whole string as symbol if no chr, e.g. 'MTHFR / Polygenic'
    return cell.strip(), ""


def parse_variant(cell: str) -> Optional[tuple[str, str]]:
    """
    Pull (variant_id, protein_consequence) from cells like:
      'rs334 (Glu6Val)'       → ('rs334', 'Glu6Val')
      'G6PD A- (rs1050828)'   → ('rs1050828', 'G6PD A-')
      '2.7kb Deletion'        → ('2.7kb Deletion', '')
      'Polygenic'             → None  (not a discrete variant)
    """
    if not cell:
        return None
    text = cell.strip()
    if not text or text.lower() in {"polygenic", "no african data found", "unknown"}:
        return None

    rsid = _VAR_RX_RSID.search(text)
    paren = _VAR_RX_HGVS.search(text)

    if rsid:
        consequence = paren.group(1) if paren else text.replace(rsid.group(1), "").strip(" ()")
        return rsid.group(1), consequence
    # No rsID — use the whole string as identifier
    consequence = paren.group(1) if paren else ""
    return text, consequence


# ─── Public API ────────────────────────────────────────────────────────────

@dataclass
class GraphStats:
    n_phenotypes: int
    n_genes: int
    n_variants: int
    n_diseases: int
    n_edges: int


def build_graph(csv_path: Path) -> tuple[nx.MultiDiGraph, GraphStats]:
    """
    Read the disease atlas CSV and return a fully-populated MultiDiGraph
    plus summary stats.

    Each phenotype/gene/variant/disease becomes a node. Edges encode the four
    canonical relationships above with a `weight` attribute (base prior, 0–1)
    and a `relation` attribute matching one of REL_*.

    The MultiDiGraph (vs DiGraph) lets us preserve duplicate edges when the
    same gene-variant pair shows up in multiple diseases — important for
    pleiotropy (e.g. HBB → Sickle Cell AND HBB → Beta Thalassemia).
    """
    g: nx.MultiDiGraph = nx.MultiDiGraph()

    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            disease_name = (row.get("Disease Name") or "").strip()
            if not disease_name:
                continue

            disease_node = nid(DISEASE, disease_name)
            g.add_node(
                disease_node,
                kind=DISEASE,
                label=disease_name,
                prevalence=(row.get("Prevalence/Incidence Stats") or "").strip(),
                diagnosis_gap=(row.get("The Diagnosis Gap") or "").strip(),
                citation=(row.get("Primary Citation/Source") or "").strip(),
            )

            # ── Gene ───────────────────────────────────────────────────────
            gene_pair = parse_gene(row.get("Target Gene & Chromosome") or "")
            gene_node: Optional[str] = None
            if gene_pair:
                symbol, chrom = gene_pair
                gene_node = nid(GENE, symbol)
                g.add_node(gene_node, kind=GENE, label=symbol, chromosome=chrom)
                # disease ──caused_by──▶ gene
                g.add_edge(disease_node, gene_node, relation=REL_CAUSED_BY, weight=0.9)

            # ── Variant ────────────────────────────────────────────────────
            var_pair = parse_variant(row.get("Key African Variant/Subtype") or "")
            if var_pair and gene_node is not None:
                var_id, consequence = var_pair
                var_node = nid(VARIANT, var_id)
                g.add_node(
                    var_node,
                    kind=VARIANT,
                    label=var_id,
                    protein_consequence=consequence,
                )
                # gene ──contains──▶ variant
                g.add_edge(gene_node, var_node, relation=REL_CONTAINS, weight=0.85)
                # variant ──implicates──▶ disease (ancestry-modulated at query time)
                g.add_edge(var_node, disease_node, relation=REL_IMPLICATES, weight=0.8)

            # ── Phenotypes ─────────────────────────────────────────────────
            for hpo_id, label in parse_hpo_terms(row.get("Phenotype/Symptoms (HPO Terms)") or ""):
                pheno_node = nid(PHENO, hpo_id)
                # Don't overwrite a label we already have
                if not g.has_node(pheno_node):
                    g.add_node(pheno_node, kind=PHENO, label=label.strip(), hpo=hpo_id)
                # phenotype ──manifests──▶ disease
                g.add_edge(pheno_node, disease_node, relation=REL_MANIFESTS, weight=0.7)

    counts = _count_nodes(g)
    stats = GraphStats(
        n_phenotypes=counts[PHENO],
        n_genes=counts[GENE],
        n_variants=counts[VARIANT],
        n_diseases=counts[DISEASE],
        n_edges=g.number_of_edges(),
    )
    logger.info(
        "Knowledge graph built: %d phenotypes, %d genes, %d variants, %d diseases, %d edges",
        stats.n_phenotypes, stats.n_genes, stats.n_variants, stats.n_diseases, stats.n_edges,
    )
    return g, stats


def _count_nodes(g: nx.MultiDiGraph) -> dict[str, int]:
    counts = {PHENO: 0, GENE: 0, VARIANT: 0, DISEASE: 0}
    for _, attrs in g.nodes(data=True):
        kind = attrs.get("kind")
        if kind in counts:
            counts[kind] += 1
    return counts


# ─── Module-level singleton (loaded once at FastAPI startup) ───────────────
_graph: Optional[nx.MultiDiGraph] = None
_stats: Optional[GraphStats] = None


def load(csv_path: Path) -> GraphStats:
    """Build and cache the graph. Call once during application startup."""
    global _graph, _stats
    _graph, _stats = build_graph(csv_path)
    return _stats


def get_graph() -> nx.MultiDiGraph:
    if _graph is None:
        raise RuntimeError("Graph not loaded. Call graph.load() during startup.")
    return _graph


def get_stats() -> GraphStats:
    if _stats is None:
        raise RuntimeError("Graph not loaded. Call graph.load() during startup.")
    return _stats


# ─── Convenience accessors used by the reasoner ────────────────────────────

def diseases_for_phenotype(hpo_id: str) -> Iterable[str]:
    """All disease node-ids that this HPO phenotype manifests."""
    g = get_graph()
    pheno_node = nid(PHENO, hpo_id)
    if not g.has_node(pheno_node):
        return ()
    return (
        target for _, target, data in g.out_edges(pheno_node, data=True)
        if data.get("relation") == REL_MANIFESTS
    )


def gene_for_disease(disease_node: str) -> Optional[str]:
    g = get_graph()
    for _, target, data in g.out_edges(disease_node, data=True):
        if data.get("relation") == REL_CAUSED_BY:
            return target
    return None


def variants_for_gene(gene_node: str) -> list[str]:
    g = get_graph()
    return [
        target for _, target, data in g.out_edges(gene_node, data=True)
        if data.get("relation") == REL_CONTAINS
    ]
