from pydantic import BaseModel
from typing import Optional


class PredictRequest(BaseModel):
    symptoms: list[str]                       # HPO codes, e.g. ["HP:0001903", "HP:0001876"]
    patient_sex: Optional[str] = None         # "M" | "F" | "Other"
    age_group: Optional[str] = None           # "pediatric" | "adult"

    # ── gnomAD enrichment fields (populated by gnomadService in genrare-api) ──
    # Both are optional — the model degrades gracefully when absent.

    gene: Optional[str] = None
    """
    HGNC gene symbol submitted with the case (e.g. "HBB", "G6PD", "OCA2").
    Used to boost diseases associated with this gene.
    """

    gnomad_afr_freq: Optional[float] = None
    """
    African/African American allele frequency for the submitted variant,
    fetched from the gnomAD v4.1 GraphQL API by genrare-api.

    Range: 0.0 – 1.0  (e.g. 0.085 = 8.5% of AFR chromosomes carry this allele)

    WHY THIS MATTERS:
      Global MAF classifies HBB rs334 (Sickle Cell) as "rare" at 0.5%.
      AFR-specific freq of 8.5% correctly marks it as a known African founder
      mutation — preventing false "novel pathogenic variant" classification
      that leads to unnecessary workup and delayed correct diagnosis.
    """


class DiseaseScore(BaseModel):
    disease: str
    confidence: float             # 0.0 – 100.0
    african_relevance: bool
    hpo_codes: list[str]          # HPO codes from request matching this disease
    gnomad_boosted: bool = False  # True if gnomAD AFR freq lifted this prediction


class PredictResponse(BaseModel):
    predictions: list[DiseaseScore]
    model_version: str
    gnomad_enriched: bool = False  # True if gnomad_afr_freq was present in request
