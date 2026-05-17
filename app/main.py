import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    DiseaseReasoningOut,
    DiseaseScore,
    PredictRequest,
    PredictResponse,
    ReasonRequest,
    ReasonResponse,
    ReasoningStepOut,
)
from . import clinical_priors, discrimination, ensembl, graph, hgvs, predictor, reasoner, variant_lookup

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("genrare.api")

DATA_DIR = Path(__file__).parent / "data"
CSV_PATH = DATA_DIR / "disease_atlas.csv"
METADATA_PATH = DATA_DIR / "disease_metadata.json"
ANCESTORS_PATH = DATA_DIR / "hpo_ancestors.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading GenRARE ML model…")
    try:
        predictor.load_or_train()
        logger.info("Model ready ✓")
    except Exception as e:
        logger.error(f"Model load/train failed: {e}")
        raise

    logger.info("Building biomedical knowledge graph…")
    try:
        gstats = graph.load(CSV_PATH)
        logger.info(
            "Graph ready ✓  %d phenotypes, %d genes, %d variants, %d diseases, %d edges",
            gstats.n_phenotypes, gstats.n_genes, gstats.n_variants, gstats.n_diseases, gstats.n_edges,
        )
    except Exception as e:
        logger.error(f"Graph build failed: {e}")
        raise

    logger.info("Loading clinical priors (inheritance, onset, ACMG codes, HPO ancestors)…")
    try:
        clinical_priors.load(METADATA_PATH, ANCESTORS_PATH)
        logger.info("Clinical priors ready ✓")
    except Exception as e:
        logger.error(f"Clinical priors load failed: {e}")
        raise

    yield


app = FastAPI(
    title="GenRARE ML Service",
    description="Random Forest classifier for rare genetic disease prediction in African populations",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restricted by Railway API via Bearer auth
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    try:
        gstats = graph.get_stats()
        graph_loaded = True
    except RuntimeError:
        gstats = None
        graph_loaded = False

    return {
        "status": "ok",
        "model_loaded": predictor.model is not None,
        "n_diseases": len(predictor.idx_to_disease),
        "n_hpo_features": len(predictor.hpo_to_idx),
        "model_version": predictor.MODEL_VERSION,
        "gnomad_boost_enabled": True,
        "graph_loaded": graph_loaded,
        "graph_stats": (
            {
                "phenotypes": gstats.n_phenotypes,
                "genes": gstats.n_genes,
                "variants": gstats.n_variants,
                "diseases": gstats.n_diseases,
                "edges": gstats.n_edges,
            }
            if gstats
            else None
        ),
    }


@app.post("/reason", response_model=ReasonResponse)
def reason(request: ReasonRequest):
    """
    Explainable graph traversal: returns ranked diagnoses with full reasoning paths.
    Complements /predict — same inputs, but the answer is grounded in graph
    edges (phenotype → gene → variant → disease) and surfaces *why* each
    rank was chosen.
    """
    if not request.hpo_codes:
        raise HTTPException(status_code=400, detail="hpo_codes is required")

    try:
        graph.get_graph()  # raises if not loaded
    except RuntimeError:
        raise HTTPException(status_code=503, detail="Knowledge graph not ready")

    result = reasoner.reason(
        hpo_codes=request.hpo_codes,
        gnomad_afr_freq=request.gnomad_afr_freq,
        gene_hint=request.gene_hint,
        patient_age_years=request.patient_age_years,
        patient_sex=request.patient_sex,
        top_k=request.top_k,
    )

    return ReasonResponse(
        diagnoses=[
            DiseaseReasoningOut(
                disease=d.disease,
                confidence=d.confidence,
                matched_phenotypes=d.matched_phenotypes,
                matched_via_subsumption=d.matched_via_subsumption,
                path=[
                    ReasoningStepOut(
                        kind=step.kind,
                        id=step.id,
                        label=step.label,
                        relation=step.relation,
                        note=step.note,
                    )
                    for step in d.path
                ],
                ancestry_boosted=d.ancestry_boosted,
                inheritance=d.inheritance,
                age_compatible=d.age_compatible,
                explanation=d.explanation,
                african_relevance=d.african_relevance,
                prevalence=d.prevalence,
                citation=d.citation,
                graph_score=d.graph_score,
            )
            for d in result.diagnoses
        ],
        abstained=result.abstained,
        abstention_reason=result.abstention_reason,
        inputs=result.inputs,
        diagnostic=result.diagnostic,
    )


@app.post("/discriminate")
def discriminate(payload: dict):
    """
    Given a list of disease names (typically the top-K from /reason),
    return per-disease discriminating phenotypes + confirmatory tests +
    a one-line clinician-actionable summary.

    Request: {"diseases": ["Sickle Cell Disease", "Beta Thalassemia", ...]}
    """
    diseases = payload.get("diseases") or []
    if not diseases:
        raise HTTPException(status_code=400, detail="diseases list is required")
    return discrimination.discriminate_top_k(diseases)


@app.get("/atlas/meta")
def atlas_meta():
    """
    Public data-provenance metadata: ontology versions, dataset citations,
    inheritance code legend, and ACMG codes referenced. The frontend renders
    this in the "Data Provenance" panel so any expert can audit our sources.
    """
    return clinical_priors.get_meta()


@app.get("/hgvs/parse")
def hgvs_parse(token: str, validate: bool = False):
    """
    Parse a free-form variant token into a canonical HGVS form + confidence.

    When `validate=true`, the response is enriched with Ensembl VEP results
    (transcript consequences, SIFT/PolyPhen, canonical transcript). VEP is a
    network call (~1-2s); prefer regex-only on every keystroke and validate
    only on submit.
    """
    if not token:
        raise HTTPException(status_code=400, detail="token query param is required")

    parsed = hgvs.parse(token)
    out = {
        "raw": parsed.raw,
        "notation_type": parsed.notation_type,
        "canonical": parsed.canonical,
        "components": parsed.components,
        "confidence": parsed.confidence,
        "explanation": parsed.explanation,
    }

    if validate and parsed.notation_type in ("protein_hgvs", "coding_hgvs"):
        vep = ensembl.vep_hgvs(parsed.canonical)
        if vep:
            # Authoritative validation — upgrade confidence to "high" when
            # Ensembl successfully parsed the notation. This is the diff
            # between regex parsing and real reference-genome validation.
            out["confidence"] = "high"
            out["explanation"] = (
                f"Validated by Ensembl VEP — {vep.get('most_severe_consequence')} "
                f"on {vep.get('canonical_transcript')} ({vep.get('gene_symbol')})"
            )
            out["vep"] = vep
    return out


@app.get("/variant/{rsid}")
def variant(rsid: str):
    """
    Live + curated lookup for one variant. Returns gnomAD population
    frequencies (when available), ClinVar significance, and our atlas's
    ACMG evidence codes + derived classification. The Geneticist Workbench
    panel renders this directly.
    """
    if not rsid:
        raise HTTPException(status_code=400, detail="rsid is required")
    return variant_lookup.lookup_variant(rsid)


@app.get("/eval/report")
def eval_report():
    """
    Returns the latest validation report (`eval/report.json`) — top-K
    accuracy, calibration bins, subgroup parity, ablation deltas. The
    frontend renders this in the Model Performance dashboard.
    """
    import json
    report_path = Path(__file__).parents[1] / "eval" / "report.json"
    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No evaluation report yet. Run `python eval/run_evaluation.py` first.",
        )
    return json.loads(report_path.read_text())


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if not request.symptoms:
        raise HTTPException(status_code=400, detail="symptoms list is required")

    if predictor.model is None:
        raise HTTPException(status_code=503, detail="Model not ready")

    gnomad_enriched = request.gnomad_afr_freq is not None

    if gnomad_enriched:
        logger.info(
            f"[predict] gnomAD enriched — gene={request.gene} "
            f"AFR_freq={request.gnomad_afr_freq:.4f}"
        )

    try:
        results = predictor.predict(
            hpo_codes=request.symptoms,
            top_k=5,
            gene=request.gene,
            gnomad_afr_freq=request.gnomad_afr_freq,
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")

    predictions = [
        DiseaseScore(
            disease=r["disease"],
            confidence=r["confidence"],
            african_relevance=r["african_relevance"],
            hpo_codes=r["hpo_codes"],
            gnomad_boosted=r["gnomad_boosted"],
        )
        for r in results
    ]

    return PredictResponse(
        predictions=predictions,
        model_version=predictor.MODEL_VERSION,
        gnomad_enriched=gnomad_enriched,
    )
