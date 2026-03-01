"""
GenRARE ML Predictor
====================
Trains a Random Forest classifier on synthetic data derived from
the disease_atlas.csv HPO phenotype columns.

On startup:
1. Parse disease_atlas.csv → extract HPO codes + gene data per disease
2. If rf_model.joblib exists → load it (Render persistent disk)
3. Otherwise → generate synthetic training data + train RF + save

/predict:
  Vectorise input HPO codes
  → predict_proba (RF)
  → apply gnomAD AFR frequency boost (if provided)
  → return top-k diseases with gnomad_boosted flag
"""

import csv
import re
import os
import json
import random
import logging
import numpy as np
from pathlib import Path

logger = logging.getLogger("genrare.predictor")

# ─── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "disease_atlas.csv"
MODEL_PATH = BASE_DIR / "data" / "rf_model.joblib"
INDEX_PATH = BASE_DIR / "data" / "hpo_index.json"

# ─── Global state ─────────────────────────────────────────────────────────────

model = None
hpo_to_idx: dict[str, int] = {}
idx_to_disease: dict[int, str] = {}
disease_hpo_map: dict[str, list[str]] = {}     # disease → list of HPO codes
disease_african_relevance: dict[str, bool] = {}
disease_gene_map: dict[str, str] = {}           # disease → primary gene symbol (e.g. "HBB")

MODEL_VERSION = "rf-v1.0-synthetic"

# ─── gnomAD boost constants ────────────────────────────────────────────────────
# Applied when gene + gnomad_afr_freq are provided with a prediction request.

# AFR freq thresholds that determine boost magnitude
_FOUNDER_FREQ_THRESHOLD = 0.05   # ≥5% → known African founder variant, large boost
_COMMON_AFR_THRESHOLD   = 0.01   # ≥1% → present in African population, moderate boost

_FOUNDER_BOOST  = 1.45           # ×1.45 confidence for founder variants (e.g. rs334 8.5%)
_COMMON_BOOST   = 1.25           # ×1.25 for variants common in Africa but not founder
_MAX_CONFIDENCE = 99.0           # Cap — never report 100% from ML


# ─── CSV Parsing ──────────────────────────────────────────────────────────────

def _extract_hpo_codes(hpo_string: str) -> list[str]:
    """Extract HPO:XXXXXXX codes from a comma-separated HPO term string."""
    return re.findall(r"HP:\d{7}", hpo_string)


def _parse_gene_symbol(gene_field: str) -> str:
    """
    Extract just the HGNC gene symbol from the 'Target Gene & Chromosome' column.
    Example: "HBB (Chr 11p15.5)" → "HBB"
    """
    if not gene_field:
        return ""
    # Take the part before the first space or parenthesis
    symbol = re.split(r"[\s(]", gene_field.strip())[0]
    return symbol.upper()


def _load_disease_atlas() -> tuple[
    dict[str, list[str]],   # disease → hpo codes
    dict[str, bool],         # disease → african_relevance
    dict[str, str],           # disease → gene symbol
]:
    """Parse disease_atlas.csv. Returns (disease_map, african_rel, gene_map)."""
    diseases: dict[str, list[str]] = {}
    african_rel: dict[str, bool] = {}
    genes: dict[str, str] = {}

    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("Disease Name", "").strip()
            hpo_str = row.get("Phenotype/Symptoms (HPO Terms)", "")
            prevalence = row.get("Prevalence/Incidence Stats", "").strip().lower()
            gene_field = row.get("Target Gene & Chromosome", "")

            if not name:
                continue

            codes = _extract_hpo_codes(hpo_str)
            if codes:
                diseases[name] = codes
                african_rel[name] = any(
                    kw in prevalence
                    for kw in ["africa", "nigeria", "ghana", "kenya", "south africa", "%", "per"]
                )
                symbol = _parse_gene_symbol(gene_field)
                if symbol:
                    genes[name] = symbol

    return diseases, african_rel, genes


# ─── Training Data Generation ─────────────────────────────────────────────────

def _build_feature_index(disease_map: dict[str, list[str]]) -> dict[str, int]:
    """Build a global HPO index from all HPO codes seen across all diseases."""
    all_hpo = set()
    for codes in disease_map.values():
        all_hpo.update(codes)
    return {code: idx for idx, code in enumerate(sorted(all_hpo))}


def _vectorise(hpo_codes: list[str], hpo_index: dict[str, int]) -> np.ndarray:
    vec = np.zeros(len(hpo_index), dtype=np.float32)
    for code in hpo_codes:
        if code in hpo_index:
            vec[hpo_index[code]] = 1.0
    return vec


def _generate_training_data(
    disease_map: dict[str, list[str]],
    hpo_index: dict[str, int],
    samples_per_disease: int = 30,
    noise_rate: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    For each disease, generate `samples_per_disease` noisy binary vectors.
    Returns X, y (as integer labels), label_names.
    """
    diseases = sorted(disease_map.keys())
    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    rng = random.Random(42)

    for label_idx, disease in enumerate(diseases):
        base_codes = disease_map[disease]
        for _ in range(samples_per_disease):
            # Start with the full HPO vector for this disease
            active = set(base_codes)

            # Add some random noise (false positives from other diseases)
            all_codes = list(hpo_index.keys())
            n_noise = max(1, int(len(base_codes) * noise_rate))
            active.update(rng.sample(all_codes, min(n_noise, len(all_codes))))

            # Randomly drop some known symptoms (incomplete clinical picture)
            if len(active) > 2:
                n_drop = rng.randint(0, max(1, len(base_codes) // 3))
                drop = rng.sample(list(base_codes), min(n_drop, len(base_codes)))
                active -= set(drop)

            vec = _vectorise(list(active), hpo_index)
            X_list.append(vec)
            y_list.append(label_idx)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    return X, y, diseases


# ─── Model Loading / Training ─────────────────────────────────────────────────

def _train_and_save(disease_map: dict[str, list[str]], hpo_index: dict[str, int]) -> object:
    from sklearn.ensemble import RandomForestClassifier  # type: ignore
    import joblib  # type: ignore

    logger.info("Generating synthetic training data…")
    X, y, diseases = _generate_training_data(disease_map, hpo_index, samples_per_disease=30)
    logger.info(f"Training RF on {len(X)} samples × {len(hpo_index)} features, {len(diseases)} classes")

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced",
    )
    clf.fit(X, y)
    logger.info("Training complete")

    # Persist everything
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "diseases": diseases}, MODEL_PATH)
    with open(INDEX_PATH, "w") as f:
        json.dump(hpo_index, f)

    logger.info(f"Model saved to {MODEL_PATH}")
    return clf, diseases


def load_or_train():
    global model, hpo_to_idx, idx_to_disease, disease_hpo_map, disease_african_relevance, disease_gene_map

    disease_map, african_rel, gene_map = _load_disease_atlas()
    disease_hpo_map = disease_map
    disease_african_relevance = african_rel
    disease_gene_map = gene_map

    if MODEL_PATH.exists() and INDEX_PATH.exists():
        try:
            import joblib  # type: ignore
            saved = joblib.load(MODEL_PATH)
            clf = saved["model"]
            diseases = saved["diseases"]
            with open(INDEX_PATH) as f:
                hpo_index = json.load(f)
            logger.info(f"Model loaded from {MODEL_PATH}")
            model = clf
            hpo_to_idx = hpo_index
            idx_to_disease = {i: d for i, d in enumerate(diseases)}
            return
        except Exception as e:
            logger.warning(f"Failed to load saved model, re-training: {e}")

    hpo_index = _build_feature_index(disease_map)
    clf, diseases = _train_and_save(disease_map, hpo_index)
    model = clf
    hpo_to_idx = hpo_index
    idx_to_disease = {i: d for i, d in enumerate(diseases)}


# ─── Prediction ───────────────────────────────────────────────────────────────

def predict(
    hpo_codes: list[str],
    top_k: int = 5,
    gene: str | None = None,
    gnomad_afr_freq: float | None = None,
) -> list[dict]:
    """
    Returns top_k predictions sorted by confidence desc.

    Each result: {
        disease, confidence (0-100), african_relevance, hpo_codes, gnomad_boosted
    }

    gnomAD boosting logic:
    ─────────────────────
    When `gene` and `gnomad_afr_freq` are both provided:

    1. Find all diseases in the atlas whose primary gene matches `gene`
       (e.g. gene="HBB" matches "Sickle Cell Disease", "Beta Thalassemia", etc.)

    2. Apply a confidence multiplier based on AFR frequency:
         AFR freq ≥ 5%  (founder variant)  → ×1.45
         AFR freq ≥ 1%  (common in Africa) → ×1.25
         AFR freq < 1%                     → no boost (genuinely rare in Africa)

    3. Set african_relevance = True for boosted diseases
    4. Set gnomad_boosted = True on boosted results

    WHY THIS IS CORRECT:
      HBB rs334 has global MAF 0.5% but AFR MAF 8.5%. Without this correction,
      the RF score for Sickle Cell Disease is driven only by HPO codes (3 codes
      match), which gives moderate confidence. With the AFR boost applied (×1.45),
      Sickle Cell jumps appropriately to the top of the differential —
      matching the real clinical picture for a West African patient presenting
      with anaemia + pain crises.
    """
    if model is None:
        raise RuntimeError("Model not loaded")

    # ── Step 1: RF prediction ──────────────────────────────────────────────────
    vec = _vectorise(hpo_codes, hpo_to_idx).reshape(1, -1)
    proba = model.predict_proba(vec)[0]  # shape: (n_classes,)

    # Gather more candidates than top_k to allow re-ranking after boost
    n_candidates = min(len(proba), max(top_k * 3, 15))
    top_indices = np.argsort(proba)[::-1][:n_candidates]

    results = []
    for idx in top_indices:
        disease = idx_to_disease.get(int(idx), "Unknown")
        confidence = float(proba[idx]) * 100.0
        if confidence < 1.0:
            continue
        matching_hpo = [c for c in hpo_codes if c in (disease_hpo_map.get(disease) or [])]
        results.append({
            "disease": disease,
            "confidence": confidence,
            "african_relevance": disease_african_relevance.get(disease, False),
            "hpo_codes": matching_hpo,
            "gnomad_boosted": False,
        })

    # ── Step 2: gnomAD AFR frequency boost ────────────────────────────────────
    if gene and gnomad_afr_freq is not None and gnomad_afr_freq > 0:
        gene_upper = gene.strip().upper()

        # Determine boost factor from AFR frequency
        if gnomad_afr_freq >= _FOUNDER_FREQ_THRESHOLD:
            boost = _FOUNDER_BOOST
            logger.info(
                f"[gnomAD] Founder variant detected — gene={gene_upper} "
                f"AFR={gnomad_afr_freq:.3f} → applying ×{boost} boost"
            )
        elif gnomad_afr_freq >= _COMMON_AFR_THRESHOLD:
            boost = _COMMON_BOOST
            logger.info(
                f"[gnomAD] Common AFR variant — gene={gene_upper} "
                f"AFR={gnomad_afr_freq:.3f} → applying ×{boost} boost"
            )
        else:
            boost = 1.0  # Rare in Africa — no boost, no penalty

        if boost > 1.0:
            for r in results:
                disease_gene = disease_gene_map.get(r["disease"], "").upper()
                if disease_gene == gene_upper:
                    original = r["confidence"]
                    r["confidence"] = min(original * boost, _MAX_CONFIDENCE)
                    r["african_relevance"] = True
                    r["gnomad_boosted"] = True
                    logger.debug(
                        f"[gnomAD] Boosted '{r['disease']}': "
                        f"{original:.1f}% → {r['confidence']:.1f}%"
                    )

    # ── Step 3: Re-sort after boost, round, trim ──────────────────────────────
    results.sort(key=lambda x: -x["confidence"])
    for r in results:
        r["confidence"] = round(r["confidence"], 1)

    return results[:top_k]
