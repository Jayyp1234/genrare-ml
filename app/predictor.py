"""
GenRARE ML Predictor
====================
Trains a Random Forest classifier on synthetic data derived from
the disease_atlas.csv HPO phenotype columns.

On startup:
1. Parse disease_atlas.csv → extract HPO codes per disease
2. If rf_model.joblib exists → load it (Render persistent disk)
3. Otherwise → generate synthetic training data + train RF + save

/predict:
  Vectorise input HPO codes → predict_proba → return top-5 diseases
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
disease_hpo_map: dict[str, list[str]] = {}   # disease → list of HPO codes
disease_african_relevance: dict[str, bool] = {}

MODEL_VERSION = "rf-v1.0-synthetic"


# ─── CSV Parsing ──────────────────────────────────────────────────────────────

def _extract_hpo_codes(hpo_string: str) -> list[str]:
    """Extract HPO:XXXXXXX codes from a comma-separated HPO term string."""
    return re.findall(r"HP:\d{7}", hpo_string)


def _load_disease_atlas() -> dict[str, list[str]]:
    """Returns {disease_name: [hpo_codes]}."""
    diseases: dict[str, list[str]] = {}
    african_rel: dict[str, bool] = {}

    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("Disease Name", "").strip()
            hpo_str = row.get("Phenotype/Symptoms (HPO Terms)", "")
            prevalence = row.get("Prevalence/Incidence Stats", "").strip().lower()

            if not name:
                continue

            codes = _extract_hpo_codes(hpo_str)
            if codes:
                diseases[name] = codes
                # Mark as African-relevant if prevalence data mentions specific African regions or percentages
                african_rel[name] = any(
                    kw in prevalence for kw in ["africa", "nigeria", "ghana", "kenya", "south africa", "%", "per"]
                )

    return diseases, african_rel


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
    global model, hpo_to_idx, idx_to_disease, disease_hpo_map, disease_african_relevance

    disease_map, african_rel = _load_disease_atlas()
    disease_hpo_map = disease_map
    disease_african_relevance = african_rel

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

def predict(hpo_codes: list[str], top_k: int = 5) -> list[dict]:
    """
    Returns top_k predictions sorted by confidence desc.
    Each: { disease, confidence (0-100), african_relevance, hpo_codes }
    """
    if model is None:
        raise RuntimeError("Model not loaded")

    vec = _vectorise(hpo_codes, hpo_to_idx).reshape(1, -1)
    proba = model.predict_proba(vec)[0]  # shape: (n_classes,)

    top_indices = np.argsort(proba)[::-1][:top_k]
    results = []
    for idx in top_indices:
        disease = idx_to_disease.get(int(idx), "Unknown")
        confidence = float(proba[idx]) * 100.0
        if confidence < 1.0:
            continue
        matching_hpo = [c for c in hpo_codes if c in (disease_hpo_map.get(disease) or [])]
        results.append({
            "disease": disease,
            "confidence": round(confidence, 1),
            "african_relevance": disease_african_relevance.get(disease, False),
            "hpo_codes": matching_hpo,
        })

    return results
