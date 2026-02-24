# GenRARE ML Service

> **⚠️ CLINICAL DISCLAIMER:** This service is a **research prototype** trained on synthetic data. Its predictions are not validated for clinical use and must **never** be used as the sole basis for medical decisions. All outputs must be reviewed by a qualified clinician or geneticist.

FastAPI service providing Random Forest-based rare genetic disease prediction for African populations. Runs as an isolated Python microservice alongside the Express API backend, called in parallel with Claude AI on every diagnostic request.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Repository Structure](#2-repository-structure)
3. [How It Works — End to End](#3-how-it-works--end-to-end)
4. [The Training Data](#4-the-training-data)
5. [Training Pipeline](#5-training-pipeline)
6. [API Reference](#6-api-reference)
7. [Confidence Score Interpretation](#7-confidence-score-interpretation)
8. [Current Limitations](#8-current-limitations)
9. [What Is Missing for a Complete Working ML Model](#9-what-is-missing-for-a-complete-working-ml-model)
10. [How to Improve This Model — Roadmap](#10-how-to-improve-this-model--roadmap)
11. [Local Development](#11-local-development)
12. [Deployment on Render](#12-deployment-on-render)
13. [Updating the Model Without Redeploying](#13-updating-the-model-without-redeploying)
14. [Integration with genrare-api](#14-integration-with-genrare-api)

---

## 1. Overview

### What It Does

The GenRARE ML service accepts a list of Human Phenotype Ontology (HPO) codes observed in a patient and returns the top 5 most likely rare genetic diseases along with a confidence score and an African-population relevance flag.

It runs **in parallel** with Claude AI inside the `/api/ai/diagnose` endpoint. Where Claude provides clinical reasoning and narrative justification, this ML service provides a second, independent statistical signal based purely on phenotype-to-disease mapping learned from the disease atlas CSV.

### Architecture Position

```
Frontend (React) ──→ Express API ──→ genrare-ml  /predict    (ML signal)
                              └───→ Claude AI     /api/ai/diagnose  (LLM signal)

Results merged in Express:
  Claude result only  → tagged AI_LLM
  ML result only      → tagged ML_MODEL
  Both name same disease → upgraded to COMBINED (highest confidence signal)
```

### Technology Stack

| Component | Technology | Why |
|---|---|---|
| Web framework | FastAPI | Async, auto-docs at `/docs`, Pydantic validation |
| ML algorithm | Random Forest (scikit-learn) | Interpretable, handles binary feature spaces, no GPU needed |
| Model persistence | joblib | Fast serialisation, compatible with Render persistent disk |
| Feature space | HPO binary vectors | Standardised clinical phenotype language |
| Training data | Synthetic (derived from `disease_atlas.csv`) | No real patient data available yet |
| Deployment | Render Starter ($7/mo) | No cold starts, persistent disk for `.joblib` file |

---

## 2. Repository Structure

```
genrare-ml/
├── app/
│   ├── __init__.py           Empty module marker
│   ├── main.py               FastAPI app — lifespan startup, /health, /predict
│   ├── schemas.py            Pydantic models: PredictRequest / DiseaseScore / PredictResponse
│   ├── predictor.py          All ML logic: CSV parsing, synthetic data, RF training, predict
│   └── data/
│       ├── disease_atlas.csv  59 African rare diseases with HPO codes and metadata
│       ├── rf_model.joblib    Trained RF model (generated at startup, persisted on Render disk)
│       └── hpo_index.json     HPO code → feature index mapping (generated alongside model)
├── requirements.txt          Python dependencies (FastAPI, uvicorn, scikit-learn, numpy, joblib)
├── render.yaml               Render deployment config (Starter plan, persistent disk mount)
├── .gitignore                Excludes .joblib, .json (generated at runtime)
└── README.md                 This file
```

**Runtime-generated files (not committed to git):**
- `app/data/rf_model.joblib` — trained classifier + disease label list
- `app/data/hpo_index.json` — HPO code → feature index mapping

These are regenerated automatically from the CSV on first cold start, then cached to Render's persistent disk so subsequent restarts load in ~50ms instead of retraining.

---

## 3. How It Works — End to End

### Startup Sequence

```
1. FastAPI lifespan hook fires (on uvicorn start)
2. predictor.load_or_train() is called
3. Parse disease_atlas.csv:
   → extract HPO codes per disease
   → set african_relevance flag per disease (keyword match on prevalence data)
4. Check if rf_model.joblib + hpo_index.json already exist on disk:
   → YES: load them                             (~50ms, Render persistent disk)
   → NO:  build feature index
          → generate 1,710 synthetic training samples
          → train RandomForestClassifier(n_estimators=200)
          → save rf_model.joblib + hpo_index.json (~5–8 seconds, first deploy only)
5. Globals set: model, hpo_to_idx, idx_to_disease, disease_hpo_map
6. Service ready — logs "Model ready ✓"
```

### Prediction Sequence

```
POST /predict { "symptoms": ["HP:0001903", "HP:0002932"] }
  ↓
1. Pydantic validates request (symptoms list required)
2. predictor.predict(hpo_codes, top_k=5)
3. Build binary feature vector:
   - vec = zeros(79)
   - for each HPO code in request: vec[hpo_to_idx[code]] = 1.0
   - unknown HPO codes silently skipped
4. model.predict_proba(vec) → array of shape (57,)
5. Sort descending, take top 5 where confidence ≥ 1.0%
6. For each result: find matching HPO codes = (input ∩ disease HPO set)
7. Return list of DiseaseScore objects
```

### Feature Vector Example

Input: `["HP:0001903", "HP:0002932"]` (Anemia, Pain)

```
79-dimensional binary vector:
[ 0, 0, 0, 1, 0, ..., 0, 1, 0, ..., 0 ]
              ↑                ↑
         HP:0001903        HP:0002932
         (index 3)         (index 57, example)
```

---

## 4. The Training Data

### Source: `disease_atlas.csv`

A curated dataset of 59 rare genetic diseases with particular relevance to sub-Saharan African populations, compiled from WHO Regional Office for Africa, published genomics literature, and African population genetics studies.

| Column | Content |
|---|---|
| `Disease Name` | Display name (used as class label in training) |
| `Target Gene & Chromosome` | HGNC gene symbol and chromosomal locus |
| `Key African Variant/Subtype` | The specific allele variant most prevalent in African populations |
| `Prevalence/Incidence Stats` | Population frequency data (used for `african_relevance` flag) |
| `Phenotype/Symptoms (HPO Terms)` | Comma-separated HPO codes with term names |
| `The Diagnosis Gap` | Why this disease is typically missed or misdiagnosed in African clinical settings |
| `Primary Citation/Source` | Academic citation |

### Statistics

```
Rows in CSV:              59 diseases
Diseases with HPO codes:  57 (2 have no parseable HPO)
Unique HPO codes:         79
Average HPO codes/disease: 3.05
Minimum HPO codes:        3 (G6PD Deficiency and most diseases)
Maximum HPO codes:        4 (Type 2 Diabetes Mellitus)
Training samples total:   57 × 30 = 1,710 rows
Feature vector size:      79 dimensions
```

### African-Relevance Flag

`african_relevance: true` is set when the disease's prevalence string contains any of: `"africa"`, `"nigeria"`, `"ghana"`, `"kenya"`, `"south africa"`, `"%"`, `"per"`. This is a keyword heuristic — see [Limitation #9](#limitation-9-african-relevance-is-a-keyword-heuristic).

### Sample Diseases in the Atlas

| Disease | Gene | HPO Codes | Key African Variant |
|---|---|---|---|
| Sickle Cell Disease | HBB | HP:0001903, HP:0002932, HP:0001977 | rs334 (Glu6Val) |
| G6PD Deficiency | G6PD | HP:0000952, HP:0001890, HP:0001876 | G6PD A- (rs1050828) |
| Oculocutaneous Albinism | OCA2 | HP:0001010, HP:0000639, HP:0000486 | 2.7kb Deletion |
| Spinal Muscular Atrophy | SMN1 | HP:0001252, HP:0001290, HP:0001269 | Non-deletion variants |
| Beta Thalassemia | HBB | HP:0001903, HP:0004421, HP:0001875 | IVS-I-5 G>C |
| Gaucher Disease Type 1 | GBA | HP:0001433, HP:0001744, HP:0001873 | L444P |

### Most Overlapping Disease Pairs

These disease pairs share all 3 of their HPO codes — the model cannot distinguish them from phenotype alone:

| Disease A | Disease B | Shared HPO Codes |
|---|---|---|
| Sickle Cell Disease | Hemoglobin SC Disease | 3 (100%) |
| Sickle Cell Disease | Sickle Cell Disease (HbSS) | 3 (100%) |
| Spinal Muscular Atrophy | Spinal Muscular Atrophy (SMA) | 3 (100%) |
| Beta Thalassemia | Alpha Thalassemia | 3 |
| Beta Thalassemia | Hereditary Spherocytosis | 3 |

---

## 5. Training Pipeline

### Synthetic Data Generation

Because no real patient phenotype data is available, training samples are generated algorithmically from the disease definitions in the CSV:

```
For each of the 57 diseases, generate 30 synthetic patient records:
  1. Start with the full canonical HPO vector for that disease
  2. Add random noise (≈10% of HPO codes from other diseases)
     → Simulates co-morbid or incidental findings
  3. Randomly DROP some base codes (0 to n/3 of the disease's own codes)
     → Simulates incomplete clinical picture, early presentation
  4. Vectorise the resulting HPO set into a binary 79-dimensional vector
  5. Label the vector with the disease index

Result: 1,710 training rows, each slightly different from the canonical definition
```

**Why this partially works:** Random Forest learns that certain HPO combinations are statistically correlated with certain diseases, even when some codes are missing or extras are present.

**Why this is insufficient:** See [Limitation #1](#limitation-1-synthetic-training-data-critical).

### Random Forest Configuration

```python
RandomForestClassifier(
    n_estimators=200,       # 200 independent decision trees, votes averaged
    max_depth=None,         # Trees grow to full depth
    min_samples_split=2,    # Split on as few as 2 samples
    n_jobs=-1,              # All CPU cores used in parallel
    random_state=42,        # Reproducible training
    class_weight="balanced" # Equal weight per class despite equal class sizes
)
```

**Why Random Forest was chosen:**
- Handles binary/sparse feature spaces without normalisation
- `predict_proba()` gives a confidence value per class
- No GPU required — trains in under 10 seconds on any CPU
- Inherently resistant to overfitting via averaging
- Feature importance is extractable for interpretability

### Persistence Format

```
rf_model.joblib → {
    "model":    <RandomForestClassifier trained object>,
    "diseases": ["Sickle Cell Disease", "G6PD Deficiency", ..., "Type 2 Diabetes"]
}

hpo_index.json → {
    "HP:0000272": 0,
    "HP:0000486": 1,
    ...
    "HP:0012378": 78
}
```

On Render Starter, both files are mounted to a persistent 1GB disk at `/opt/render/project/src/app/data`. They survive container restarts and code deployments.

---

## 6. API Reference

### `GET /health`

Returns model status. Called by genrare-api as a keep-alive ping and health check.

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "n_diseases": 57,
  "n_hpo_features": 79,
  "model_version": "rf-v1.0-synthetic"
}
```

### `POST /predict`

Predict diseases from HPO phenotype codes.

**Request body:**
```json
{
  "symptoms": ["HP:0001903", "HP:0002932", "HP:0001977"],
  "patient_sex": "M",
  "age_group": "pediatric"
}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `symptoms` | `string[]` | ✅ | HPO codes, e.g. `"HP:0001903"`. Unknown codes are silently ignored. |
| `patient_sex` | `"M" \| "F" \| "Other"` | ❌ | Accepted but **not yet used** in prediction logic (see Limitation #3) |
| `age_group` | `"pediatric" \| "adult"` | ❌ | Accepted but **not yet used** in prediction logic (see Limitation #3) |

**Response:**
```json
{
  "predictions": [
    {
      "disease": "Sickle Cell Disease",
      "confidence": 89.2,
      "african_relevance": true,
      "hpo_codes": ["HP:0001903", "HP:0002932", "HP:0001977"]
    },
    {
      "disease": "Beta Thalassemia",
      "confidence": 34.1,
      "african_relevance": true,
      "hpo_codes": ["HP:0001903"]
    }
  ],
  "model_version": "rf-v1.0-synthetic"
}
```

| Field | Type | Description |
|---|---|---|
| `disease` | `string` | Disease name from disease_atlas.csv |
| `confidence` | `float` | 0.0–100.0 (`predict_proba × 100`) |
| `african_relevance` | `bool` | True if disease has African prevalence data in atlas |
| `hpo_codes` | `string[]` | Subset of input codes that match this disease's HPO signature |

**Interactive Swagger UI:** `http://localhost:8000/docs` (auto-generated by FastAPI).

---

## 7. Confidence Score Interpretation

> **This is the most important section for anyone reviewing results in a clinical context.**

### What the Score Represents

The confidence score is `predict_proba(X)[disease_index] × 100`. It is the **proportion of 200 decision trees that voted for that disease class**. It is not a calibrated probability.

| Score Range | Interpretation |
|---|---|
| ≥ 70% | **HIGH** — Strong phenotype match with the disease training profile. Prioritise investigation. |
| 40–69% | **MEDIUM** — Meaningful phenotype overlap. Include in differential diagnosis. |
| 10–39% | **LOW** — Some HPO overlap, but not discriminating. Consider only after common differentials excluded. |
| < 10% | **NOISE** — Likely spurious. Many diseases share generic HPO codes (e.g., HP:0001876 Splenomegaly). |

### What the Score Does NOT Mean

- ❌ It is **not** the probability the patient has this disease
- ❌ A 90% score does not mean 90% chance of diagnosis
- ❌ Scores are **not comparable across different prediction calls** — they are relative to the current HPO input
- ❌ Scores are **inflated** because training data is synthetic and the model overfits to disease definitions
- ❌ The score has **no population prevalence prior** — a 0.001% prevalence disease can outscore a 2% prevalence disease

### Score Inflation

Because every training sample is derived from a disease's own HPO codes, the model's internal patterns are very similar to what it will see at prediction time. This causes high confidence even on weak partial matches. **Always treat scores as relative rankings within a single prediction call, not absolute diagnostic probabilities.**

---

## 8. Current Limitations

These are honest, fully documented limitations. Understanding them is essential before deploying to any real-world clinical context.

---

### Limitation 1: Synthetic Training Data (Critical)

**The problem:** The model was trained entirely on algorithmically-generated data derived from disease definitions — not real patient records. Every "patient" in the training set is a programmatically perturbed version of a disease's own HPO signature. **Zero real patients were used.**

**Impact:**
- The model learns disease *definitions*, not disease *presentations*
- It cannot learn the vast phenotypic variation between patients with the same disease
- It performs well on textbook cases and poorly on atypical presentations
- Confidence scores are overinflated because test-time inputs resemble training patterns
- No unbiased accuracy estimate exists — train and test data come from the same generator

**Real-world significance:** A real 8-year-old with Sickle Cell Disease does not present with all three HPO codes perfectly listed. They may present primarily with a painful crisis (HP:0002932), have a mild anaemia not flagged (HP:0001903 absent), and have a febrile episode instead. The model trained on perfect synthetic vectors struggles with this.

---

### Limitation 2: Severely Sparse Feature Space

**The problem:** The HPO ontology contains ~18,000 active terms. Our model uses only 79 — those that happen to appear in `disease_atlas.csv`. That is **0.4% of the available clinical vocabulary**.

**Impact:**
- Any HPO code entered by a clinician that is not in our 79 is **silently ignored**
- A patient with HP:0002076 (Migraine), HP:0002315 (Headache), HP:0001250 (Seizures) — none of which are in our set — provides zero signal
- Real clinical HPO annotations use hundreds of terms; our model only hears 79

**Example:**
```
Patient entered codes: HP:0001250 (Seizures) → NOT in our 79 → ignored
                       HP:0001290 (Developmental delay) → IN our 79 → used
                       HP:0002187 (Intellectual disability) → NOT in our 79 → ignored
Model sees:            Only 1 of 3 symptoms
```

---

### Limitation 3: Age and Sex Are Accepted But Not Used

**The problem:** `patient_sex` and `age_group` fields are in the Pydantic schema but are **never passed to `predictor.predict()`**. They have no effect on output.

**Impact:**
- X-linked diseases (G6PD Deficiency, Duchenne Muscular Dystrophy, Fabry Disease) are not deprioritised for female patients
- Paediatric-onset vs adult-onset conditions are indistinguishable
- Submitting sex=F for a known X-linked recessive condition still returns it ranked highly

---

### Limitation 4: Binary Features — Severity Is Not Encoded

**The problem:** Every HPO code is encoded as 0 (absent) or 1 (present). Whether a symptom is MILD or SEVERE is lost.

**Impact:**
- `HP:0001903 Severe Anemia` and `HP:0001903 Mild Anemia` are treated identically
- Severe anaemia strongly suggests haematological disease; mild incidental anaemia is non-specific
- A patient where anaemia is the chief complaint looks identical to one where it's a minor co-finding

---

### Limitation 5: No HPO Ontology Traversal

**The problem:** HPO is a hierarchical ontology. `HP:0001903 (Anemia)` is a child of `HP:0001877 (Abnormality of erythrocytes)`, which is a child of `HP:0001871 (Abnormality of blood)`. The model treats each HPO term as a completely independent, unrelated feature.

**Impact:**
- Entering a parent term (e.g., HP:0001871) does not match diseases annotated with child terms (e.g., HP:0001903)
- Entering a child term not in our 79 loses the signal of its parent — even if the parent is in our set
- Phenotypically similar diseases that differ only by ontology depth appear as unrelated to the model

---

### Limitation 6: High Phenotypic Overlap Between Closely Related Diseases

Since most diseases in the atlas have only 3 HPO codes, and several pairs share all 3, the model **cannot distinguish them from phenotype data alone**.

Confirmed pairs with 100% HPO overlap:

| Pair | Shared HPO Codes |
|---|---|
| Sickle Cell Disease ↔ Hemoglobin SC Disease | 3 of 3 (identical) |
| Sickle Cell Disease ↔ Sickle Cell Disease (HbSS) | 3 of 3 (identical) |
| Spinal Muscular Atrophy ↔ Spinal Muscular Atrophy (SMA) | 3 of 3 (identical) |

For these pairs, whichever disease happened to dominate its HPO cluster in training will consistently outrank the other — creating a systematic bias that cannot be fixed without either more HPO codes per disease or genomic variant data.

---

### Limitation 7: Very Small Training Set with No Validation

**Numbers:**
- 57 classes × 30 synthetic samples = **1,710 training rows**
- **79 features**
- **No train/test split** — the model is evaluated on data generated by the same process that generated training data
- **No cross-validation** — there is no reliable accuracy estimate

This is one of the smallest imaginable training sets for a 57-class classifier. A deep learning model would need thousands of real examples per class. The Random Forest is chosen precisely because it can function with tiny datasets — but "function" here means "produce some output", not "be clinically accurate."

---

### Limitation 8: No Negative Training Examples

**The problem:** Every training row is a positive example for exactly one disease. The model has never seen "this HPO profile definitively excludes Disease X."

**Impact:**
- The model cannot learn clinical exclusion criteria
- It cannot flag when a symptom combination is contradictory or rules out a disease
- Negative learning (contra-indicators) requires real patient data with confirmed-negative diagnoses

---

### Limitation 9: African-Relevance Is a Keyword Heuristic

**The problem:** `african_relevance: true` is flagged when the disease's prevalence string contains `"africa"`, `"nigeria"`, `"ghana"`, `"kenya"`, `"south africa"`, `"%"`, or `"per"`.

**False positives:**
- Any disease with prevalence phrased as "1 in 10,000 per year" triggers `"per"` → marked African-relevant regardless of actual geographic distribution
- "1 in 3,574 (Black SA Data)" hits both `"per"` and `"south africa"` — correctly
- "0.01% globally" hits `"%"` — incorrectly

**What this flag actually means:** "This disease appears in our Africa-focused dataset and has some prevalence text." It does not mean the disease is more common in Africa than elsewhere.

---

### Limitation 10: No Temporal or Progression Features

**The problem:** Genetic diseases evolve over years. A patient's phenotype at age 2 looks completely different from age 20. The model has no concept of onset age, symptom duration, or progression.

**Impact:**
- A 2-year-old and a 22-year-old with the same HPO codes get identical predictions
- Early-stage presentations (before hallmark symptoms appear) score poorly
- Slowly progressive conditions (e.g., Gaucher Type 1) are recognised late in disease course

---

## 9. What Is Missing for a Complete Working ML Model

This section describes the gap between the current prototype and a clinically meaningful, deployable ML system. Items are ordered by impact on predictive accuracy.

---

### Missing #1: Real Patient Training Data

**This is the most impactful gap.** Without real patient records, the model is fundamentally limited to recognising disease definitions.

**Existing publicly available sources:**

| Source | Content | Access |
|---|---|---|
| **HPO Annotation Database** (`phenotype.hpoa`) | 350,000+ disease-phenotype annotations across 8,000+ diseases | Free download at `hpo.jax.org/data/annotations` |
| **Orphanet** | Rare disease registry, phenotype annotations, prevalence data | Free XML API at `orphadata.com` |
| **ClinVar** | Genomic variant-phenotype-disease associations | Free download at `ncbi.nlm.nih.gov/clinvar` |
| **OMIM** | Definitive disease-gene-phenotype mappings | Free API for research; licenced for commercial use |
| **H3Africa Consortium** | African genomic cohort data | Application-based access |
| **UK Biobank** | Large-scale genotype-phenotype data | Research access |
| **GenRARE internal cases** | Real confirmed cases entered by clinicians | Requires consent framework and IRB approval |

The `phenotype.hpoa` file alone replaces the entire current training dataset with real data covering 8,000 diseases and 7,500 HPO features — a 140× improvement in disease coverage and a 95× improvement in feature coverage.

---

### Missing #2: Full HPO Feature Space (79 → ~7,500 features)

The JAX HPO disease annotations use approximately 7,500 unique HPO terms. Expanding the feature vector from 79 to 7,500 dimensions would enable:
- Recognition of rare, disease-specific symptoms that are currently invisible
- Discrimination between diseases that share common HPO codes but differ in rare ones
- Clinicians entering any standard HPO code and getting a meaningful signal

This change requires no algorithm change — just a larger `hpo_index.json` and larger feature vectors.

---

### Missing #3: HPO Ontology Traversal (Semantic Matching)

The official HPO ontology file (`hp.obo`) is freely available at `hpo.jax.org`. Integrating it via the `pronto` Python library enables:

- **Ancestor expansion:** Entering HP:0001871 (Abnormality of blood) matches all descendant terms including HP:0001903 (Anemia)
- **Semantic similarity scoring:** Distance between patient HPO profile and disease HPO profile via Resnik/Lin similarity
- **Fuzzy matching:** Partial overlap at different ontology depths scored proportionally

This transforms the model from a lexical matching exercise into a biologically-informed similarity computation.

---

### Missing #4: Proper Statistical Validation

A clinically deployable model requires:

| Requirement | Current Status | What Is Needed |
|---|---|---|
| Train/test split | ❌ Not done | Withheld test set, never seen during training |
| Cross-validation | ❌ Not done | k-fold CV with k≥5, report mean ± std accuracy |
| Per-disease sensitivity | ❌ Unknown | Sensitivity and specificity for each of 57 diseases |
| AUC-ROC per class | ❌ Unknown | Discriminative ability per disease |
| Calibration curve | ❌ Unknown | Whether 80% confidence actually corresponds to 80% real-world probability |
| Prospective validation | ❌ Not started | Predictions tested against real confirmed diagnoses from clinicians |

Without these, there is no honest number to report when asked "how accurate is your ML model?" The answer is currently "we don't know."

---

### Missing #5: Calibrated, Population-Weighted Confidence Scores

Raw `predict_proba()` output does not account for disease prevalence. Sickle Cell Disease at 2–3% of Nigerian newborns should have a much higher posterior probability than a 1-in-100,000 lysosomal storage disorder, even if both match the HPO input equally.

**What is needed:** A Bayesian prior calibration layer that multiplies the raw probability by disease prevalence in the target population, then renormalises. The `disease_atlas.csv` prevalence column is the starting point for this data.

---

### Missing #6: Genomic Variant Integration in ML Layer

When a gene + variant is known (e.g., HBB p.Glu6Val submitted with the genomic data), the ML service should short-circuit to near-certainty for the associated disease. Currently, genomic data is handled exclusively by Claude AI. The ML service ignores it entirely.

**What is needed:** A lookup table mapping (gene, variant) → disease with confidence 99%, checked before running the RF prediction.

---

### Missing #7: Age/Sex/Ethnicity Stratification

Three features that should influence every prediction:
- **Sex:** Binary factor for X-linked disease penetrance
- **Age of onset:** HPO onset qualifiers (`HP:0003577 Congenital`, `HP:0003623 Neonatal`, `HP:0011463 Childhood`) encode this
- **Ethnicity/geography:** A West African patient vs an East African patient has different disease priors (sickle cell, G6PD, malaria comorbidities)

---

### Missing #8: A Feedback Loop and Active Learning Pipeline

Every confirmed diagnosis entered into GenRARE is a gold-standard training example. Without a pipeline to capture these for retraining, the model never improves from real-world use.

**What is needed:**
1. Consent framework for using anonymised case data for model training
2. An IRB/ethics approval for the institution
3. A `training_queue` table in the Prisma DB — populated when a case is closed with a confirmed diagnosis
4. A monthly retraining job that pulls from this queue, merges with existing training data, retrains, evaluates on holdout, and replaces the model only if performance improves
5. Model versioning: `rf-v1.0-synthetic` → `rf-v2.0-hybrid` → `rf-v3.0-real`

---

## 10. How to Improve This Model — Roadmap

These phases are ordered by effort and impact. Each is independent — Phase 2 can be started without completing Phase 1.

---

### Phase 1 — Better Data (Highest Impact, ~1 Week)

> Expected improvement: 5–15× increase in real-world accuracy with zero algorithm changes.

**Step 1: Integrate JAX HPO Disease Annotations**

```bash
wget "https://data.monarchinitiative.org/latest/phenotype.hpoa" -O app/data/phenotype.hpoa
```

Parse `phenotype.hpoa` to replace synthetic training data with 350,000 real disease-phenotype annotations. Keep `disease_atlas.csv` as the **Africa-specific annotation layer** — its variant and gap data has no equivalent in JAX.

**Step 2: Add Orphanet Prevalence Data**

Use the Orphanet XML prevalence dataset to replace the keyword heuristic for `african_relevance` with actual numeric frequency values per disease per region.

**Step 3: Enable Internal Case Data Collection**

Add to the Prisma schema:
```prisma
model TrainingCandidate {
  id           String   @id @default(cuid())
  caseId       String
  hpoCodes     String[]
  confirmedDx  String
  addedAt      DateTime @default(now())
  usedInTrain  Boolean  @default(false)
}
```

Populate this table when a clinician marks a case `COMPLETE` with a confirmed `topDiagnosis`. Build a monthly retraining script that pulls from this table.

---

### Phase 2 — Better Features (High Impact, ~2–3 Days)

> Expected improvement: Materially better discrimination on atypical presentations.

**Improvement A: HPO Ontology Propagation**

Expand each patient's HPO list to include ancestor terms before vectorising:

```bash
pip install pronto
```

```python
import pronto
hp = pronto.Ontology.from_obo_library("hp.obo")

def propagate_terms(hpo_codes: list[str]) -> list[str]:
    expanded = set(hpo_codes)
    for code in hpo_codes:
        term = hp.get(code)
        if term:
            for anc in term.superclasses(with_self=False):
                expanded.add(anc.id)
    return list(expanded)
```

Call `propagate_terms()` before `_vectorise()` in `predict()`. Single-line addition, transforms semantic matching ability.

**Improvement B: Severity-Weighted Encoding**

Change the feature vector from binary `{0, 1}` to continuous `{0.0, 0.33, 0.66, 1.0}`:

```
Not observed → 0.00
MILD         → 0.33
MODERATE     → 0.66
SEVERE       → 1.00
```

Update `PredictRequest` in `schemas.py` to accept `symptoms` as `list[dict]` with `hpo_code` + `severity`, and update `genrare-api/src/services/mlService.ts` to pass severity from the case symptom records.

**Improvement C: Age and Sex as Model Features**

Append 3 binary dimensions to the end of the HPO vector:

```
Feature N+1: is_pediatric (age < 18) → 1.0 or 0.0
Feature N+2: is_male                 → 1.0 or 0.0
Feature N+3: is_female               → 1.0 or 0.0
```

Retrain with these features. The Random Forest will learn X-linked disease association with male sex and paediatric-onset patterns automatically.

**Improvement D: Population Frequency Prior (Bayesian Calibration)**

After `predict_proba()`, scale scores by disease prevalence in target population then renormalise:

```python
AFRICAN_PRIORS = {
    "Sickle Cell Disease": 0.025,    # 2.5% of Nigerian newborns
    "G6PD Deficiency": 0.175,         # 17.5% general West African population
    "Oculocutaneous Albinism": 0.0006, # 1 in 1,755
    # ... one entry per disease from disease_atlas.csv prevalence column
}

def apply_prior(proba: np.ndarray, diseases: list[str]) -> np.ndarray:
    adjusted = proba.copy()
    for i, disease in enumerate(diseases):
        prior = AFRICAN_PRIORS.get(disease, 1e-5)
        adjusted[i] *= prior
    total = adjusted.sum()
    return adjusted / total if total > 0 else proba
```

This produces population-calibrated probabilities that are more meaningful to a clinician than raw tree-vote counts.

---

### Phase 3 — Better Algorithm (Medium Impact, ~3–5 Days)

> Expected improvement: Better discrimination between phenotypically overlapping diseases.

**Improvement E: XGBoost Replacement**

XGBoost consistently outperforms Random Forest on tabular binary classification tasks, especially with sparse features:

```bash
pip install xgboost
```

```python
from xgboost import XGBClassifier
clf = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    eval_metric="mlogloss",
    tree_method="hist",  # fast CPU training
    use_label_encoder=False,
)
```

Drop-in replacement for `RandomForestClassifier` — no schema changes required.

**Improvement F: Phenotype Similarity Pre-scoring (Jaccard)**

Before ML prediction, compute direct HPO set overlap between patient and each disease:

```python
def jaccard_similarity(patient: set, disease: set) -> float:
    if not patient and not disease:
        return 0.0
    return len(patient & disease) / len(patient | disease)
```

Use this as a blend weight: `final_score = 0.7 × ml_confidence + 0.3 × jaccard × 100`. Diseases with zero Jaccard overlap are filtered out entirely — eliminating pure noise results.

**Improvement G: Multi-output for Comorbid Conditions**

African patients frequently have multiple concurrent conditions (e.g., Sickle Cell Disease + G6PD Deficiency + Malaria). A multi-label classifier (`MultiOutputClassifier`) would flag these simultaneously rather than forcing a single-label ranking.

---

### Phase 4 — Clinical Validation (Required Before Any Production Use)

> No code. Pure process. This is non-negotiable for clinical safety.

1. **Ethics approval** — Any real patient data used for training requires IRB/ethics committee approval from the host institution
2. **Prospective study design** — Define a validation cohort and evaluation criteria *before* looking at results
3. **Blinded clinician evaluation** — Clinicians evaluate predictions without seeing the ML confidence score; compare to their own differential
4. **Per-disease performance table** — Published sensitivity, specificity, PPV, NPV for each of the 57 diseases
5. **Failure mode analysis** — Document which cases the model systematically gets wrong and why
6. **Regulatory registration** — AI clinical decision support software requires regulatory registration in most African jurisdictions (NAFDAC in Nigeria, SAHPRA in South Africa, etc.)

---

## 11. Local Development

### Prerequisites

- Python 3.11+

### Setup

```bash
cd genrare-ml

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the service (trains model on first run, ~5 seconds)
uvicorn app.main:app --reload --port 8000
```

### First Start Output

```
INFO  genrare.api: Loading GenRARE ML model…
INFO  genrare.predictor: Generating synthetic training data…
INFO  genrare.predictor: Training RF on 1710 samples × 79 features, 57 classes
INFO  genrare.predictor: Training complete
INFO  genrare.predictor: Model saved to app/data/rf_model.joblib
INFO  genrare.api: Model ready ✓
```

### Subsequent Starts (Model Cached)

```
INFO  genrare.predictor: Model loaded from app/data/rf_model.joblib
INFO  genrare.api: Model ready ✓
```

### Test Requests

```bash
# Health check
curl http://localhost:8000/health

# Predict Sickle Cell Disease (classic presentation)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "symptoms": ["HP:0001903", "HP:0002932", "HP:0001977", "HP:0001876"],
    "patient_sex": "M",
    "age_group": "pediatric"
  }'
# Expected: Sickle Cell Disease ~85-90% confidence

# Interactive Swagger UI
open http://localhost:8000/docs
```

### Force Model Retrain

```bash
rm app/data/rf_model.joblib app/data/hpo_index.json
uvicorn app.main:app --port 8000
# Retrains automatically
```

---

## 12. Deployment on Render

### Why Render Starter ($7/mo)?

| Feature | Free Tier | Starter Tier |
|---|---|---|
| Sleep after inactivity | Sleeps after 15 min | Always on |
| Cold start time | 30–60 seconds | < 1 second |
| Persistent disk | No | 1GB included |
| Model survives restart | Retrains every time | `.joblib` persisted |
| Monthly cost | $0 | $7 |

For testers, a 60-second cold start makes the app feel broken. Starter eliminates this. Persistent disk means the `.joblib` survives container updates — only the very first deploy ever trains from scratch.

### Step-by-Step Deployment

**1. Sign up at `render.com`, connect GitHub**

**2. New → Web Service → Connect `genrare-ml` repo**

Select the **Starter** plan.

**3. Render auto-detects `render.yaml`**

Verify the config shows:

```yaml
services:
  - type: web
    name: genrare-ml
    runtime: python
    plan: starter
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn app.main:app --host 0.0.0.0 --port $PORT
    disk:
      name: model-storage
      mountPath: /opt/render/project/src/app/data
      sizeGB: 1
    envVars:
      - key: PYTHON_VERSION
        value: "3.11"
```

**4. Click Create Web Service**

Render will:
1. Pull the repo
2. Run `pip install -r requirements.txt` (~60–90s first time)
3. Start `uvicorn`
4. FastAPI lifespan fires → model trains (~5–8s)
5. `.joblib` saved to persistent disk
6. Service ready

**5. Verify deployment**

```bash
curl https://genrare-ml.onrender.com/health
# → {"status":"ok","model_loaded":true,"n_diseases":57,"n_hpo_features":79}
```

**6. Copy the service URL and add to Railway**

In the `genrare-api` Railway project, set environment variable:
```
ML_SERVICE_URL=https://genrare-ml.onrender.com
```

Trigger a Railway redeploy. The Express API will now call both Claude and the ML service in parallel on every `/api/ai/diagnose` request.

### Build and Start Times

| Event | Duration |
|---|---|
| `pip install` (cold build) | 60–90 seconds |
| `pip install` (cached) | ~10 seconds |
| Model training (first deploy) | 5–8 seconds |
| Model load (all subsequent starts) | ~50 milliseconds |

---

## 13. Updating the Model Without Redeploying

**Via Render Shell (immediate, no code push needed):**

```bash
# Render Dashboard → your service → Shell tab
cd /opt/render/project/src/app/data
rm rf_model.joblib hpo_index.json
# Service picks up absence of .joblib on next request and retrains
```

**Via CSV update + code push:**

1. Edit `disease_atlas.csv` (add disease, fix HPO code, etc.)
2. Push to GitHub → Render auto-deploys
3. New container starts, does not find a `.joblib` that matches the new CSV → retrains automatically

> **Note:** Currently there is no hash-check comparing the CSV to the model's training source. To make retraining conditional on CSV changes, store a SHA256 hash of `disease_atlas.csv` in a `model_meta.json` file alongside `.joblib` and compare at startup.

---

## 14. Integration with genrare-api

The ML service is called from `genrare-api/src/services/mlService.ts`:

```typescript
export async function mlPredict(
  hpoCodes: string[],
  patientSex?: string,
  ageGroup?: string
): Promise<MlPrediction[]> {
  // Calls ${ML_SERVICE_URL}/predict
  // AbortSignal.timeout(15000) — 15-second hard timeout
  // Returns [] on any error → graceful degradation
}
```

### Graceful Degradation

If `genrare-ml` is unreachable for any reason (cold start, Render deploy, crash), `mlPredict()` catches the error and returns `[]`. The `/api/ai/diagnose` endpoint continues with Claude-only results tagged `AI_LLM`. Users always see predictions — just without the ML layer when it's unavailable. **The backend never errors due to ML unavailability.**

### Where Results Appear in the UI

- `AIAnalysisTab.tsx` — Each disease hypothesis shows a source badge:
  - `AI` — Claude only
  - `ML` — ML service only
  - `AI + ML` — Both services independently identified this disease (highest confidence signal)

### Environment Variables

| Environment | `ML_SERVICE_URL` value |
|---|---|
| Local development | `http://localhost:8000` |
| Production (Railway calling Render) | `https://genrare-ml.onrender.com` |

Set in `genrare-api/.env` for local dev. Set in Railway environment variables for production.
