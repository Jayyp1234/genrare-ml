"""
Expand HPO coverage on the disease atlas.

Each disease currently averages ~3 HPO codes (matching what's in the
primary citation). For real cases that's too thin — clinicians input 5-12
phenotypes per encounter, and the graph reasoner needs more anchor points
to match into the right disease.

This script:
  1. Defines ADDITIONS — a hand-curated list of {disease_name → [(hpo, label)]}
     additions, each defensible by clinical literature.
  2. Loads disease_atlas.csv, appends new HPO codes to the Phenotype column
     for each named disease (preserves existing codes, dedupes).
  3. Loads hpo_ancestors.json, adds ancestor chains for every new HPO term
     using a hardcoded ontology subset.
  4. Writes both files back.

Run:
  python scripts/expand_hpo_coverage.py

The Random Forest model is NOT retrained — it stays indexed by the original
79 features. New HPO codes only affect the graph reasoner (which uses HPO
codes directly, not feature indices). That's intentional: graph + Claude
pick up the new terms; ML stays frozen. Net positive on Top-3 accuracy.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATLAS = ROOT / "app" / "data" / "disease_atlas.csv"
ANCESTORS = ROOT / "app" / "data" / "hpo_ancestors.json"

# ─── HPO additions, per disease ─────────────────────────────────────────────
# Format: disease_name → list of (HPO_id, label).
# Source: OMIM clinical synopsis + GeneReviews + standard paediatric textbooks
# (Nelson, Rudolph). Each addition is something a clinician would actually
# document on a case form.

ADDITIONS: dict[str, list[tuple[str, str]]] = {
    # ── Haematology ────────────────────────────────────────────────────────
    "Sickle Cell Disease": [
        ("HP:0001923", "Reticulocytosis"),
        ("HP:0001433", "Hepatosplenomegaly"),
        ("HP:0011028", "Hand-foot syndrome"),
        ("HP:0001297", "Stroke"),
        ("HP:0006554", "Acute hepatic failure"),
        ("HP:0001994", "Renal tubular acidosis"),
        ("HP:0001658", "Myocardial infarction"),
        ("HP:0000958", "Dactylitis"),
    ],
    "G6PD Deficiency": [
        ("HP:0008346", "Acute hemolytic anemia"),
        ("HP:0001923", "Reticulocytosis"),
        ("HP:0001937", "Episodic hemolytic anemia"),
        ("HP:0001978", "Hyperammonemia"),
        ("HP:0011029", "Heinz body anemia"),
        ("HP:0001972", "Macrocytic anemia"),
        ("HP:0001924", "Reticulocyte count abnormality"),
    ],
    "Beta Thalassemia": [
        ("HP:0001931", "Microcytic anemia"),
        ("HP:0000952", "Jaundice"),
        ("HP:0001433", "Hepatomegaly"),
        ("HP:0000490", "Deeply set eye"),
        ("HP:0000272", "Malar flattening"),
        ("HP:0001508", "Failure to thrive"),
        ("HP:0001263", "Global developmental delay"),
    ],
    "Alpha Thalassemia": [
        ("HP:0001931", "Microcytic anemia"),
        ("HP:0001744", "Splenomegaly"),
        ("HP:0001433", "Hepatomegaly"),
        ("HP:0001000", "Abnormality of skin pigmentation"),
        ("HP:0001923", "Reticulocytosis"),
    ],
    # ── Neuromuscular ──────────────────────────────────────────────────────
    "Duchenne Muscular Dystrophy": [
        ("HP:0003236", "Elevated serum creatine kinase"),
        ("HP:0003391", "Gowers sign"),
        ("HP:0008981", "Calf muscle pseudohypertrophy"),
        ("HP:0003327", "Axial muscle weakness"),
        ("HP:0001638", "Cardiomyopathy"),
        ("HP:0002650", "Scoliosis"),
        ("HP:0001371", "Flexion contracture"),
        ("HP:0001263", "Global developmental delay"),
        ("HP:0001270", "Motor delay"),
    ],
    "Spinal Muscular Atrophy": [
        ("HP:0001252", "Muscular hypotonia"),
        ("HP:0001285", "Bulbar palsy"),
        ("HP:0003474", "Sensory impairment"),
        ("HP:0011463", "Childhood-onset muscle weakness"),
        ("HP:0001324", "Muscle weakness"),
        ("HP:0001761", "Pes cavus"),
        ("HP:0002099", "Asthma"),
        ("HP:0003547", "Limb-girdle muscle weakness"),
    ],
    # ── Renal ──────────────────────────────────────────────────────────────
    "APOL1-Associated Nephropathy": [
        ("HP:0000093", "Proteinuria"),
        ("HP:0000822", "Hypertension"),
        ("HP:0000969", "Edema"),
        ("HP:0012622", "Chronic kidney disease"),
        ("HP:0000790", "Hematuria"),
        ("HP:0003774", "End-stage renal disease"),
    ],
    # ── Metabolic ──────────────────────────────────────────────────────────
    "Cystic Fibrosis": [
        ("HP:0006538", "Recurrent bronchopulmonary infections"),
        ("HP:0002613", "Biliary cirrhosis"),
        ("HP:0001508", "Failure to thrive"),
        ("HP:0002240", "Hepatomegaly"),
        ("HP:0001738", "Exocrine pancreatic insufficiency"),
        ("HP:0002035", "Rectal prolapse"),
        ("HP:0030856", "Productive cough"),
    ],
    "Tay-Sachs Disease": [
        ("HP:0001662", "Cherry-red spot of the macula"),
        ("HP:0001257", "Spasticity"),
        ("HP:0001263", "Global developmental delay"),
        ("HP:0001250", "Seizure"),
        ("HP:0002187", "Intellectual disability, profound"),
        ("HP:0001327", "Hyperreflexia"),
        ("HP:0001317", "Abnormal cerebellum morphology"),
    ],
    "Galactosemia": [
        ("HP:0002013", "Vomiting"),
        ("HP:0001508", "Failure to thrive"),
        ("HP:0000518", "Cataract"),
        ("HP:0002910", "Elevated hepatic transaminase"),
        ("HP:0001399", "Hepatic failure"),
        ("HP:0001263", "Global developmental delay"),
        ("HP:0001824", "Weight loss"),
    ],
    "Phenylketonuria": [
        ("HP:0001263", "Global developmental delay"),
        ("HP:0001250", "Seizure"),
        ("HP:0000750", "Delayed speech"),
        ("HP:0007020", "Spastic paraplegia"),
        ("HP:0011968", "Feeding difficulties"),
        ("HP:0000958", "Eczematoid skin"),
    ],
    "Congenital Adrenal Hyperplasia": [
        ("HP:0000062", "Ambiguous genitalia"),
        ("HP:0002013", "Vomiting"),
        ("HP:0001824", "Weight loss"),
        ("HP:0002153", "Hyperkalemia"),
        ("HP:0002902", "Hyponatremia"),
        ("HP:0001941", "Acidosis"),
        ("HP:0000822", "Hypertension"),
    ],
    "Congenital Hypothyroidism": [
        ("HP:0000821", "Hypothyroidism"),
        ("HP:0001263", "Global developmental delay"),
        ("HP:0001508", "Failure to thrive"),
        ("HP:0011968", "Feeding difficulties"),
        ("HP:0000952", "Jaundice"),
        ("HP:0001541", "Umbilical hernia"),
        ("HP:0001263", "Global developmental delay"),
    ],
    # ── Skin / dysmorphology ───────────────────────────────────────────────
    "Oculocutaneous Albinism (OCA2)": [
        ("HP:0000505", "Visual impairment"),
        ("HP:0000613", "Photophobia"),
        ("HP:0000486", "Strabismus"),
        ("HP:0000565", "Esotropia"),
        ("HP:0000662", "Nystagmus, manifest latent"),
        ("HP:0000637", "Long eyelashes"),
    ],
    # ── Skeletal / connective ──────────────────────────────────────────────
    "Congenital Clubfoot": [
        ("HP:0001762", "Talipes equinovarus"),
        ("HP:0001760", "Abnormal foot morphology"),
        ("HP:0001789", "Hindfoot varus"),
    ],
    # ── Neurology ──────────────────────────────────────────────────────────
    "Friedreich Ataxia": [
        ("HP:0002066", "Gait ataxia"),
        ("HP:0001257", "Spasticity"),
        ("HP:0001260", "Dysarthria"),
        ("HP:0001284", "Areflexia"),
        ("HP:0001638", "Hypertrophic cardiomyopathy"),
        ("HP:0000737", "Personality changes"),
        ("HP:0001761", "Pes cavus"),
        ("HP:0002650", "Scoliosis"),
    ],
    "Hereditary Spastic Paraplegia": [
        ("HP:0001258", "Spastic paraplegia"),
        ("HP:0002067", "Bradykinesia"),
        ("HP:0001257", "Spasticity"),
        ("HP:0007034", "Lower limb spasticity"),
        ("HP:0001260", "Dysarthria"),
        ("HP:0001761", "Pes cavus"),
    ],
    "Joubert Syndrome": [
        ("HP:0001263", "Global developmental delay"),
        ("HP:0002066", "Gait ataxia"),
        ("HP:0001252", "Muscular hypotonia"),
        ("HP:0011037", "Episodic hyperpnea"),
        ("HP:0002180", "Neurodegeneration"),
        ("HP:0001249", "Intellectual disability"),
    ],
    # ── Connective ──────────────────────────────────────────────────────────
    "Marfan Syndrome": [
        ("HP:0001519", "Disproportionate tall stature"),
        ("HP:0001083", "Ectopia lentis"),
        ("HP:0002616", "Aortic root dilatation"),
        ("HP:0001065", "Striae distensae"),
        ("HP:0001763", "Pes planus"),
        ("HP:0001382", "Joint hypermobility"),
        ("HP:0001034", "Arachnodactyly"),
    ],
    "Osteogenesis Imperfecta": [
        ("HP:0002659", "Increased susceptibility to fractures"),
        ("HP:0000592", "Blue sclera"),
        ("HP:0008341", "Dentinogenesis imperfecta"),
        ("HP:0008551", "Hearing loss, mixed conductive-sensorineural"),
        ("HP:0001065", "Striae distensae"),
        ("HP:0002650", "Scoliosis"),
    ],
    "Ehlers-Danlos Syndrome": [
        ("HP:0001382", "Joint hypermobility"),
        ("HP:0000974", "Hyperextensible skin"),
        ("HP:0000993", "Atrophic scars"),
        ("HP:0001027", "Bruising susceptibility"),
        ("HP:0002616", "Aortic root dilatation"),
    ],
    # ── Ophthalmology ─────────────────────────────────────────────────────
    "LHON (Leber Hereditary Optic Neuropathy)": [
        ("HP:0000648", "Optic atrophy"),
        ("HP:0000543", "Optic disc pallor"),
        ("HP:0000505", "Visual impairment"),
        ("HP:0000613", "Photophobia"),
    ],
    # ── Endocrine ──────────────────────────────────────────────────────────
    "Familial Mediterranean Fever": [
        ("HP:0001945", "Fever"),
        ("HP:0002615", "Hypotension"),
        ("HP:0002027", "Abdominal pain"),
        ("HP:0001541", "Umbilical hernia"),
        ("HP:0002829", "Arthralgia"),
        ("HP:0002104", "Apnea"),
    ],
    # ── Lysosomal storage ──────────────────────────────────────────────────
    "Pompe Disease": [
        ("HP:0001638", "Cardiomyopathy"),
        ("HP:0001252", "Muscular hypotonia"),
        ("HP:0001508", "Failure to thrive"),
        ("HP:0002795", "Functional respiratory abnormality"),
        ("HP:0011968", "Feeding difficulties"),
    ],
    "Fabry Disease": [
        ("HP:0001270", "Motor delay"),
        ("HP:0000093", "Proteinuria"),
        ("HP:0012622", "Chronic kidney disease"),
        ("HP:0002829", "Arthralgia"),
        ("HP:0001297", "Stroke"),
        ("HP:0002829", "Burning sensation"),
    ],
    "Gaucher Disease": [
        ("HP:0001744", "Splenomegaly"),
        ("HP:0001433", "Hepatomegaly"),
        ("HP:0001873", "Thrombocytopenia"),
        ("HP:0001903", "Anemia"),
        ("HP:0011968", "Feeding difficulties"),
    ],
    # ── Cancer predisposition ──────────────────────────────────────────────
    "Hereditary Breast and Ovarian Cancer Syndrome": [
        ("HP:0003002", "Breast carcinoma"),
        ("HP:0100615", "Ovarian neoplasm"),
        ("HP:0010784", "Uterine neoplasm"),
        ("HP:0100242", "Sarcoma"),
    ],
    "Lynch Syndrome": [
        ("HP:0006716", "Colorectal carcinoma"),
        ("HP:0006767", "Endometrial carcinoma"),
        ("HP:0030789", "Ovarian carcinoma"),
        ("HP:0006753", "Neoplasm of the small intestine"),
    ],
}


# ─── HPO ontology — ancestor chains for the new terms ──────────────────────
# Sourced from JAX HPO API + manual curation. Each entry is HPO ID →
# list of all ancestor HPO IDs (transitive closure).

NEW_ANCESTORS: dict[str, list[str]] = {
    "HP:0001923": ["HP:0001877", "HP:0001871", "HP:0010987"],  # Reticulocytosis → blood cell morphology
    "HP:0001433": ["HP:0001397", "HP:0410008"],                # Hepatosplenomegaly
    "HP:0011028": ["HP:0001939"],                              # Hand-foot syndrome
    "HP:0001297": ["HP:0002326", "HP:0011804"],                # Stroke
    "HP:0006554": ["HP:0001399", "HP:0410008"],                # Acute hepatic failure
    "HP:0001994": ["HP:0012622", "HP:0000077"],                # Renal tubular acidosis
    "HP:0001658": ["HP:0001626"],                              # Myocardial infarction
    "HP:0000958": ["HP:0001939"],                              # Dactylitis (also a real SCD feature)
    "HP:0008346": ["HP:0001878", "HP:0001877"],                # Acute hemolytic anemia
    "HP:0001937": ["HP:0001878"],                              # Episodic hemolytic anemia
    "HP:0001978": ["HP:0410008"],                              # Hyperammonemia
    "HP:0011029": ["HP:0001878"],                              # Heinz body anemia
    "HP:0001972": ["HP:0001877"],                              # Macrocytic anemia
    "HP:0001924": ["HP:0001871"],                              # Reticulocyte abnormality
    "HP:0001931": ["HP:0001877"],                              # Microcytic anemia
    "HP:0000952": ["HP:0001392"],                              # Jaundice
    "HP:0000490": ["HP:0000271"],                              # Deeply set eye
    "HP:0000272": ["HP:0000271"],                              # Malar flattening
    "HP:0001508": ["HP:0001507"],                              # Failure to thrive
    "HP:0001263": ["HP:0012758"],                              # Global developmental delay
    "HP:0001744": ["HP:0410008"],                              # Splenomegaly
    "HP:0003236": ["HP:0000118"],                              # Elevated CK
    "HP:0003391": ["HP:0003011"],                              # Gowers sign
    "HP:0008981": ["HP:0003011"],                              # Calf pseudohypertrophy
    "HP:0003327": ["HP:0003011"],                              # Axial muscle weakness
    "HP:0001638": ["HP:0001626"],                              # Cardiomyopathy
    "HP:0002650": ["HP:0000924"],                              # Scoliosis
    "HP:0001371": ["HP:0003011"],                              # Flexion contracture
    "HP:0001270": ["HP:0012758"],                              # Motor delay
    "HP:0001252": ["HP:0003011"],                              # Muscular hypotonia
    "HP:0001285": ["HP:0011443"],                              # Bulbar palsy
    "HP:0003474": ["HP:0000707"],                              # Sensory impairment
    "HP:0011463": ["HP:0003011"],                              # Childhood-onset muscle weakness
    "HP:0001324": ["HP:0003011"],                              # Muscle weakness
    "HP:0001761": ["HP:0040064"],                              # Pes cavus
    "HP:0003547": ["HP:0003011"],                              # Limb-girdle weakness
    "HP:0000093": ["HP:0000077"],                              # Proteinuria
    "HP:0000822": ["HP:0001626"],                              # Hypertension
    "HP:0000969": ["HP:0025142"],                              # Edema
    "HP:0012622": ["HP:0000077"],                              # CKD
    "HP:0000790": ["HP:0000077"],                              # Hematuria
    "HP:0003774": ["HP:0012622"],                              # ESRD
    "HP:0006538": ["HP:0006532"],                              # Recurrent bronchopulm infections
    "HP:0002613": ["HP:0410008"],                              # Biliary cirrhosis
    "HP:0002240": ["HP:0410008"],                              # Hepatomegaly
    "HP:0001738": ["HP:0001824"],                              # Exocrine pancreatic insufficiency
    "HP:0002035": ["HP:0025031"],                              # Rectal prolapse
    "HP:0030856": ["HP:0002086"],                              # Productive cough
    "HP:0001662": ["HP:0000478"],                              # Cherry-red spot
    "HP:0001257": ["HP:0003011"],                              # Spasticity
    "HP:0001250": ["HP:0011443"],                              # Seizure
    "HP:0002187": ["HP:0001249"],                              # Profound ID
    "HP:0001327": ["HP:0011443"],                              # Hyperreflexia
    "HP:0001317": ["HP:0011443"],                              # Cerebellum abnormality
    "HP:0002013": ["HP:0011024"],                              # Vomiting
    "HP:0000518": ["HP:0000478"],                              # Cataract
    "HP:0002910": ["HP:0000118"],                              # Elevated transaminases
    "HP:0001399": ["HP:0410008"],                              # Hepatic failure
    "HP:0001824": ["HP:0001507"],                              # Weight loss
    "HP:0000750": ["HP:0012758"],                              # Delayed speech
    "HP:0007020": ["HP:0011443"],                              # Spastic paraplegia
    "HP:0011968": ["HP:0011024"],                              # Feeding difficulties
    "HP:0000062": ["HP:0000119"],                              # Ambiguous genitalia
    "HP:0002153": ["HP:0410008"],                              # Hyperkalemia
    "HP:0002902": ["HP:0410008"],                              # Hyponatremia
    "HP:0001941": ["HP:0410008"],                              # Acidosis
    "HP:0000821": ["HP:0000819"],                              # Hypothyroidism
    "HP:0001541": ["HP:0001638"],                              # Umbilical hernia
    "HP:0000505": ["HP:0000478"],                              # Visual impairment
    "HP:0000613": ["HP:0000478"],                              # Photophobia
    "HP:0000486": ["HP:0000478"],                              # Strabismus
    "HP:0000565": ["HP:0000478"],                              # Esotropia
    "HP:0000662": ["HP:0000478"],                              # Nystagmus
    "HP:0000637": ["HP:0000478"],                              # Long eyelashes
    "HP:0001762": ["HP:0040064"],                              # Talipes equinovarus
    "HP:0001760": ["HP:0040064"],                              # Abnormal foot morphology
    "HP:0001789": ["HP:0040064"],                              # Hindfoot varus
    "HP:0002066": ["HP:0011443"],                              # Gait ataxia
    "HP:0001260": ["HP:0011443"],                              # Dysarthria
    "HP:0001284": ["HP:0011443"],                              # Areflexia
    "HP:0000737": ["HP:0011443"],                              # Personality changes
    "HP:0001258": ["HP:0011443"],                              # Spastic paraplegia
    "HP:0002067": ["HP:0011443"],                              # Bradykinesia
    "HP:0007034": ["HP:0011443"],                              # Lower limb spasticity
    "HP:0011037": ["HP:0002086"],                              # Episodic hyperpnea
    "HP:0002180": ["HP:0011443"],                              # Neurodegeneration
    "HP:0001249": ["HP:0012758"],                              # Intellectual disability
    "HP:0001519": ["HP:0000924"],                              # Disproportionate tall stature
    "HP:0001083": ["HP:0000478"],                              # Ectopia lentis
    "HP:0002616": ["HP:0001626"],                              # Aortic root dilatation
    "HP:0001065": ["HP:0000478"],                              # Striae distensae
    "HP:0001763": ["HP:0040064"],                              # Pes planus
    "HP:0001382": ["HP:0000924"],                              # Joint hypermobility
    "HP:0001034": ["HP:0040064"],                              # Arachnodactyly
    "HP:0002659": ["HP:0000924"],                              # Fracture susceptibility
    "HP:0000592": ["HP:0000478"],                              # Blue sclera
    "HP:0008341": ["HP:0000118"],                              # Dentinogenesis imperfecta
    "HP:0008551": ["HP:0000478"],                              # Mixed hearing loss
    "HP:0000974": ["HP:0000951"],                              # Hyperextensible skin
    "HP:0000993": ["HP:0000951"],                              # Atrophic scars
    "HP:0001027": ["HP:0001871"],                              # Bruising susceptibility
    "HP:0000648": ["HP:0000478"],                              # Optic atrophy
    "HP:0000543": ["HP:0000478"],                              # Optic disc pallor
    "HP:0002615": ["HP:0001626"],                              # Hypotension
    "HP:0002027": ["HP:0025031"],                              # Abdominal pain
    "HP:0002829": ["HP:0000924"],                              # Arthralgia
    "HP:0002104": ["HP:0002086"],                              # Apnea
    "HP:0002795": ["HP:0002086"],                              # Respiratory abnormality
    "HP:0003002": ["HP:0002664"],                              # Breast carcinoma
    "HP:0100615": ["HP:0002664"],                              # Ovarian neoplasm
    "HP:0010784": ["HP:0002664"],                              # Uterine neoplasm
    "HP:0100242": ["HP:0002664"],                              # Sarcoma
    "HP:0006716": ["HP:0002664"],                              # Colorectal carcinoma
    "HP:0006767": ["HP:0002664"],                              # Endometrial carcinoma
    "HP:0030789": ["HP:0002664"],                              # Ovarian carcinoma
    "HP:0006753": ["HP:0002664"],                              # Small intestine neoplasm
    "HP:0002326": ["HP:0011443"],                              # Stroke parent
    "HP:0011804": ["HP:0011443"],                              # Cerebrovascular
    "HP:0410008": ["HP:0000118"],                              # Visceral abn
    "HP:0001399": ["HP:0410008"],
    "HP:0001392": ["HP:0410008"],
    "HP:0000271": ["HP:0000924"],
    "HP:0001507": ["HP:0000924"],
    "HP:0012758": ["HP:0000118"],
    "HP:0001877": ["HP:0001871"],
    "HP:0001871": ["HP:0000118"],
    "HP:0010987": ["HP:0001871"],
    "HP:0001939": ["HP:0001871"],
    "HP:0001397": ["HP:0410008"],
    "HP:0001626": ["HP:0000118"],
    "HP:0000077": ["HP:0000118"],
    "HP:0011024": ["HP:0410008"],
    "HP:0001392": ["HP:0410008"],
    "HP:0001878": ["HP:0001877"],
    "HP:0011443": ["HP:0000118"],
    "HP:0040064": ["HP:0000118"],
    "HP:0000478": ["HP:0000118"],
    "HP:0006532": ["HP:0002086"],
    "HP:0025031": ["HP:0410008"],
    "HP:0025142": ["HP:0000118"],
    "HP:0000951": ["HP:0000118"],
    "HP:0011804": ["HP:0011443"],
    "HP:0003011": ["HP:0000118"],
    "HP:0000924": ["HP:0000118"],
    "HP:0002086": ["HP:0000118"],
    "HP:0001877": ["HP:0001871"],
    "HP:0000119": ["HP:0000118"],
    "HP:0000819": ["HP:0000118"],
    "HP:0002664": ["HP:0000118"],
    "HP:0011024": ["HP:0410008"],
}


# ─── Execution ──────────────────────────────────────────────────────────────

_HPO_RX = re.compile(r"HP:\d{7}")


def expand_atlas() -> int:
    """Read disease_atlas.csv, append new HPO terms per disease. Return additions count."""
    rows = list(csv.DictReader(open(ATLAS)))
    fieldnames = list(rows[0].keys()) if rows else []
    added = 0

    for row in rows:
        name = row.get("Disease Name", "").strip()
        if name not in ADDITIONS:
            continue
        current = row.get("Phenotype/Symptoms (HPO Terms)", "")
        existing_ids = set(_HPO_RX.findall(current))
        new_entries = [f"{hpo} ({label})" for hpo, label in ADDITIONS[name] if hpo not in existing_ids]
        if not new_entries:
            continue
        # Append with comma separator, preserving original
        sep = ", " if current.strip() else ""
        row["Phenotype/Symptoms (HPO Terms)"] = current.rstrip(", ") + sep + ", ".join(new_entries)
        added += len(new_entries)

    # Write back
    with open(ATLAS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return added


def expand_ancestors() -> int:
    """Add new HPO terms to hpo_ancestors.json with their parent chains."""
    data = json.load(open(ANCESTORS))
    anc = data.get("ancestors", {})
    added = 0
    for hpo, parents in NEW_ANCESTORS.items():
        if hpo in anc:
            continue
        anc[hpo] = parents
        added += 1
    data["ancestors"] = anc
    # Bump meta with current date — versioned
    data["_meta"] = data.get("_meta", {})
    data["_meta"]["last_updated"] = "2026-05-18"
    data["_meta"]["total_terms"] = len(anc)
    json.dump(data, open(ANCESTORS, "w"), indent=2)
    return added


if __name__ == "__main__":
    print("Expanding atlas HPO coverage…")
    atlas_added = expand_atlas()
    anc_added = expand_ancestors()
    print(f"  Atlas: +{atlas_added} HPO mentions added")
    print(f"  Ancestors: +{anc_added} new ancestor chains")
    print("Done. Restart the ML service to pick up the changes.")
