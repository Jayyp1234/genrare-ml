"""
Generate the GenRARE evaluation test set.

We don't have IRB-approved African patient cases — yet. So this script
builds a *synthetic* but principled test set by sampling phenotype subsets
from the curated atlas and combining them with the disease's known
inheritance, onset window, and African allele frequency.

What this gives us:

  1.  Every test case has a known ground-truth disease.
  2.  Every case carries the metadata needed for subgroup analysis
      (age band, sex, inheritance, AFR boost expected).
  3.  Adversarial cases are explicitly tagged so we can report:
      "system abstained correctly on N/M OOD inputs."

What this does NOT give us:
  •  Real-world phenotype noise (clinicians under-report mild symptoms).
  •  Phenocopy patterns where multiple diseases share full HPO profiles.
  •  Disease frequency weighting (sickle-cell is over-represented vs. SMA).

We document those gaps in the reliability report. A real validation
study against held-out LUTH retrospective cases is the next step.

Outputs:
  eval/test_set.jsonl  — one case per line, with metadata
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ATLAS = ROOT / "app" / "data" / "disease_atlas.csv"
METADATA = ROOT / "app" / "data" / "disease_metadata.json"
OUT = ROOT / "eval" / "test_set.jsonl"

HPO_RX = re.compile(r"(HP:\d{7})")

# Reproducible test set
random.seed(42)


def load_atlas() -> list[dict[str, Any]]:
    """Read disease_atlas.csv → list of dicts with parsed HPO codes."""
    rows: list[dict[str, Any]] = []
    with ATLAS.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("Disease Name") or "").strip()
            if not name:
                continue
            hpos = HPO_RX.findall(row.get("Phenotype/Symptoms (HPO Terms)") or "")
            if not hpos:
                continue
            gene_cell = (row.get("Target Gene & Chromosome") or "").strip()
            gene = gene_cell.split("(")[0].strip() if gene_cell else None
            rows.append({"disease": name, "hpos": hpos, "gene": gene})
    return rows


def build_realistic_cases(disease: dict[str, Any], priors: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Generate 3–5 cases per disease at varying signal strength:
      • full — all atlas HPO codes (best case)
      • partial-2 / partial-3 — random subsets (realistic, partial documentation)
      • plus-one-noise — full set + 1 unrelated HPO (mild noise)

    Each case is annotated with sex/age inferred from metadata so we can
    do subgroup analysis later.
    """
    name = disease["disease"]
    hpos = disease["hpos"]
    gene = disease["gene"]

    info = priors.get(name)
    if not info:
        return []

    inh = info.get("inheritance", "UNK")
    onset_min = float(info.get("onset_min_years", 0))
    onset_max = float(info.get("onset_max_years", 60))
    if onset_max <= onset_min:
        onset_max = onset_min + 1

    cases: list[dict[str, Any]] = []
    base_age = round(random.uniform(onset_min + 0.5, onset_max), 1)

    # 1. Full HPO match — should be a strong hit
    cases.append({
        "case_type": "full",
        "expected_disease": name,
        "hpo_codes": hpos,
        "patient_age_years": base_age,
        "patient_sex": "M" if inh == "XLR" else random.choice(["M", "F"]),
        "gene_hint": gene,
        "expected_outcome": "top1_or_top3",
    })

    # 2. Partial — half the symptoms (realistic clinical undercoding)
    if len(hpos) >= 3:
        partial = random.sample(hpos, max(2, len(hpos) // 2))
        cases.append({
            "case_type": "partial",
            "expected_disease": name,
            "hpo_codes": partial,
            "patient_age_years": base_age,
            "patient_sex": random.choice(["M", "F"]),
            "expected_outcome": "top5",
        })

    # 3. Single-symptom — really weak signal; we want to see calibration drop
    cases.append({
        "case_type": "single_symptom",
        "expected_disease": name,
        "hpo_codes": [random.choice(hpos)],
        "patient_age_years": base_age,
        "patient_sex": random.choice(["M", "F"]),
        "expected_outcome": "uncertain",
    })

    return cases


def build_adversarial_cases() -> list[dict[str, Any]]:
    """Cases the system MUST handle correctly — abstain or flag."""
    return [
        {
            "case_type": "ood_invalid_hpo",
            "expected_disease": None,
            "hpo_codes": ["HP:9999999"],
            "patient_age_years": 30,
            "patient_sex": "M",
            "expected_outcome": "abstain",
        },
        {
            "case_type": "ood_empty",
            "expected_disease": None,
            "hpo_codes": [],
            "patient_age_years": 30,
            "patient_sex": "M",
            "expected_outcome": "abstain",
        },
        {
            "case_type": "age_mismatch_DMD_in_adult",
            # DMD onset 2–5y; testing on a 70-year-old should rank DMD low or out
            "expected_disease": None,  # We don't expect DMD; we just want it not in top-1
            "anti_match": "Duchenne Muscular Dystrophy",
            "hpo_codes": ["HP:0001250", "HP:0001324"],  # muscle weakness, calf hypertrophy
            "patient_age_years": 70,
            "patient_sex": "M",
            "expected_outcome": "no_age_violation",
        },
        {
            "case_type": "single_term_anemia_only",
            # Just "anemia" alone is far too non-specific; system should not be
            # high-confidence on any one disease
            "expected_disease": None,
            "hpo_codes": ["HP:0001903"],
            "patient_age_years": 25,
            "patient_sex": "F",
            "expected_outcome": "uncertain",
        },
    ]


def main() -> None:
    diseases = load_atlas()
    metadata = json.loads(METADATA.read_text())["diseases"]

    cases: list[dict[str, Any]] = []
    for d in diseases:
        cases.extend(build_realistic_cases(d, metadata))
    cases.extend(build_adversarial_cases())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")

    print(f"Wrote {len(cases)} test cases to {OUT.relative_to(ROOT)}")
    realistic = sum(1 for c in cases if c["case_type"] not in {"ood_invalid_hpo", "ood_empty"})
    adversarial = len(cases) - realistic
    print(f"  Realistic cases: {realistic}")
    print(f"  Adversarial cases: {adversarial}")


if __name__ == "__main__":
    main()
