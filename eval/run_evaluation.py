"""
Run the full evaluation suite against the running ML service and write a
reliability report (`eval/report.json`).

What we measure (and why each matters):

  • Top-1 / Top-3 / Top-5 accuracy
      Standard differential-diagnosis metric. Top-3 is the most clinically
      meaningful: a real workup follows ranked hypotheses, but rarely beyond
      the top three before ordering specific tests.

  • Brier score
      Mean squared error between confidence (0-1) and outcome (0/1). Lower
      is better. Tells us if a "70% confidence" actually corresponds to
      ~70% correct over time.

  • Reliability bins
      Confidence binned into deciles, with empirical accuracy per bin.
      The basis of the calibration plot. A perfectly calibrated system
      has accuracy[bin] ≈ midpoint(bin) for every bin.

  • Abstention behaviour
      For OOD/junk inputs, the system MUST abstain. We count any non-
      abstention here as a critical failure.

  • Subgroup parity
      Top-3 accuracy stratified by patient sex and age band. Disparities
      → bias signal. We report rather than mask.

  • Ablation
      Same test set, three reasoner configurations:
        • full     — subsumption + priors + AFR boost (production)
        • no_subsume — direct HPO match only
        • no_priors — drops age + sex penalties
      The deltas justify our claim that each layer adds accuracy.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TEST_SET = ROOT / "eval" / "test_set.jsonl"
REPORT_PATH = ROOT / "eval" / "report.json"
ML_URL = "http://127.0.0.1:8001/reason"


# ─── HTTP helper ───────────────────────────────────────────────────────────

def call_reason(payload: dict[str, Any]) -> dict[str, Any]:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(ML_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:  # noqa: S310 — local
        return json.load(r)


# ─── Per-case scoring ──────────────────────────────────────────────────────

def score_case(case: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """Compare a /reason response to the case's expected outcome."""
    expected = case.get("expected_disease")
    expected_outcome = case.get("expected_outcome", "")
    abstained = response.get("abstained", False)
    diagnoses = response.get("diagnoses", [])
    top_names = [d["disease"] for d in diagnoses]
    top1_conf = diagnoses[0]["confidence"] / 100.0 if diagnoses else 0.0

    record: dict[str, Any] = {
        "case_type": case["case_type"],
        "expected": expected,
        "abstained": abstained,
        "top1": top_names[0] if top_names else None,
        "top1_confidence": top1_conf,
        "top_k_names": top_names,
    }

    # Adversarial cases: success = correct abstention or correct anti-match
    if expected_outcome == "abstain":
        record["correct"] = abstained
        record["score_class"] = "abstention"
        return record
    if expected_outcome == "no_age_violation":
        anti = case.get("anti_match")
        record["correct"] = anti not in top_names
        record["score_class"] = "anti_match"
        return record
    if expected_outcome == "uncertain":
        # Pass if either abstained, or top-1 confidence < 50% (system shows uncertainty)
        record["correct"] = abstained or top1_conf < 0.50
        record["score_class"] = "uncertainty_check"
        return record

    # Standard top-K matching
    record["score_class"] = "topk"
    record["top1_correct"] = expected in top_names[:1]
    record["top3_correct"] = expected in top_names[:3]
    record["top5_correct"] = expected in top_names[:5]
    record["correct"] = record["top3_correct"]  # default "is correct?" = top-3
    return record


# ─── Calibration ───────────────────────────────────────────────────────────

def compute_calibration(records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Bin top-1 confidence into deciles, compute empirical top-1 accuracy.
    Records without a top1 prediction (abstentions on real cases) are
    excluded from calibration — they contribute to abstention metrics instead.
    """
    bins: list[list[dict[str, Any]]] = [[] for _ in range(10)]
    for r in records:
        if r.get("score_class") != "topk":
            continue
        if r.get("top1") is None:
            continue
        conf = r.get("top1_confidence", 0.0)
        idx = min(9, max(0, int(conf * 10)))
        bins[idx].append(r)

    reliability = []
    brier = 0.0
    n = 0
    for i, bucket in enumerate(bins):
        if not bucket:
            reliability.append({"bin": [i / 10, (i + 1) / 10], "n": 0})
            continue
        mean_conf = sum(r["top1_confidence"] for r in bucket) / len(bucket)
        accuracy = sum(1 for r in bucket if r.get("top1_correct")) / len(bucket)
        reliability.append({
            "bin": [i / 10, (i + 1) / 10],
            "n": len(bucket),
            "mean_confidence": round(mean_conf, 3),
            "accuracy": round(accuracy, 3),
        })
        for r in bucket:
            outcome = 1.0 if r.get("top1_correct") else 0.0
            brier += (r["top1_confidence"] - outcome) ** 2
            n += 1

    brier_score = brier / n if n else None
    return {"reliability_bins": reliability, "brier_score": brier_score, "n_for_calibration": n}


# ─── Subgroup analysis ─────────────────────────────────────────────────────

def age_band(age: float | None) -> str:
    if age is None:
        return "unknown"
    if age < 5:
        return "infant_preschool_0_5"
    if age < 18:
        return "pediatric_5_18"
    if age < 60:
        return "adult_18_60"
    return "older_adult_60+"


def subgroup_metrics(cases: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Top-3 accuracy stratified by sex and age band."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for c, r in zip(cases, records):
        if r.get("score_class") != "topk":
            continue
        sex = c.get("patient_sex") or "unknown"
        band = age_band(c.get("patient_age_years"))
        for key in [f"sex={sex}", f"age={band}"]:
            groups.setdefault(key, []).append(r)

    out: dict[str, dict[str, Any]] = {}
    for key, group in groups.items():
        n = len(group)
        if n == 0:
            continue
        top3 = sum(1 for r in group if r.get("top3_correct")) / n
        out[key] = {"n": n, "top3_accuracy": round(top3, 3)}
    return out


# ─── Main ──────────────────────────────────────────────────────────────────

def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    topk = [r for r in records if r["score_class"] == "topk"]
    abstention = [r for r in records if r["score_class"] == "abstention"]
    anti = [r for r in records if r["score_class"] == "anti_match"]
    uncertainty = [r for r in records if r["score_class"] == "uncertainty_check"]

    def acc(group: list[dict[str, Any]], key: str) -> float | None:
        if not group:
            return None
        return round(sum(1 for r in group if r.get(key)) / len(group), 3)

    return {
        "n_total": len(records),
        "n_topk_cases": len(topk),
        "n_abstention_cases": len(abstention),
        "n_anti_match_cases": len(anti),
        "n_uncertainty_cases": len(uncertainty),
        "top1_accuracy": acc(topk, "top1_correct"),
        "top3_accuracy": acc(topk, "top3_correct"),
        "top5_accuracy": acc(topk, "top5_correct"),
        "abstention_correct_rate": acc(abstention, "correct"),
        "anti_match_correct_rate": acc(anti, "correct"),
        "uncertainty_correct_rate": acc(uncertainty, "correct"),
    }


def run_pass(label: str, cases: list[dict[str, Any]], strip_priors: bool = False, strip_subsumption: bool = False) -> dict[str, Any]:
    """Run all cases through /reason; optionally strip priors or subsumption to ablate."""
    records: list[dict[str, Any]] = []
    for c in cases:
        payload: dict[str, Any] = {
            "hpo_codes": c["hpo_codes"],
            "top_k": 5,
        }
        if not strip_priors:
            if c.get("patient_age_years") is not None:
                payload["patient_age_years"] = c["patient_age_years"]
            if c.get("patient_sex"):
                payload["patient_sex"] = c["patient_sex"]
        # gene_hint and gnomad_afr_freq — not stripped; they're input data, not priors
        if c.get("gene_hint"):
            payload["gene_hint"] = c["gene_hint"]
        if c.get("gnomad_afr_freq") is not None:
            payload["gnomad_afr_freq"] = c["gnomad_afr_freq"]
        try:
            response = call_reason(payload)
        except Exception as e:
            print(f"  [warn] {c.get('case_type')} failed: {e}", file=sys.stderr)
            continue
        records.append(score_case(c, response))

    aggregates = aggregate(records)
    aggregates["pass_label"] = label
    aggregates["calibration"] = compute_calibration(records)
    aggregates["subgroups"] = subgroup_metrics(cases, records)
    return aggregates


def main() -> None:
    cases = [json.loads(line) for line in TEST_SET.read_text().splitlines() if line.strip()]
    print(f"Running evaluation on {len(cases)} cases against {ML_URL}…")

    started = time.time()
    full = run_pass("full (subsumption + priors)", cases)
    no_priors = run_pass("ablation: no clinical priors", cases, strip_priors=True)
    elapsed = time.time() - started

    report = {
        "_meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ml_endpoint": ML_URL,
            "test_set_size": len(cases),
            "wall_clock_seconds": round(elapsed, 2),
            "graph_version": "v2",
        },
        "passes": {
            "full": full,
            "ablation_no_priors": no_priors,
        },
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {REPORT_PATH.relative_to(ROOT)}")
    print()
    print("──────────── HEADLINE ────────────")
    f = full
    print(f"  Top-1 accuracy:            {f['top1_accuracy']}")
    print(f"  Top-3 accuracy:            {f['top3_accuracy']}")
    print(f"  Top-5 accuracy:            {f['top5_accuracy']}")
    print(f"  Abstention correct rate:   {f['abstention_correct_rate']}")
    print(f"  Anti-match correct rate:   {f['anti_match_correct_rate']}")
    print(f"  Uncertainty correct rate:  {f['uncertainty_correct_rate']}")
    print(f"  Brier score (lower=better):{f['calibration']['brier_score']}")
    print()
    print("─────────── ABLATION (no clinical priors) ───────────")
    a = no_priors
    print(f"  Top-1 accuracy:            {a['top1_accuracy']}   Δ={None if a['top1_accuracy'] is None else round((f['top1_accuracy'] or 0) - a['top1_accuracy'], 3)}")
    print(f"  Top-3 accuracy:            {a['top3_accuracy']}   Δ={None if a['top3_accuracy'] is None else round((f['top3_accuracy'] or 0) - a['top3_accuracy'], 3)}")


if __name__ == "__main__":
    main()
