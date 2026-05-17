"""
Real-cohort validation harness — drop-in script for UCT Phase I (and beyond).

Reads `real_cohort.jsonl` (or path passed via --cohort), runs each case
through the live `/reason` endpoint, and emits a publication-ready report
covering:

  • Top-1 / Top-3 / Top-5 accuracy
  • Brier score + reliability bins (10-bin)
  • Per-source rank accuracy (Claude / ML / Graph independent ranking)
  • Subgroup parity by sex and age band
  • Abstention precision (do we correctly abstain on borderline cases?)
  • Confusion matrix for the top-1 prediction

Usage:

    # Against local ML service
    python eval/run_real_cohort.py --cohort eval/real_cohort.jsonl

    # Against production
    python eval/run_real_cohort.py --ml-url https://genrare-ml-production.up.railway.app

    # Custom output path
    python eval/run_real_cohort.py --report eval/uct_phase1_report.md

Output:
  • Console: a one-page summary table
  • eval/real_cohort_report.md: full markdown report, citable, shareable
  • eval/real_cohort_report.json: machine-readable, for Brier-plot generation

This is what Pelumi (or any partner PI) uses to convert 5/50/500 anonymised
case records into a defensible accuracy claim, with calibration evidence.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COHORT  = ROOT / "eval" / "real_cohort.jsonl"
DEFAULT_REPORT  = ROOT / "eval" / "real_cohort_report.md"
DEFAULT_JSON    = ROOT / "eval" / "real_cohort_report.json"
DEFAULT_ML_URL  = "http://localhost:8001"


# ─── Case schema ────────────────────────────────────────────────────────────
# Each line of the cohort file is a JSON object matching:
#
#   {
#     "case_id":             "UCT-2026-001",                  # opaque, no PHI
#     "ground_truth":        "Sickle Cell Disease",           # confirmed diagnosis
#     "hpo_codes":           ["HP:0001903", "HP:0001876"],    # extracted phenotypes
#     "patient_age_years":   5,                                # int or float
#     "patient_sex":         "M",                              # "M" | "F" | "OTHER"
#     "gene_hint":           "HBB",                            # optional
#     "gnomad_afr_freq":     0.0495,                          # optional, prior
#     "should_abstain":      false,                            # for OOD evaluation
#     "notes":               "Phase I retrospective"           # optional
#   }
#
# Cases marked `should_abstain: true` are out-of-distribution controls — we
# expect the engine to refuse to rank them.


def load_cohort(path: Path) -> list[dict]:
    """Read JSONL, skip comments + blank lines, validate required fields."""
    if not path.exists():
        sys.exit(f"FATAL: cohort file not found: {path}\nUse `--cohort` or copy real_cohort.template.jsonl.")
    cases: list[dict] = []
    with path.open() as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as e:
                sys.exit(f"FATAL: line {lineno} of {path.name}: {e}")
            for required in ("case_id", "ground_truth", "hpo_codes"):
                if required not in case:
                    sys.exit(f"FATAL: line {lineno}: missing required field '{required}'")
            cases.append(case)
    return cases


def call_reason(ml_url: str, case: dict, timeout: float = 30.0) -> dict | None:
    """POST /reason and return the response dict, or None on failure."""
    body = json.dumps({
        "hpo_codes":          case["hpo_codes"],
        "gnomad_afr_freq":    case.get("gnomad_afr_freq"),
        "gene_hint":          case.get("gene_hint"),
        "patient_age_years":  case.get("patient_age_years"),
        "patient_sex":        case.get("patient_sex"),
        "top_k":              5,
    }).encode()
    req = urllib.request.Request(
        f"{ml_url.rstrip('/')}/reason",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return json.load(r)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as e:
        print(f"  ⚠ {case['case_id']}: {e}", file=sys.stderr)
        return None


# ─── Metric computations ────────────────────────────────────────────────────

def topk_correct(ranked_diseases: list[str], truth: str, k: int) -> bool:
    """Case-insensitive Top-K match. Strips whitespace + parenthetical disambiguators."""
    norm = lambda s: s.lower().split("(")[0].strip()
    truth_n = norm(truth)
    for d in ranked_diseases[:k]:
        if norm(d) == truth_n:
            return True
    return False


def brier_score(predictions: list[tuple[float, int]]) -> float:
    """Mean squared error between confidence (0-1) and binary outcome (0/1)."""
    if not predictions:
        return 0.0
    return statistics.mean((p - o) ** 2 for p, o in predictions)


def reliability_bins(predictions: list[tuple[float, int]], bin_count: int = 10) -> list[dict]:
    """Bucket predictions by confidence and report empirical accuracy per bucket."""
    bins = [[] for _ in range(bin_count)]
    for p, o in predictions:
        idx = min(int(p * bin_count), bin_count - 1)
        bins[idx].append((p, o))
    out = []
    for i, bucket in enumerate(bins):
        if not bucket:
            out.append({"bin": i, "low": i / bin_count, "high": (i + 1) / bin_count, "n": 0, "avg_conf": None, "accuracy": None})
            continue
        avg_conf = statistics.mean(p for p, _ in bucket)
        accuracy = statistics.mean(o for _, o in bucket)
        out.append({
            "bin": i,
            "low": i / bin_count,
            "high": (i + 1) / bin_count,
            "n": len(bucket),
            "avg_conf": round(avg_conf, 3),
            "accuracy": round(accuracy, 3),
            "calibration_gap": round(avg_conf - accuracy, 3),
        })
    return out


# ─── Main evaluation loop ───────────────────────────────────────────────────

def evaluate(cases: list[dict], ml_url: str) -> dict:
    n_total = len(cases)
    n_evaluated = 0
    n_errored = 0

    top1_hits, top3_hits, top5_hits = 0, 0, 0
    abstention_correct, abstention_wrong = 0, 0

    # Per-source rank tracking
    source_top1 = {"Claude": 0, "ML": 0, "Graph": 0}
    source_top3 = {"Claude": 0, "ML": 0, "Graph": 0}

    brier_pairs: list[tuple[float, int]] = []
    subgroup_results: dict[str, list[bool]] = defaultdict(list)
    confusion: list[tuple[str, str]] = []  # (truth, predicted)
    per_case: list[dict] = []

    start = time.time()

    for i, case in enumerate(cases, 1):
        case_id = case["case_id"]
        truth = case["ground_truth"]
        should_abstain = bool(case.get("should_abstain"))
        sex = case.get("patient_sex", "?")
        age = case.get("patient_age_years")
        age_band = (
            "infant (≤1y)"  if isinstance(age, (int, float)) and age <= 1  else
            "child (1–12)"   if isinstance(age, (int, float)) and age <= 12 else
            "adolescent (13–18)" if isinstance(age, (int, float)) and age <= 18 else
            "adult (19+)"
        )

        print(f"[{i}/{n_total}] {case_id}: {truth}…", end=" ", flush=True)
        response = call_reason(ml_url, case)

        if response is None:
            n_errored += 1
            print("ERRORED")
            per_case.append({"case_id": case_id, "status": "error"})
            continue

        n_evaluated += 1
        abstained = bool(response.get("abstained"))
        diagnoses = response.get("diagnoses", [])
        ranked_names = [d["disease"] for d in diagnoses]
        top_dx = ranked_names[0] if ranked_names else None
        top_conf = (diagnoses[0]["confidence"] / 100.0) if diagnoses else 0.0

        # ── Handle abstention controls ─────────────────────────────────────
        if should_abstain:
            if abstained:
                abstention_correct += 1
                print("✓ correctly abstained")
            else:
                abstention_wrong += 1
                print(f"✗ should abstain, gave {top_dx}")
            per_case.append({
                "case_id": case_id, "truth": truth, "should_abstain": True,
                "abstained": abstained, "top_dx": top_dx,
            })
            continue

        # ── Standard accuracy ──────────────────────────────────────────────
        t1 = topk_correct(ranked_names, truth, 1)
        t3 = topk_correct(ranked_names, truth, 3)
        t5 = topk_correct(ranked_names, truth, 5)
        if t1: top1_hits += 1
        if t3: top3_hits += 1
        if t5: top5_hits += 1

        # Brier on Top-1: confidence vs hit/miss
        brier_pairs.append((top_conf, 1 if t1 else 0))

        # Subgroup
        subgroup_results[f"sex={sex}"].append(t3)
        subgroup_results[f"age={age_band}"].append(t3)

        # Confusion
        confusion.append((truth, top_dx or "(none)"))

        # Per-source ranks
        for src_key, our_key in [("rankClaude", "Claude"), ("rankMl", "ML"), ("rankGraph", "Graph")]:
            for d in diagnoses:
                if d.get(src_key) == 1 and topk_correct([d["disease"]], truth, 1):
                    source_top1[our_key] += 1
                    break
            for d in diagnoses:
                r = d.get(src_key)
                if isinstance(r, int) and r <= 3 and topk_correct([d["disease"]], truth, 1):
                    source_top3[our_key] += 1
                    break

        print(f"top1={'✓' if t1 else '✗'} conf={top_conf:.2f} → {top_dx}")
        per_case.append({
            "case_id": case_id, "truth": truth, "predicted": top_dx,
            "confidence": top_conf, "top1": t1, "top3": t3, "top5": t5,
            "abstained": False,
        })

    elapsed = time.time() - start

    # ── Aggregate ──────────────────────────────────────────────────────────
    n_diagnosable = n_evaluated - sum(1 for c in cases if c.get("should_abstain"))
    n_abstention_controls = sum(1 for c in cases if c.get("should_abstain"))

    metrics = {
        "n_total":           n_total,
        "n_evaluated":       n_evaluated,
        "n_errored":         n_errored,
        "n_diagnosable":     n_diagnosable,
        "n_abstention_controls": n_abstention_controls,
        "top1_accuracy":     round(top1_hits / max(n_diagnosable, 1), 3),
        "top3_accuracy":     round(top3_hits / max(n_diagnosable, 1), 3),
        "top5_accuracy":     round(top5_hits / max(n_diagnosable, 1), 3),
        "abstention_precision": (
            round(abstention_correct / max(n_abstention_controls, 1), 3)
            if n_abstention_controls else None
        ),
        "abstention_correct":   abstention_correct,
        "abstention_wrong":     abstention_wrong,
        "brier_score":       round(brier_score(brier_pairs), 4),
        "reliability_bins":  reliability_bins(brier_pairs),
        "source_top1": {k: round(v / max(n_diagnosable, 1), 3) for k, v in source_top1.items()},
        "source_top3": {k: round(v / max(n_diagnosable, 1), 3) for k, v in source_top3.items()},
        "subgroup_top3": {
            grp: round(sum(hits) / len(hits), 3)
            for grp, hits in subgroup_results.items()
            if len(hits) >= 2  # don't report subgroups with n<2 — meaningless
        },
        "subgroup_n": {grp: len(hits) for grp, hits in subgroup_results.items()},
        "confusion_top1": Counter((t, p) for t, p in confusion).most_common(20),
        "elapsed_seconds": round(elapsed, 1),
        "ml_url": ml_url,
    }
    return {"metrics": metrics, "per_case": per_case}


# ─── Markdown report ────────────────────────────────────────────────────────

def render_report_md(result: dict, cohort_path: Path) -> str:
    m = result["metrics"]
    lines = [
        f"# GenRARE Africa — Validation Report",
        f"",
        f"**Cohort:** `{cohort_path.name}`",
        f"**ML service:** {m['ml_url']}",
        f"**Cases:** {m['n_total']} (evaluated {m['n_evaluated']}, errored {m['n_errored']})",
        f"**Wall time:** {m['elapsed_seconds']}s",
        f"",
        f"## Accuracy",
        f"",
        f"| Metric | Result | n |",
        f"|---|---|---|",
        f"| Top-1 | **{m['top1_accuracy'] * 100:.1f}%** | {m['n_diagnosable']} |",
        f"| Top-3 | **{m['top3_accuracy'] * 100:.1f}%** | {m['n_diagnosable']} |",
        f"| Top-5 | **{m['top5_accuracy'] * 100:.1f}%** | {m['n_diagnosable']} |",
        f"| Brier score (Top-1) | **{m['brier_score']:.4f}** | lower is better |",
        f"",
    ]

    if m.get("n_abstention_controls"):
        lines += [
            f"## Abstention performance",
            f"",
            f"OOD / unsupported cases — engine should refuse to rank.",
            f"",
            f"| Metric | Result |",
            f"|---|---|",
            f"| Abstention precision | **{m['abstention_precision'] * 100:.1f}%** ({m['abstention_correct']}/{m['n_abstention_controls']}) |",
            f"| False non-abstentions | {m['abstention_wrong']} |",
            f"",
        ]

    lines += [
        f"## Per-source rank accuracy",
        f"",
        f"Independent ranking by each signal layer.",
        f"",
        f"| Signal | Top-1 | Top-3 |",
        f"|---|---|---|",
    ]
    for src in ("Claude", "ML", "Graph"):
        lines.append(f"| {src} | {m['source_top1'][src] * 100:.1f}% | {m['source_top3'][src] * 100:.1f}% |")

    lines += [
        f"",
        f"## Reliability (calibration)",
        f"",
        f"Confidence binned in deciles. Calibration gap = avg_conf − empirical_accuracy.",
        f"A well-calibrated system has gap ≈ 0 in every populated bin.",
        f"",
        f"| Bin | Conf range | n | Avg conf | Accuracy | Gap |",
        f"|---|---|---|---|---|---|",
    ]
    for b in m["reliability_bins"]:
        if b["n"] == 0:
            continue
        lines.append(
            f"| {b['bin']} | [{b['low']:.1f}–{b['high']:.1f}) | {b['n']} | {b['avg_conf']} | {b['accuracy']} | {b.get('calibration_gap', '—')} |"
        )

    if m["subgroup_top3"]:
        lines += [
            f"",
            f"## Subgroup parity (Top-3)",
            f"",
            f"Watch for accuracy disparities across sex and age bands.",
            f"",
            f"| Subgroup | Top-3 accuracy | n |",
            f"|---|---|---|",
        ]
        for grp, acc in sorted(m["subgroup_top3"].items()):
            lines.append(f"| `{grp}` | {acc * 100:.1f}% | {m['subgroup_n'][grp]} |")

    if m["confusion_top1"]:
        lines += [
            f"",
            f"## Confusion matrix (top 20 truth → prediction)",
            f"",
            f"| Truth | Predicted | n |",
            f"|---|---|---|",
        ]
        for (truth, pred), n in m["confusion_top1"]:
            lines.append(f"| {truth} | {pred} | {n} |")

    lines += [
        f"",
        f"---",
        f"",
        f"_Generated by `eval/run_real_cohort.py`. Reproducible: `python eval/run_real_cohort.py --cohort {cohort_path.name}`._",
    ]
    return "\n".join(lines)


# ─── CLI ────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="GenRARE Africa real-cohort validation harness")
    p.add_argument("--cohort", type=Path, default=DEFAULT_COHORT, help="JSONL cohort file")
    p.add_argument("--ml-url", default=DEFAULT_ML_URL, help="ML service URL")
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="Markdown output path")
    p.add_argument("--json",   type=Path, default=DEFAULT_JSON,   help="JSON output path")
    args = p.parse_args()

    print(f"\n═══ GenRARE Africa · validation harness ═══\n")
    print(f"Cohort:    {args.cohort}")
    print(f"ML URL:    {args.ml_url}\n")

    cases = load_cohort(args.cohort)
    print(f"Loaded {len(cases)} cases.\n")

    result = evaluate(cases, args.ml_url)

    # Markdown
    md = render_report_md(result, args.cohort)
    args.report.write_text(md)

    # JSON (for plot generation)
    args.json.write_text(json.dumps(result, indent=2, default=str))

    # Console summary
    m = result["metrics"]
    print(f"\n═══ Summary ═══\n")
    print(f"Top-1   {m['top1_accuracy'] * 100:5.1f}%  ({m['n_diagnosable']} cases)")
    print(f"Top-3   {m['top3_accuracy'] * 100:5.1f}%")
    print(f"Top-5   {m['top5_accuracy'] * 100:5.1f}%")
    print(f"Brier   {m['brier_score']:.4f}  (lower is better)\n")
    print(f"Reports:")
    print(f"  • {args.report}")
    print(f"  • {args.json}")


if __name__ == "__main__":
    main()
