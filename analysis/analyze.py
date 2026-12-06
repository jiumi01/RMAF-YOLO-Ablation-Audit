#!/usr/bin/env python3
"""
Strict paired statistical test for the RMAF-YOLO single-variable ablation audit.

For each metric, three paired comparisons are computed on common seeds
(full-baseline, dynamicconv-baseline, full-dynamicconv):
  - paired difference mean +/- std (ddof=1)
  - paired t-test (scipy.stats.ttest_rel, two-sided)
  - Cohen's dz = mean(d)/std(d)
  - 95% CI of dz via the non-central t distribution (exact for small n)
  - 95% t-interval of the mean difference

Usage:
    python analysis/analyze.py --metrics results/metrics.json --out results/stats.json

Note on the CI method:
    Bootstrap was deliberately removed. At n=3, resampling can draw samples with
    std(d)~0, making dz explode to ~1e12; the two-sided independent resampling of
    numerator and denominator was also statistically wrong. The non-central t
    method has no such degeneracy. The interval is wide at n=3, but that width is
    the genuine uncertainty, not a numerical artifact.
"""
import json
import argparse
import numpy as np
from scipy import stats

METRICS = ["mAP50", "mAP75", "mAP50_95"]
PAIRS = [("full", "baseline"), ("dynamicconv", "baseline"), ("full", "dynamicconv")]


def dz_ci(d, alpha=0.05):
    """95% CI of Cohen's dz via the non-central t distribution."""
    n = len(d)
    sd = d.std(ddof=1)
    if sd == 0 or not np.isfinite(sd):
        return (float("nan"), float("nan"))
    dz = d.mean() / sd
    nc = dz * np.sqrt(n)
    lo = stats.nct.ppf(alpha / 2, n - 1, nc) / np.sqrt(n)
    hi = stats.nct.ppf(1 - alpha / 2, n - 1, nc) / np.sqrt(n)
    return (lo, hi)


def run(data, min_seed=3):
    groups = list(data.keys())
    seeds = None
    for g in groups:
        s = set(data[g].keys())
        seeds = s if seeds is None else (seeds & s)
    seeds = sorted(seeds, key=int)
    print("common seeds:", seeds, "| seeds per group:", len(seeds))
    if len(seeds) < min_seed:
        print("!! fewer than %d seeds; refusing to report significance (pre-declared gate)" % min_seed)
        return []

    rows = []
    for metric in METRICS:
        for a, b in PAIRS:
            if a not in data or b not in data:
                continue
            xa = np.array([data[a][s][metric] for s in seeds], dtype=float)
            xb = np.array([data[b][s][metric] for s in seeds], dtype=float)
            d = xa - xb
            n = len(d)
            m, sd = d.mean(), d.std(ddof=1)
            t, p = stats.ttest_rel(xa, xb)
            dz = m / (sd + 1e-12)
            lo, hi = dz_ci(d)
            se = sd / np.sqrt(n)
            tcrit = stats.t.ppf(0.975, n - 1)
            rows.append(dict(
                metric=metric, pair="%s - %s" % (a, b),
                mean_a=xa.mean(), std_a=xa.std(ddof=1),
                mean_b=xb.mean(), std_b=xb.std(ddof=1),
                mean_diff=m, std_diff=sd, t=t, p=p, dz=dz,
                dz_lo=lo, dz_hi=hi,
                diff_lo=m - tcrit * se, diff_hi=m + tcrit * se, n=n))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", default="results/metrics.json")
    ap.add_argument("--out", default="results/stats.json")
    ap.add_argument("--min-seed", type=int, default=3,
                    help="minimum number of common seeds; refuse conclusion below this")
    args = ap.parse_args()

    with open(args.metrics, encoding="utf-8") as f:
        data = json.load(f)
    rows = run(data, args.min_seed)
    if not rows:
        return

    hdr = ("metric", "pair", "meanA", "stdA", "meanB", "stdB",
           "diff", "t", "p", "dz", "dz_lo", "dz_hi", "CI_lo", "CI_hi")
    print("\t".join(hdr))
    for r in rows:
        print("\t".join([
            r["metric"], r["pair"],
            "%.2f" % r["mean_a"], "%.2f" % r["std_a"],
            "%.2f" % r["mean_b"], "%.2f" % r["std_b"],
            "%+.2f" % r["mean_diff"], "%.3f" % r["t"], "%.4f" % r["p"],
            "%.2f" % r["dz"], "%.2f" % r["dz_lo"], "%.2f" % r["dz_hi"],
            "%+.2f" % r["diff_lo"], "%+.2f" % r["diff_hi"]]))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("\nSaved %s" % args.out)


if __name__ == "__main__":
    main()
