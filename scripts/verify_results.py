#!/usr/bin/env python3
"""Recompute every headline claim in the paper directly from ``RESULTS_SNAPSHOT.csv``.

This is the fastest way to verify the paper's numbers. It needs no GPU, no
generators, and no dataset downloads: it reads the released results file and
recomputes each reported statistic from scratch, reporting PASS or FAIL against
the value printed in the manuscript.

Usage::

    python scripts/verify_results.py
    python scripts/verify_results.py --csv path/to/RESULTS_SNAPSHOT.csv
    python scripts/verify_results.py --verbose

Exit status is 0 when every check passes and 1 otherwise, so the script can be
used directly in continuous integration.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CSV = REPO / "results" / "RESULTS_SNAPSHOT.csv"

GENERATORS = ["GaussCopula", "CTGAN", "TVAE", "TabDiffusion", "GReaT-LLM"]
DATASETS = ["diabetes130", "support2", "synthea"]

GREEN, RED, DIM, BOLD, RESET = "\033[32m", "\033[31m", "\033[2m", "\033[1m", "\033[0m"


class Checker:
    """Accumulates checks and reports a pass/fail summary."""

    def __init__(self, verbose: bool = False) -> None:
        self.passed = 0
        self.failed = 0
        self.verbose = verbose

    def check(self, label: str, actual: float, expected: float, tol: float = 5e-4) -> None:
        ok = abs(actual - expected) <= tol
        self._record(ok, label, f"{actual:.4f}", f"{expected:.4f}")

    def check_int(self, label: str, actual: int, expected: int) -> None:
        self._record(actual == expected, label, str(actual), str(expected))

    def check_p(self, label: str, actual: float, threshold: float) -> None:
        """Assert a p-value is below (significant) or above (null) a threshold."""
        ok = actual < threshold if threshold < 0.05 else actual > 0.05
        self._record(ok, label, f"p={actual:.2e}", f"{'<' if threshold < 0.05 else '>'}{threshold:g}")

    def _record(self, ok: bool, label: str, actual: str, expected: str) -> None:
        if ok:
            self.passed += 1
            if self.verbose:
                print(f"  {GREEN}PASS{RESET}  {label:<52} {actual}")
        else:
            self.failed += 1
            print(f"  {RED}FAIL{RESET}  {label:<52} got {actual}, paper reports {expected}")

    def section(self, title: str) -> None:
        print(f"\n{BOLD}{title}{RESET}")

    def summary(self) -> int:
        total = self.passed + self.failed
        print(f"\n{BOLD}{'=' * 68}{RESET}")
        if self.failed == 0:
            print(f"{GREEN}{BOLD}ALL {total} CHECKS PASSED{RESET} "
                  f"{DIM}every headline number reproduces from the released results{RESET}")
        else:
            print(f"{RED}{BOLD}{self.failed} of {total} CHECKS FAILED{RESET}")
        print(f"{BOLD}{'=' * 68}{RESET}")
        return 0 if self.failed == 0 else 1


def paired(df: pd.DataFrame, metric: str, a: str, b: str) -> pd.DataFrame:
    """Pivot to paired (dataset, generator, seed) rows for two variants."""
    piv = df.pivot_table(index=["dataset", "generator", "seed"],
                         columns="variant", values=metric)
    return piv.dropna(subset=[a, b])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="path to RESULTS_SNAPSHOT.csv")
    ap.add_argument("--verbose", "-v", action="store_true", help="print passing checks too")
    args = ap.parse_args()

    if not args.csv.exists():
        print(f"{RED}Results file not found: {args.csv}{RESET}", file=sys.stderr)
        return 1

    df = pd.read_csv(args.csv)
    synth = df[df.variant != "Reference"].copy()
    orig = synth[synth.variant == "Original"]
    scar = synth[synth.variant == "SCAR"]
    reject = synth[synth.variant == "Rejection"]

    c = Checker(args.verbose)
    print(f"{BOLD}SCAR results verification{RESET}")
    print(f"{DIM}source: {args.csv}{RESET}")

    # ---------------------------------------------------------------- grid
    c.section("Experimental grid")
    c.check_int("total evaluations (75 cells x 3 variants)", len(synth), 225)
    c.check_int("Original-variant cells", len(orig), 75)
    c.check_int("distinct generators", synth.generator.nunique(), 5)
    c.check_int("distinct datasets", synth.dataset.nunique(), 3)
    c.check_int("seeds per cell", synth.seed.nunique(), 5)
    c.check_int("train-on-real reference rows", len(df[df.variant == "Reference"]), 3)

    # ------------------------------------------------------------- RQ1
    c.section("RQ1  Violation prevalence and generator dependence")
    per_cell = orig.groupby(["dataset", "generator"]).record_violation_rate.mean()
    c.check("minimum cell violation rate (GReaT / SUPPORT2)", 100 * per_cell.min(), 0.07, tol=0.01)
    c.check("maximum cell violation rate (GaussCopula / SUPPORT2)", 100 * per_cell.max(), 69.38, tol=0.01)

    per_gen = 100 * orig.groupby("generator").record_violation_rate.mean()
    for gen, expected in [("GReaT-LLM", 1.36), ("TVAE", 1.97), ("CTGAN", 9.57),
                          ("GaussCopula", 35.98), ("TabDiffusion", 38.94)]:
        c.check(f"mean violation rate, {gen}", per_gen[gen], expected, tol=0.01)

    per_gen_crit = 100 * orig.groupby("generator").critical_violation_rate.mean()
    for gen, expected in [("TVAE", 0.04), ("GReaT-LLM", 0.49), ("CTGAN", 0.94),
                          ("TabDiffusion", 3.44), ("GaussCopula", 5.51)]:
        c.check(f"mean safety-critical rate, {gen}", per_gen_crit[gen], expected, tol=0.01)

    synthea_gc = orig[(orig.dataset == "synthea") & (orig.generator == "GaussCopula")]
    c.check("Synthea/GaussCopula violation rate", 100 * synthea_gc.record_violation_rate.mean(), 10.07, tol=0.01)
    c.check("Synthea/GaussCopula safety-critical rate", 100 * synthea_gc.critical_violation_rate.mean(), 10.02, tol=0.01)

    # ------------------------------------------------------------- RQ2
    c.section("RQ2  Fidelity metrics do not measure semantic validity")
    for metric, label, expected in [
        ("quality_score", "SDMetrics quality vs violation rate", 0.030),
        ("col_shapes", "Column Shapes vs violation rate", 0.704),
        ("pair_trends", "Column Pair Trends vs violation rate", -0.113),
        ("prdc_precision", "PRDC precision vs violation rate", -0.902),
        ("authenticity", "Authenticity vs violation rate", 0.843),
    ]:
        rho, _ = stats.spearmanr(orig[metric], orig.record_violation_rate)
        c.check(f"Spearman rho, {label}", rho, expected, tol=0.002)

    _, p_quality = stats.spearmanr(orig.quality_score, orig.record_violation_rate)
    c.check("p-value, SDMetrics quality correlation", p_quality, 0.798, tol=0.002)
    _, p_auth = stats.spearmanr(orig.authenticity, orig.record_violation_rate)
    c.check_p("authenticity correlation is significant", p_auth, 1e-15)

    # DCR delusion: SUPPORT2 / GaussCopula
    gc_s2 = orig[(orig.dataset == "support2") & (orig.generator == "GaussCopula")]
    gc_s2_scar = scar[(scar.dataset == "support2") & (scar.generator == "GaussCopula")]
    c.check("DCR ratio before repair (SUPPORT2/GaussCopula)", gc_s2.dcr_ratio.mean(), 6.7107, tol=0.001)
    c.check("DCR ratio after repair", gc_s2_scar.dcr_ratio.mean(), 1.6689, tol=0.001)
    c.check("MIA AUC before repair", gc_s2.mia_auc.mean(), 0.4988, tol=0.001)
    c.check("MIA AUC after repair", gc_s2_scar.mia_auc.mean(), 0.4972, tol=0.001)

    # ------------------------------------------------------------- RQ3
    c.section("RQ3  SCAR eliminates violations without collateral damage")
    c.check("mean violation rate, Original", orig.record_violation_rate.mean(), 0.1756)
    c.check("mean violation rate, SCAR", scar.record_violation_rate.mean(), 0.0000)
    c.check("mean safety-critical rate, Original", orig.critical_violation_rate.mean(), 0.0208)
    c.check("mean safety-critical rate, SCAR", scar.critical_violation_rate.mean(), 0.0000)
    c.check_int("cells with zero violations after SCAR", int((scar.record_violation_rate == 0).sum()), 75)
    c.check_int("records dropped by SCAR", int(scar.n_dropped.sum()), 0)

    for metric, label, sig in [("record_violation_rate", "violation rate", True),
                               ("critical_violation_rate", "safety-critical rate", True),
                               ("quality_score", "fidelity", True),
                               ("auroc_xgb", "TSTR AUROC", False),
                               ("mia_auc", "membership-inference AUC", False)]:
        piv = paired(synth, metric, "Original", "SCAR")
        _, p = stats.wilcoxon(piv["Original"], piv["SCAR"])
        c.check_p(f"Wilcoxon, Original vs SCAR: {label}", p, 1e-5 if sig else 0.05)

    c.check("mean fidelity, Original", orig.quality_score.mean(), 0.8496)
    c.check("mean fidelity, SCAR", scar.quality_score.mean(), 0.8684)
    piv_q = paired(synth, "quality_score", "Original", "SCAR")
    c.check_int("cells where fidelity improves", int((piv_q["SCAR"] > piv_q["Original"]).sum()), 54)
    c.check("mean Column Pair Trends, Original", orig.pair_trends.mean(), 0.7896)
    c.check("mean Column Pair Trends, SCAR", scar.pair_trends.mean(), 0.8293)

    # ------------------------------------------------------------- RQ4
    c.section("RQ4  SCAR dominates rejection sampling")
    c.check("mean TV shift, Rejection", reject.tv_shift_vs_original.mean(), 0.0140)
    c.check("mean TV shift, SCAR", scar.tv_shift_vs_original.mean(), 0.0080)
    reduction = 100 * (1 - scar.tv_shift_vs_original.mean() / reject.tv_shift_vs_original.mean())
    c.check("distortion reduction vs rejection (%)", reduction, 42.9, tol=0.2)

    retained = synth.pivot_table(index=["dataset", "generator"], columns="variant", values="n_rows")
    rej_pct = 100 * retained["Rejection"] / retained["Original"]
    scar_pct = 100 * retained["SCAR"] / retained["Original"]
    c.check("mean records retained, Rejection (%)", rej_pct.mean(), 82.4, tol=0.1)
    c.check("mean records retained, SCAR (%)", scar_pct.mean(), 100.0, tol=0.01)
    c.check("worst-case retention, Rejection (%)", rej_pct.min(), 30.6, tol=0.1)

    piv_tv = paired(synth, "tv_shift_vs_original", "Rejection", "SCAR")
    _, p_tv = stats.wilcoxon(piv_tv["Rejection"], piv_tv["SCAR"])
    c.check_p("Wilcoxon, SCAR vs Rejection: TV shift", p_tv, 1e-10)

    # --------------------------------------------------- orthogonality
    c.section("Orthogonality of validity and utility")
    tvae_d130 = orig[(orig.dataset == "diabetes130") & (orig.generator == "TVAE")]
    c.check("TVAE/Diabetes-130 violation rate (%)", 100 * tvae_d130.record_violation_rate.mean(), 0.23, tol=0.01)
    c.check("TVAE/Diabetes-130 TSTR AUROC", tvae_d130.auroc_xgb.mean(), 0.5000, tol=0.001)
    td_s2 = orig[(orig.dataset == "support2") & (orig.generator == "TabDiffusion")]
    c.check("TabDiffusion/SUPPORT2 violation rate (%)", 100 * td_s2.record_violation_rate.mean(), 51.41, tol=0.01)
    c.check("TabDiffusion/SUPPORT2 TSTR AUROC", td_s2.auroc_xgb.mean(), 0.8172, tol=0.001)

    # ------------------------------------------------------------ cost
    c.section("Repair cost")
    c.check("mean SCAR repair time (s)", scar.repair_seconds.mean(), 0.51, tol=0.01)
    c.check("maximum SCAR repair time (s)", scar.repair_seconds.max(), 1.27, tol=0.01)
    c.check("mean cells modified", scar.cells_changed.mean(), 4452.7, tol=0.1)
    c.check("mean unique-record fraction, Original", orig.unique_frac.mean(), 0.9997)

    return c.summary()


if __name__ == "__main__":
    sys.exit(main())
