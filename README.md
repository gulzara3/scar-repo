# SCAR: Semantic Constraint Auditing and Repair

**Auditing and repairing semantic constraint violations in synthetic tabular health data.**

[![Tests](https://github.com/USERNAME/scar/actions/workflows/tests.yml/badge.svg)](https://github.com/USERNAME/scar/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Deep generative models are increasingly used to synthesise tabular health records, yet their
output routinely violates elementary domain semantics: pregnant male patients, prostate
conditions in female patients, deceased patients recorded as readmitted. SCAR is a
generator-agnostic framework that mines integrity constraints from real data, audits a
black-box generator's output against them, and repairs violating records in place.

> **Status.** The accompanying manuscript is under review. This repository is released so the
> results can be independently verified and the method reused. See [Citation](#citation).

---

## Why this exists

The evaluation metrics in standard use measure *distributional geometry* — how the synthetic
point cloud sits relative to the real one. None measures *logical admissibility*: whether an
individual record could describe a possible patient. Across 5 generators × 3 datasets × 5 seeds
(n = 75) we find:

| Finding | Evidence |
|---|---|
| Violations are prevalent and generator-dependent | 0.07 % to 69.38 % of records |
| The aggregate fidelity score does not detect them | Spearman ρ = +0.03, p = 0.80 |
| Two common metrics *reward* invalidity | Column shapes ρ = +0.70; authenticity ρ = +0.84 |
| SCAR eliminates violations at no cost | 17.56 % → 0, fidelity 0.8496 → 0.8684, utility unchanged |
| SCAR beats the only post-hoc alternative | Half the distortion, 100 % of records retained vs 82.4 % |

Distinct failure modes by architecture: diffusion models violate **numeric range** constraints,
copulas violate **cross-column logical** constraints.

---

## Verify the results in 30 seconds

No GPU, no dataset downloads, no generators required. The released results file is in
`results/`, and this script recomputes every headline number in the paper from it:

```bash
git clone https://github.com/USERNAME/scar.git && cd scar
pip install -r requirements.txt
python scripts/verify_results.py
```

```
SCAR results verification

Experimental grid
RQ1  Violation prevalence and generator dependence
RQ2  Fidelity metrics do not measure semantic validity
RQ3  SCAR eliminates violations without collateral damage
RQ4  SCAR dominates rejection sampling
Orthogonality of validity and utility
Repair cost

====================================================================
ALL 62 CHECKS PASSED  every headline number reproduces from the released results
====================================================================
```

Use `--verbose` to print each check individually. The script exits non-zero on any failure, so
it can be wired straight into CI.

---

## Repository layout

```
scar/
├── notebooks/
│   ├── 01_scar_pipeline.ipynb     # canonical end-to-end pipeline (produced the results)
│   └── 02_figure_fixes.ipynb      # figure regeneration utilities
├── src/scar/
│   ├── constraints.py             # constraint DSL, audit engine, miners, validation gate
│   ├── repair.py                  # SCAR repair operator (Alg. 2) + rejection baseline
│   ├── mining.py                  # LLM proposer, hybrid mining driver (Alg. 1)
│   ├── metrics.py                 # fidelity, PRDC, authenticity, TSTR, MIA, DCR
│   ├── datasets.py                # dataset loaders and expert knowledge banks
│   ├── generators.py              # the five evaluated generators
│   ├── experiment.py              # resumable, ledger-backed driver
│   ├── ledger.py                  # durable append-only result storage
│   ├── figures.py                 # publication figures
│   └── config.py                  # configuration and deterministic seeding
├── scripts/
│   ├── verify_results.py          # recompute every paper claim from results/
│   └── run_experiment.py          # CLI entry point for a full run
├── results/                       # released results: snapshot CSV + append-only ledger
├── figures/                       # published figures
├── tests/                         # unit tests for the constraint engine and repair operator
├── docs/REPRODUCING.md            # full reproduction guide
└── data/README.md                 # how to obtain the three datasets
```

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Verification and the unit tests need only the core scientific stack (pandas, numpy, scipy).
Running the **full pipeline** additionally needs `sdv`, `xgboost`, `torch`, and `transformers`,
and a CUDA GPU is strongly recommended. See [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

---

## Using SCAR on your own data

The constraint engine and repair operator are self-contained and depend only on pandas and numpy:

```python
import pandas as pd
from scar.constraints import audit, validate_candidates
from scar.repair import scar_repair

# 1. Define or mine constraints, then gate them against real data.
rule = {
    "name": "gender=M -> pregnancy=No", "ctype": "implication", "severity": 3,
    "if":   [{"col": "gender",    "op": "==", "value": "M"}],  "if_mode": "all",
    "then": [{"col": "pregnancy", "op": "==", "value": "No"}], "then_mode": "all",
}
kept, rejected = validate_candidates([rule], real_df, tau=0.005, min_sup=50)

# 2. Audit the synthetic table.
report = audit(synthetic_df, kept)
print(report["record_violation_rate"], report["critical_violation_rate"])

# 3. Repair it, keeping every record.
repaired, info = scar_repair(synthetic_df, kept, seed=0)
print(info["n_dropped"], info["cells_changed"])   # 0 dropped, minimal cells touched
```

The four constraint types are `range`, `domain`, `ordering`, and `implication`; the last
subsumes functional dependencies with constant consequents, association rules, and the unary
denial constraints that dominate clinical semantics.

**Severity** is `1` for syntactic constraints, `2` for statistical dependencies, and `3` for
physical or clinical impossibility. The severity-3 subset drives the safety-critical
violation rate reported separately throughout the paper.

---

## Reproducing the full experiment

```bash
python scripts/run_experiment.py --help
```

The grid is 5 generators × 3 datasets × 5 seeds, evaluated in three variants (Original,
Rejection, SCAR) for 225 evaluations plus 3 train-on-real references. On a single NVIDIA L4
(24 GB) the complete run takes on the order of a day, dominated by generator fitting.

The driver is **resumable**. Every evaluation is appended to a JSONL ledger and a run lock
prevents concurrent writes, so an interrupted run continues where it stopped and results are
never rebuilt from a directory listing. An integrity gate refuses to declare a run complete
until all 15 cells are present.

Set the output root with `SCAR_ROOT` (defaults to `./scar_runs`).

---

## Testing

```bash
PYTHONPATH=src pytest tests/ -v
```

39 tests cover the predicate evaluator, violation detection, the audit metrics, the classical
miners, the statistical validation gate (including the case that motivates conditioning on the
antecedent), and every property claimed of the repair operator: zero residual violations,
full record retention, marginal-preserving order repair, donor-pool provenance of replacement
values, and lower distortion than deletion.

---

## Data

The three datasets are **not redistributed** here. Diabetes-130 and SUPPORT2 are public but
carry their own terms, and Synthea is generated locally. See [`data/README.md`](data/README.md)
for one-command retrieval of each.

---

## Notes on the code

`notebooks/01_scar_pipeline.ipynb` is the canonical artifact: it is the code that produced
everything in `results/`. The modules under `src/scar/` are the same code extracted so it can
be read, imported, and unit-tested in isolation.

Two adaptations were made during extraction, both documented in the source: the output root is
environment-configurable rather than a hard-coded mounted Drive path, and writing the frozen
run manifest is an explicit `freeze_config()` call rather than an import-time side effect.
Neither changes behaviour. `metrics.py` and `generators.py` require the optional heavy
dependencies (`xgboost`, `sdv`, `torch`) and will not import without them; the constraint,
repair, and mining modules have no such requirement.

---

## Citation

**This work is not yet published.** The manuscript is under review, and no citation is
available. Please do not cite this repository as a published paper.

If you use the code or results in the meantime, please link to this repository and note that
the work is under review. A full citation and DOI will be added here on acceptance, and
[`CITATION.cff`](CITATION.cff) will be updated at the same time.

---

## License

Released under the [MIT License](LICENSE). The datasets carry their own separate terms; see
[`data/README.md`](data/README.md).

## Contributing

Issues and pull requests are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Please run the
test suite and `scripts/verify_results.py` before opening a PR.
