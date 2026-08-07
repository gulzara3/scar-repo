# Reproduction guide

Three levels, from fastest to most complete. Level 1 needs nothing but a laptop.

---

## Level 1 — Verify the published numbers (30 seconds, no GPU)

```bash
pip install -r requirements-core.txt
python scripts/verify_results.py --verbose
```

Recomputes all 62 headline statistics from `results/RESULTS_SNAPSHOT.csv` and checks each
against the value printed in the manuscript. Exits non-zero on any mismatch.

This is the level most readers want: it confirms the reported numbers follow from the released
data without re-running a day of GPU compute.

---

## Level 2 — Exercise the algorithms (2 minutes, no GPU)

```bash
PYTHONPATH=src pytest tests/ -v
```

39 tests covering the constraint engine and the repair operator, including:

- predicate evaluation for all supported operators;
- violation detection for all four constraint types;
- the audit metrics, including the severity-3 safety-critical rate;
- the classical miners;
- the statistical validation gate, including the case that motivates conditioning on the
  antecedent rather than testing the marginal rate;
- every property claimed of Algorithm 2: zero residual violations, full record retention,
  marginal-preserving order repair, donor-pool provenance of replacements, and lower
  distortion than deletion.

You can also drive the engine directly on your own tables; see the example in the README.

---

## Level 3 — Re-run the full experiment (about a day on one GPU)

### Requirements

- CUDA GPU with at least 16 GB (the published run used a single NVIDIA L4, 24 GB)
- 32 GB system RAM (published run: 53 GB)
- About 20 GB of disk for artifacts
- Python 3.10 or newer

### Steps

```bash
pip install -r requirements.txt
# retrieve the datasets — see data/README.md
export SCAR_ROOT=/path/with/space          # defaults to ./scar_runs
python scripts/run_experiment.py
```

Or open `notebooks/01_scar_pipeline.ipynb`, which is the canonical artifact and the exact code
that produced `results/`. It runs top to bottom in Colab or Jupyter.

### What it does

The grid is 5 generators × 3 datasets × 5 seeds. Each cell is evaluated in three variants
(Original, Rejection, SCAR), giving 225 evaluations plus 3 train-on-real reference rows.

Runtime is dominated by generator fitting, not by SCAR. Repair itself averages 0.51 s per
20,000-record table.

### Resumability

The driver is designed to survive interruption:

- every evaluation is appended to a JSONL ledger and fsync'd;
- a run lock prevents two processes writing to one output root;
- results are never rebuilt from a directory listing, so a stale or partial filesystem view
  cannot silently truncate a completed run;
- an integrity gate prints a per-cell matrix and refuses to declare a run complete until all
  15 cells are present at all 5 seeds.

Re-running the driver continues from where it stopped. To clear a lock left by a crashed run,
set `FORCE_UNLOCK = True` in `src/scar/config.py`.

### Expected variation

Generator training is stochastic and hardware-dependent. Violation rates and the direction and
significance of every reported effect are stable across seeds, but exact values will differ in
the third or fourth decimal place on different hardware or library versions. The paired
statistics (Wilcoxon signed-rank across the 75 cells) are the claims to check, not individual
cell values.

---

## Configuration

Master switches live at the top of `src/scar/config.py`, with the exact values used for the
published run:

| Switch | Published value | Effect |
|---|---|---|
| `QUICK_TEST` | `False` | `True` runs a fast smoke test; results are **not** publishable |
| `INCLUDE_GREAT` | `True` | GReaT LLM generator; `False` gives a faster n = 60 grid |
| `INCLUDE_DIFF` | `True` | Tabular diffusion generator |
| `USE_LLM_MINER` | `True` | LLM constraint proposer in hybrid mining |
| `FORCE_UNLOCK` | `False` | Set `True` only to clear a stale lock |

Key hyperparameters, also in `config.py`: admission tolerance `tau = 0.005`, support floor 50,
cardinality cap 40, association budget 30 rules, repair pass budget `P = 5`, and 20,000
synthetic records per seed.

---

## Regenerating the figures

```bash
PYTHONPATH=src python -m scar.figures
```

Reads the ledger and writes all seven publication figures. `notebooks/02_figure_fixes.ipynb`
contains the corrected convergence and retention figures described in the manuscript.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'xgboost'` (or `sdv`, `torch`)** — you installed
`requirements-core.txt`. Install the full `requirements.txt` for the pipeline. Verification and
tests do not need these.

**A stale lock blocks the run** — set `FORCE_UNLOCK = True` in `config.py`, run once, set it
back.

**Out of GPU memory** — set `INCLUDE_GREAT = False` for a 4-generator, n = 60 grid, or reduce
`N_SYNTH` in `config.py`.

**Verification fails after re-running the experiment** — expected. `verify_results.py` checks
the *released* results; point it at your own run with `--csv path/to/your.csv` and compare
directions and significance rather than exact decimals.
