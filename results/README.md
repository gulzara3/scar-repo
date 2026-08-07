# Released results

These are the exact result artifacts behind every number in the manuscript.

| File | Contents |
|---|---|
| `RESULTS_SNAPSHOT.csv` | 228 rows: 75 cells × 3 variants (Original, Rejection, SCAR) plus 3 train-on-real reference rows |
| `results_ledger.jsonl` | The append-only ledger the run wrote, one JSON object per evaluation |

## Verifying them

```bash
python ../scripts/verify_results.py
```

This recomputes all 62 headline statistics from `RESULTS_SNAPSHOT.csv` and reports PASS or FAIL
against the values printed in the manuscript. It requires no GPU and no dataset access.

## Schema

Each row is one evaluation of one table.

| Column | Meaning |
|---|---|
| `dataset`, `generator`, `seed`, `variant` | Cell identity |
| `record_violation_rate` | Fraction of records violating at least one constraint |
| `critical_violation_rate` | Fraction violating at least one severity-3 constraint |
| `weighted_violation_score` | Severity-weighted violation score |
| `n_constraints`, `n_constraints_violated` | Constraint set size and how many were breached |
| `quality_score`, `col_shapes`, `pair_trends` | SDMetrics fidelity and its two components |
| `prdc_precision`, `prdc_recall`, `prdc_density`, `prdc_coverage` | Geometric metrics |
| `authenticity` | Sample-level authenticity |
| `auroc_xgb`, `f1_xgb`, `auroc_lr` | Train-on-synthetic, test-on-real utility |
| `dcr_ratio`, `mia_auc` | Distance-to-closest-record ratio and membership-inference AUC |
| `tv_shift_vs_original` | Marginal total-variation shift against the unrepaired parent |
| `n_rows`, `n_dropped`, `cells_changed`, `repair_seconds` | Repair cost and record accounting |
| `unique_frac` | Fraction of distinct records, used as a mode-collapse check |

## Why a ledger

Results are appended, never rewritten, and are never reassembled from a directory listing. An
earlier iteration of this work lost a day to a stale filesystem view that silently truncated a
run; the ledger, a run lock, and an integrity gate that refuses to declare a partial run
complete are the direct response. `results_ledger.jsonl` is retained here so the snapshot can
be regenerated and audited independently.
