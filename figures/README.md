# Figures

Published figures, numbered as in the manuscript.

| File | Manuscript | Shows |
|---|---|---|
| `figure_1_architecture.png` / `.svg` | Fig. 1 | The SCAR framework: mining, validation gate, audit, repair |
| `figure_2_violation_prevalence.png` | Fig. 2 | RQ1: violation rates by generator and dataset, with the safety-critical subrate |
| `figure_3_constraint_heatmap.png` | Suppl. Fig. S1 | Which constraints break, and for which generator |
| `figure_4_rq2_fidelity_scatter.png` | Fig. 4 | RQ2: fidelity and authenticity against violation rate |
| `figure_5_repair_effect.png` | Fig. 5 | RQ3–RQ4: violation, fidelity, utility and privacy by variant |
| `figure_6_mining_validity.png` | Fig. 6 | RQ5: held-out precision and ground-truth recall |
| `figure_7_scar_vs_rejection.png` | Fig. 7 | RQ4: distortion and records retained, SCAR versus rejection |
| `figure_8_convergence.png` | Suppl. Fig. S2 | Generator training convergence |
| `figure_8_convergence_compact.svg` | Suppl. Fig. S2 | Compact vector version, sized for a double-column layout |

Regenerate from the results ledger with:

```bash
PYTHONPATH=src python -m scar.figures
```
