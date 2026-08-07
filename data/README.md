# Datasets

Patient-level data is **not redistributed** in this repository. Each dataset below is public but
carries its own terms; retrieve them into this directory before running the full pipeline.

The pipeline downloads Diabetes-130 and SUPPORT2 automatically on first run. Synthea must be
generated locally because it is a simulator rather than a fixed file.

## 1. Diabetes 130-US Hospitals

Ten years of diabetic inpatient encounters. Fetched automatically via `ucimlrepo`.

```python
from ucimlrepo import fetch_ucirepo
diabetes = fetch_ucirepo(id=296)
```

Source: UCI Machine Learning Repository, dataset 296.
Reference: Strack et al., *BioMed Research International*, 2014.

As used in the paper: deduplicated to the first encounter per patient, ICD-9 primary diagnoses
grouped into thirteen clinical categories, 23 attributes, thirty-day readmission target,
40,000 mining rows and 8,000 holdout rows.

## 2. SUPPORT2

A critical-care prognostic cohort.

```bash
curl -o data/support2.csv https://hbiostat.org/data/repo/support2.csv
```

Source: Vanderbilt Department of Biostatistics data repository.
Reference: Knaus et al., *Annals of Internal Medicine*, 122(3), 1995.

As used in the paper: 18 attributes, in-hospital mortality target, 6,795 mining rows and
1,699 holdout rows.

## 3. Synthea

A rule-based patient simulator. Because its generation logic is public, it is the only dataset
with a **ground-truth constraint set**, which is what makes the mining-validity experiment
possible: pregnancy entails female sex, and a prostate condition entails male sex.

```bash
git clone https://github.com/synthetichealth/synthea.git
cd synthea && ./run_synthea -p 6000
```

Reference: Walonoski et al., *JAMIA*, 25(3), 2018. Clinical validity assessed independently by
Chen et al., *BMC Medical Informatics and Decision Making*, 19, 2019.

As used in the paper: 6,000 simulated patients, 10 attributes, mortality target, 5,163 mining
rows and 1,291 holdout rows.

## Layout expected by the pipeline

```
data/
├── diabetes130/      # populated automatically by ucimlrepo
├── support2.csv
└── synthea/          # Synthea CSV output directory
```

## A note on ethics

Diabetes-130 and SUPPORT2 are de-identified and publicly released for research. Synthea
contains no real patients. Nothing in this repository requires access to identifiable patient
data, and none should be committed to it — `.gitignore` excludes `data/` for that reason.
