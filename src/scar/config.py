"""Experiment configuration and seeding.

Central configuration object and deterministic seeding across NumPy, Python,
and PyTorch.

Extracted verbatim from the reference notebook ``notebooks/01_scar_pipeline.ipynb``,
which is the canonical artifact that produced the results in ``results/``.
The notebook remains the recommended entry point for a full run; these modules
exist so the implementation can be read, imported, and unit-tested in isolation.
"""

from __future__ import annotations

import os
import random
import numpy as np

try:  # torch is only needed for the neural generators
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:  # pragma: no cover
    torch = None
    DEVICE = "cpu"


# ----------------------------------------------------------------- switches
# Master switches, reproduced with the exact values used for the published run.
# QUICK_TEST=True runs a fast smoke test whose results are NOT publishable.
QUICK_TEST    = False   # False = the real, publishable run
INCLUDE_GREAT = True    # GReaT LLM generator (slow); False gives a faster n=60 grid
INCLUDE_DIFF  = True    # tabular diffusion generator
USE_LLM_MINER = True    # LLM constraint proposer in hybrid mining
FORCE_UNLOCK  = False   # set True only to clear a stale lock after a crash

# Output root. In the published run this was a mounted Google Drive folder; it is
# environment-configurable here so the pipeline runs unchanged outside Colab.
DRIVE_ROOT = os.environ.get("SCAR_ROOT", os.path.abspath("./scar_runs"))
LOCAL_ROOT = os.environ.get("SCAR_LOCAL_ROOT", os.path.abspath("./scar_local"))
os.makedirs(DRIVE_ROOT, exist_ok=True)
os.makedirs(LOCAL_ROOT, exist_ok=True)

def build_config():
    if QUICK_TEST:
        c = dict(DATASETS=["support2", "synthea", "diabetes130"], SEEDS=[0],
                 N_REAL_TRAIN=4000, N_REAL_HOLDOUT=2000, N_SYNTH=4000,
                 CTGAN_EPOCHS=10, TVAE_EPOCHS=10, GREAT_EPOCHS=1, GREAT_TRAIN_ROWS=1500,
                 GREAT_SAVE_STEPS=50, DIFF_EPOCHS=40, DIFF_T=200, SYNTHEA_N=1500,
                 RETRAIN_PER_SEED_GENS=[], INCLUDE_GREAT=False)
    else:
        c = dict(DATASETS=["diabetes130", "support2", "synthea"], SEEDS=[0, 1, 2, 3, 4],
                 N_REAL_TRAIN=40000, N_REAL_HOLDOUT=8000, N_SYNTH=20000,
                 CTGAN_EPOCHS=300, TVAE_EPOCHS=300, GREAT_EPOCHS=20, GREAT_TRAIN_ROWS=12000,
                 GREAT_SAVE_STEPS=500, DIFF_EPOCHS=600, DIFF_T=1000, SYNTHEA_N=6000,
                 RETRAIN_PER_SEED_GENS=["GaussCopula", "CTGAN", "TVAE", "TabDiffusion"],
                 INCLUDE_GREAT=INCLUDE_GREAT)
    c.update(MASTER_SEED=42, INCLUDE_DIFF=INCLUDE_DIFF, USE_LLM_MINER=USE_LLM_MINER,
             TAU_SEMANTIC=0.005, TAU_ASSOC=0.001, MIN_SUPPORT=50, MAX_CARDINALITY=40,
             MAX_ASSOC_RULES=30, REPAIR_MAX_PASSES=5, QUALITY_SUBSAMPLE=6000,
             DIST_SUBSAMPLE=2000, PRDC_K=5, DCR_N_QUERY=2000, DCR_N_REF=8000, MIA_N=2000,
             LLM_MINER_MODEL="Qwen/Qwen2.5-1.5B-Instruct")
    c["GENERATORS"] = (["GaussCopula", "CTGAN", "TVAE"]
                       + (["TabDiffusion"] if c["INCLUDE_DIFF"] else [])
                       + (["GReaT-LLM"] if c["INCLUDE_GREAT"] else []))
    return c


CFG = build_config()
cfg_path = os.path.join(DRIVE_ROOT, "config.json")
if os.path.isfile(cfg_path):
    try:
        saved = json.load(open(cfg_path))
        if saved.get("mode") == MODE and saved.get("generators") == CFG["GENERATORS"]:
            print("[config] matches the frozen config on Drive (resumed run).")
        else:
            print("[config] NOTE: config differs from the previous run in this folder.")
    except Exception:
        pass


def freeze_config():
    """Write the frozen run manifest to the output root.

    In the notebook this executed at import time. It is an explicit call here so
    that importing :mod:`scar.config` has no side effects and does not create a
    circular dependency with :mod:`scar.ledger`. Behaviour when called is
    identical to the notebook.
    """
    from .ledger import save_json_verified
    save_json_verified(cfg_path, dict(mode=MODE, generators=CFG["GENERATORS"],
                                      datasets=CFG["DATASETS"], seeds=CFG["SEEDS"], cfg=CFG))
    return cfg_path



def set_all_seeds(s):
    random.seed(s); np.random.seed(s)
    if torch is not None:
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)


def retrains_per_seed(g):
    return g in set(CFG.get("RETRAIN_PER_SEED_GENS", []))


set_all_seeds(CFG["MASTER_SEED"])
N_CELLS = len(CFG["DATASETS"]) * len(CFG["GENERATORS"])
N_EXPECTED_ORIG = N_CELLS * len(CFG["SEEDS"])
print(f"\n[config] {len(CFG['DATASETS'])} datasets x {len(CFG['GENERATORS'])} generators "
      f"x {len(CFG['SEEDS'])} seeds")
print(f"[config] target: {N_CELLS} cells, n={N_EXPECTED_ORIG} Original variants")
if QUICK_TEST:
    print("\n" + "!" * 78 + "\n!! QUICK_TEST=True — validation only, NOT publishable.\n" + "!" * 78)
