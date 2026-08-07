#!/usr/bin/env python3
"""Run the full SCAR experiment grid.

This is a thin CLI wrapper around :func:`scar.experiment.run_experiment`. The
canonical artifact is ``notebooks/01_scar_pipeline.ipynb``, which is the code
that produced the released results; this entry point exists for running the same
pipeline from a terminal.

Examples
--------
Run the full grid into the default output root::

    python scripts/run_experiment.py

Run into a specific directory::

    SCAR_ROOT=/data/scar python scripts/run_experiment.py

The driver is resumable: re-running continues from the last completed
evaluation. See ``docs/REPRODUCING.md``.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=str, default=None,
                    help="output root (overrides $SCAR_ROOT; default ./scar_runs)")
    ap.add_argument("--figures", action="store_true",
                    help="render the publication figures after the run completes")
    args = ap.parse_args()

    if args.root:
        os.environ["SCAR_ROOT"] = args.root

    from scar.config import CFG, DRIVE_ROOT
    print(f"[run] output root : {DRIVE_ROOT}")
    print(f"[run] generators  : {', '.join(CFG['GENERATORS'])}")
    print(f"[run] datasets    : {', '.join(CFG['DATASETS'])}")
    print(f"[run] seeds       : {CFG['SEEDS']}")

    from scar.experiment import run_experiment
    run_experiment()

    if args.figures:
        from scar.figures import render_all
        render_all()

    print("\n[run] complete. Verify with: python scripts/verify_results.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
