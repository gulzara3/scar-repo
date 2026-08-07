# Contributing

Thanks for your interest. Issues and pull requests are both welcome.

## Before opening a pull request

```bash
pip install -r requirements-core.txt
PYTHONPATH=src pytest tests/ -v      # all tests must pass
python scripts/verify_results.py     # all checks must pass
```

Both run in CI on Python 3.10, 3.11 and 3.12, so a change that breaks either will be caught.

## What is most useful

- **Bug reports.** Please include the Python version, the command you ran, and the full
  traceback. A minimal reproducing table is ideal.
- **New constraint types.** The DSL in `src/scar/constraints.py` covers `range`, `domain`,
  `ordering`, and `implication`. Multi-tuple denial constraints are the natural next step and
  are noted as future work in the manuscript.
- **Additional generators.** `src/scar/generators.py` wraps each generator behind a small
  interface; adding one should not require touching the audit or repair code.
- **Downstream tasks sensitive to violations.** The manuscript notes that TSTR AUROC is
  largely insensitive to semantic violations. A task where invalid records demonstrably
  corrupt the answer would strengthen the argument considerably.

## Conventions

- Follow the existing style: type hints where they clarify, NumPy-style docstrings on public
  functions, and no single-letter names outside short comprehensions.
- Add a test for any behavioural change. Tests live in `tests/` and should exercise the real
  module, not a reimplementation.
- Keep `scripts/verify_results.py` passing. If a change alters a published number, say so
  explicitly in the pull request rather than adjusting the expected value quietly.

## Scope

This repository accompanies a manuscript under review. Changes that alter the released results
in `results/` will not be merged, since those are the artifact the paper reports. Improvements
to the code, tests, documentation, and tooling are all in scope.
