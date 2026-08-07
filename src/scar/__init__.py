"""SCAR: Semantic Constraint Auditing and Repair for synthetic tabular health data.

SCAR mines integrity constraints from real data, audits the output of a black-box
generative model against them, and repairs violating records in place by
minimal-distortion donor-pool resampling.

The package is organised as follows:

===================  ==========================================================
``constraints``      Constraint DSL, audit engine, classical miners, validation gate
``repair``           SCAR repair operator (Algorithm 2) and rejection baseline
``mining``           LLM proposer and the hybrid mining driver (Algorithm 1)
``metrics``          Fidelity, geometric, utility, and privacy metrics
``datasets``         Dataset loaders and expert knowledge banks
``generators``       The five evaluated synthetic data generators
``experiment``       Resumable, ledger-backed experiment driver
``ledger``           Durable append-only result storage
``figures``          Publication figure rendering
``config``           Configuration and deterministic seeding
===================  ==========================================================

The canonical runnable artifact is ``notebooks/01_scar_pipeline.ipynb``. These
modules are the same code, extracted so it can be read and tested in isolation.

Note that :mod:`generators` requires optional heavy dependencies (SDV, PyTorch,
Transformers); the constraint, repair, and metric modules do not, and can be
imported and used on their own.
"""

__version__ = "1.0.0"
__all__ = [
    "constraints",
    "repair",
    "mining",
    "metrics",
    "datasets",
    "generators",
    "experiment",
    "ledger",
    "figures",
    "config",
]
