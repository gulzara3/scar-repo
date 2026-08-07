"""Unit tests for the SCAR repair operator and the rejection-sampling baseline.

These verify the properties the paper claims for Algorithm 2: that repair drives
the violation rate to zero, retains every record, draws replacements only from
synthetic donors, and distorts the marginals less than deletion does.

Run with::

    pytest tests/ -v
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scar.constraints import any_violation_mask, audit
from scar.repair import marginal_tv_shift, rejection_baseline, scar_repair


def implication(name, if_preds, then_preds, severity=3):
    return dict(name=name, ctype="implication", severity=severity,
                **{"if": if_preds, "if_mode": "all",
                   "then": then_preds, "then_mode": "all"})


PREGNANCY_RULE = implication(
    "gender=M -> pregnancy=No",
    [{"col": "gender", "op": "==", "value": "M"}],
    [{"col": "pregnancy", "op": "==", "value": "No"}],
)

AGE_RANGE = dict(name="range::age", ctype="range", col="age",
                 low=18.0, high=95.0, severity=1)

ORDER_RULE = dict(name="order::admit<=discharge", ctype="ordering",
                  col_low="admit_day", col_high="discharge_day", severity=1)


@pytest.fixture
def dirty_synthetic() -> pd.DataFrame:
    """A synthetic table with a known, controlled set of violations.

    Of 200 records, 40 are pregnant males (a severity-3 impossibility), 15 carry
    an out-of-range age, and 10 have a discharge day preceding admission.
    """
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "gender": rng.choice(["M", "F"], n),
        "pregnancy": ["No"] * n,
        "age": rng.integers(20, 90, n).astype(float),
        "admit_day": rng.integers(1, 20, n).astype(float),
        "discharge_day": rng.integers(21, 40, n).astype(float),
        "diabetesMed": rng.choice(["Yes", "No"], n),
    })
    df.loc[:39, "gender"] = "M"
    df.loc[:39, "pregnancy"] = "Yes"          # 40 impossible records
    df.loc[100:114, "age"] = 130.0            # 15 out-of-range ages
    df.loc[150:159, "discharge_day"] = 1.0    # 10 reversed orderings
    return df


ALL_RULES = [PREGNANCY_RULE, AGE_RANGE, ORDER_RULE]


class TestScarRepair:
    def test_eliminates_all_violations(self, dirty_synthetic):
        repaired, _ = scar_repair(dirty_synthetic, ALL_RULES, seed=0)
        assert audit(repaired, ALL_RULES)["record_violation_rate"] == 0.0

    def test_eliminates_safety_critical_violations(self, dirty_synthetic):
        before = audit(dirty_synthetic, ALL_RULES)["critical_violation_rate"]
        repaired, _ = scar_repair(dirty_synthetic, ALL_RULES, seed=0)
        assert before > 0
        assert audit(repaired, ALL_RULES)["critical_violation_rate"] == 0.0

    def test_retains_every_record(self, dirty_synthetic):
        repaired, info = scar_repair(dirty_synthetic, ALL_RULES, seed=0)
        assert len(repaired) == len(dirty_synthetic)
        assert info["n_dropped"] == 0

    def test_reports_cells_changed(self, dirty_synthetic):
        _, info = scar_repair(dirty_synthetic, ALL_RULES, seed=0)
        assert info["cells_changed"] > 0
        total_cells = dirty_synthetic.shape[0] * dirty_synthetic.shape[1]
        assert info["cells_changed"] < total_cells, "repair must be minimal, not wholesale"

    def test_is_deterministic_under_a_fixed_seed(self, dirty_synthetic):
        a, _ = scar_repair(dirty_synthetic, ALL_RULES, seed=7)
        b, _ = scar_repair(dirty_synthetic, ALL_RULES, seed=7)
        pd.testing.assert_frame_equal(a, b)

    def test_leaves_a_clean_table_untouched(self, dirty_synthetic):
        clean, _ = scar_repair(dirty_synthetic, ALL_RULES, seed=0)
        again, info = scar_repair(clean, ALL_RULES, seed=0)
        assert info["cells_changed"] == 0, "repairing an admissible table is a no-op"

    def test_range_repair_clips_into_bounds(self, dirty_synthetic):
        repaired, _ = scar_repair(dirty_synthetic, [AGE_RANGE], seed=0)
        assert repaired["age"].max() <= AGE_RANGE["high"]
        assert repaired["age"].min() >= AGE_RANGE["low"]

    def test_order_repair_preserves_both_marginals(self, dirty_synthetic):
        """Swapping the two values leaves each column's multiset unchanged."""
        repaired, _ = scar_repair(dirty_synthetic, [ORDER_RULE], seed=0)
        before = sorted(dirty_synthetic["admit_day"]) + sorted(dirty_synthetic["discharge_day"])
        after = sorted(repaired["admit_day"]) + sorted(repaired["discharge_day"])
        assert sorted(before) == sorted(after)

    def test_replacement_values_come_from_the_synthetic_table(self, dirty_synthetic):
        """The privacy guarantee: repair never introduces an unseen value."""
        repaired, _ = scar_repair(dirty_synthetic, [PREGNANCY_RULE], seed=0)
        assert set(repaired["pregnancy"]).issubset(set(dirty_synthetic["pregnancy"]))
        assert set(repaired["gender"]).issubset(set(dirty_synthetic["gender"]))


class TestRejectionBaseline:
    def test_also_eliminates_violations(self, dirty_synthetic):
        kept, _ = rejection_baseline(dirty_synthetic, ALL_RULES)
        assert audit(kept, ALL_RULES)["record_violation_rate"] == 0.0

    def test_discards_exactly_the_violating_records(self, dirty_synthetic):
        expected = int(any_violation_mask(dirty_synthetic, ALL_RULES).sum())
        kept, info = rejection_baseline(dirty_synthetic, ALL_RULES)
        assert info["n_dropped"] == expected
        assert len(kept) == len(dirty_synthetic) - expected

    def test_loses_records_where_scar_does_not(self, dirty_synthetic):
        kept, _ = rejection_baseline(dirty_synthetic, ALL_RULES)
        repaired, _ = scar_repair(dirty_synthetic, ALL_RULES, seed=0)
        assert len(kept) < len(dirty_synthetic)
        assert len(repaired) == len(dirty_synthetic)


class TestDistortion:
    def test_repair_distorts_marginals_less_than_deletion(self, dirty_synthetic):
        """The paper's RQ4 claim, on a controlled table.

        Deletion removes a non-uniform subpopulation (here, disproportionately
        male records), which shifts the marginals more than editing the offending
        cells in place.
        """
        repaired, _ = scar_repair(dirty_synthetic, ALL_RULES, seed=0)
        kept, _ = rejection_baseline(dirty_synthetic, ALL_RULES)
        cat = ["gender", "pregnancy", "diabetesMed"]
        num = ["age", "admit_day", "discharge_day"]
        tv_repair = marginal_tv_shift(dirty_synthetic, repaired, cat, num)
        tv_reject = marginal_tv_shift(dirty_synthetic, kept, cat, num)
        assert tv_repair < tv_reject

    def test_tv_shift_is_zero_against_itself(self, dirty_synthetic):
        cat = ["gender", "pregnancy", "diabetesMed"]
        num = ["age", "admit_day", "discharge_day"]
        shift = marginal_tv_shift(dirty_synthetic, dirty_synthetic, cat, num)
        assert shift == pytest.approx(0.0, abs=1e-9)
