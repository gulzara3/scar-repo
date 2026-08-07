"""Unit tests for the constraint language, audit engine, and validation gate.

These exercise the same code paths used to produce the paper's results. Run with::

    pytest tests/ -v
"""
from __future__ import annotations

import pandas as pd
import pytest

from scar.constraints import (
    _pred_mask,
    antecedent_mask,
    any_violation_mask,
    audit,
    mine_domain,
    mine_ordering,
    mine_range,
    validate_candidates,
    violation_mask,
)


@pytest.fixture
def clinical_frame() -> pd.DataFrame:
    """A small frame containing two deliberate semantic violations.

    Rows 3 and 4 describe pregnant male patients, which is physically impossible
    and is precisely the class of error SCAR is designed to detect and repair.
    """
    return pd.DataFrame({
        "gender":      ["F",   "F",  "M",      "M",   "M",    "F"],
        "pregnancy":   ["Yes", "No", "No",     "Yes", "Yes",  "No"],
        "age":         [31,    44,   58,       27,    39,     66],
        "los_days":    [3,     5,    2,        8,     4,      1],
        "diabetesMed": ["Yes", "No", "Yes",    "No",  "Yes",  "No"],
        "insulin":     ["Up",  "No", "Steady", "No",  "Down", "No"],
    })


def implication(name, if_preds, then_preds, severity=3):
    """Build an implication constraint in the engine's schema."""
    return dict(name=name, ctype="implication", severity=severity,
                **{"if": if_preds, "if_mode": "all",
                   "then": then_preds, "then_mode": "all"})


PREGNANCY_RULE = implication(
    "gender=M -> pregnancy=No",
    [{"col": "gender", "op": "==", "value": "M"}],
    [{"col": "pregnancy", "op": "==", "value": "No"}],
)


class TestPredicates:
    def test_equality(self, clinical_frame):
        m = _pred_mask(clinical_frame, {"col": "gender", "op": "==", "value": "M"})
        assert m.tolist() == [False, False, True, True, True, False]

    def test_inequality(self, clinical_frame):
        m = _pred_mask(clinical_frame, {"col": "gender", "op": "!=", "value": "M"})
        assert m.sum() == 3

    def test_numeric_comparison(self, clinical_frame):
        m = _pred_mask(clinical_frame, {"col": "age", "op": ">", "value": 40})
        assert m.tolist() == [False, True, True, False, False, True]

    def test_between_is_inclusive(self, clinical_frame):
        m = _pred_mask(clinical_frame, {"col": "age", "op": "between", "value": [31, 58]})
        assert m.tolist() == [True, True, True, False, True, False]

    def test_set_membership(self, clinical_frame):
        m = _pred_mask(clinical_frame, {"col": "insulin", "op": "in", "value": ["Up", "Down"]})
        assert m.sum() == 2

    def test_missing_column_is_never_satisfied(self, clinical_frame):
        m = _pred_mask(clinical_frame, {"col": "absent", "op": "==", "value": 1})
        assert not m.any()


class TestViolationDetection:
    def test_implication_flags_impossible_records(self, clinical_frame):
        m = violation_mask(clinical_frame, PREGNANCY_RULE)
        assert m.tolist() == [False, False, False, True, True, False]

    def test_antecedent_mask_counts_applicable_rows(self, clinical_frame):
        assert antecedent_mask(clinical_frame, PREGNANCY_RULE).sum() == 3

    def test_range_violation(self, clinical_frame):
        rule = dict(name="range::age", ctype="range", col="age",
                    low=30, high=60, severity=1)
        assert violation_mask(clinical_frame, rule).tolist() == \
            [False, False, False, True, False, True]

    def test_domain_violation_absent_when_all_values_allowed(self, clinical_frame):
        rule = dict(name="domain::gender", ctype="domain", col="gender",
                    allowed=["F", "M"], severity=1)
        assert not violation_mask(clinical_frame, rule).any()

    def test_domain_violation_present_when_value_unlisted(self, clinical_frame):
        rule = dict(name="domain::gender", ctype="domain", col="gender",
                    allowed=["F"], severity=1)
        assert violation_mask(clinical_frame, rule).sum() == 3

    def test_ordering_violation_absent_when_order_holds(self, clinical_frame):
        rule = dict(name="order::los<=age", ctype="ordering",
                    col_low="los_days", col_high="age", severity=1)
        assert not violation_mask(clinical_frame, rule).any()

    def test_ordering_violation_present_when_reversed(self, clinical_frame):
        rule = dict(name="order::age<=los", ctype="ordering",
                    col_low="age", col_high="los_days", severity=1)
        assert violation_mask(clinical_frame, rule).all()

    def test_record_level_disjunction(self, clinical_frame):
        rules = [PREGNANCY_RULE,
                 dict(name="range::age", ctype="range", col="age",
                      low=30, high=60, severity=1)]
        assert any_violation_mask(clinical_frame, rules).sum() == 3


class TestAudit:
    def test_audit_reports_record_and_critical_rates(self, clinical_frame):
        rep = audit(clinical_frame, [PREGNANCY_RULE])
        assert rep["record_violation_rate"] == pytest.approx(2 / 6)
        assert rep["critical_violation_rate"] == pytest.approx(2 / 6)
        assert rep["n_constraints"] == 1
        assert rep["n_constraints_violated"] == 1

    def test_clean_table_audits_to_zero(self, clinical_frame):
        clean = clinical_frame.copy()
        clean.loc[clean.gender == "M", "pregnancy"] = "No"
        rep = audit(clean, [PREGNANCY_RULE])
        assert rep["record_violation_rate"] == 0.0
        assert rep["critical_violation_rate"] == 0.0

    def test_severity_gates_the_safety_critical_rate(self, clinical_frame):
        low = dict(PREGNANCY_RULE, severity=2, name="severity-2 copy")
        assert audit(clinical_frame, [PREGNANCY_RULE])["critical_violation_rate"] > 0
        assert audit(clinical_frame, [low])["critical_violation_rate"] == 0


class TestClassicalMiners:
    def test_range_miner_recovers_extrema(self, clinical_frame):
        found = mine_range(clinical_frame, ["age"])
        assert len(found) == 1
        assert found[0]["low"] == 27 and found[0]["high"] == 66

    def test_domain_miner_recovers_categories(self, clinical_frame):
        found = mine_domain(clinical_frame, ["gender"])
        assert set(found[0]["allowed"]) == {"F", "M"}

    def test_ordering_miner_finds_a_true_ordering(self, clinical_frame):
        found = mine_ordering(clinical_frame, ["los_days", "age"], tau=0.001)
        assert any(c["col_low"] == "los_days" and c["col_high"] == "age" for c in found)


class TestValidationGate:
    """The gate is the paper's answer to the false-discovery pathology."""

    def test_rejects_a_constraint_violated_on_real_data(self, clinical_frame):
        kept, rej = validate_candidates([PREGNANCY_RULE], clinical_frame,
                                        tau=0.005, min_sup=1)
        assert kept == [] and len(rej) == 1
        assert "real-viol" in rej[0][1]

    def test_admits_a_constraint_that_holds(self, clinical_frame):
        clean = clinical_frame.copy()
        clean.loc[clean.gender == "M", "pregnancy"] = "No"
        kept, rej = validate_candidates([PREGNANCY_RULE], clean, tau=0.005, min_sup=1)
        assert len(kept) == 1 and rej == []
        assert kept[0]["real_support"] == 3
        assert kept[0]["real_violation_rate"] == 0.0

    def test_rejects_on_insufficient_support(self, clinical_frame):
        clean = clinical_frame.copy()
        clean.loc[clean.gender == "M", "pregnancy"] = "No"
        kept, rej = validate_candidates([PREGNANCY_RULE], clean, tau=0.005, min_sup=1000)
        assert kept == [] and "support" in rej[0][1]

    def test_deduplicates_structurally_identical_candidates(self, clinical_frame):
        clean = clinical_frame.copy()
        clean.loc[clean.gender == "M", "pregnancy"] = "No"
        a = dict(PREGNANCY_RULE, source="classical_assoc")
        b = dict(PREGNANCY_RULE, source="llm")
        kept, _ = validate_candidates([a, b], clean, tau=0.005, min_sup=1)
        assert len(kept) == 1, "the same rule from two proposers is admitted once"
        assert set(kept[0]["sources"]) == {"classical_assoc", "llm"}

    def test_conditional_rate_is_not_the_marginal_rate(self):
        """A rule must not pass merely because its antecedent is rare.

        This is why the gate conditions on the antecedent. A marginal test would
        admit a rule whose antecedent matches 2 of 1000 rows regardless of
        whether the rule holds, because the marginal violation rate is bounded
        by the antecedent frequency.
        """
        df = pd.DataFrame({"flag": ["Y"] * 2 + ["N"] * 998,
                           "target": ["B"] * 2 + ["A"] * 998})
        rule = implication("rare antecedent",
                           [{"col": "flag", "op": "==", "value": "Y"}],
                           [{"col": "target", "op": "==", "value": "A"}],
                           severity=2)
        assert violation_mask(df, rule).mean() < 0.005, "marginally it looks near-perfect"
        kept, rej = validate_candidates([rule], df, tau=0.005, min_sup=1)
        assert kept == [], "conditionally it fails on every applicable row"
        assert "real-viol=1.0000" in rej[0][1]
