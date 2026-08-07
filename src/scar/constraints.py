"""Constraint language, audit engine, and hybrid miners.

The four-type constraint DSL (range, domain, order, implication), the violation
matrix audit, the classical miners, and the two-sided statistical validation gate.

Extracted verbatim from the reference notebook ``notebooks/01_scar_pipeline.ipynb``,
which is the canonical artifact that produced the results in ``results/``.
The notebook remains the recommended entry point for a full run; these modules
exist so the implementation can be read, imported, and unit-tested in isolation.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

# ================================= ENGINE BEGIN =================================
_EPS = 1e-9

def _pred_mask(df, p):
    col, op, val = p["col"], p["op"], p.get("value")
    if col not in df.columns: return pd.Series(False, index=df.index)
    s = df[col]
    if op == "==":     return s.astype(str) == str(val)
    if op == "!=":     return s.astype(str) != str(val)
    if op == "in":     return s.astype(str).isin([str(v) for v in val])
    if op == "not_in": return ~s.astype(str).isin([str(v) for v in val])
    x = pd.to_numeric(s, errors="coerce")
    if op == "<=": return x <= float(val)
    if op == ">=": return x >= float(val)
    if op == "<":  return x < float(val)
    if op == ">":  return x > float(val)
    if op == "between":
        lo, hi = float(val[0]), float(val[1]); return (x >= lo) & (x <= hi)
    raise ValueError(op)


def _combine(masks, mode):
    out = masks[0]
    for m in masks[1:]: out = (out & m) if mode == "all" else (out | m)
    return out


def antecedent_mask(df, c):
    return _combine([_pred_mask(df, p) for p in c["if"]], c.get("if_mode", "all"))


def violation_mask(df, c):
    t = c["ctype"]
    if t == "range":
        x = pd.to_numeric(df[c["col"]], errors="coerce") if c["col"] in df.columns \
            else pd.Series(np.nan, index=df.index)
        return ((x < c["low"]) | (x > c["high"])).fillna(False)
    if t == "domain":
        if c["col"] not in df.columns: return pd.Series(False, index=df.index)
        return ~df[c["col"]].astype(str).isin(c["allowed"])
    if t == "ordering":
        if c["col_low"] not in df.columns or c["col_high"] not in df.columns:
            return pd.Series(False, index=df.index)
        lo = pd.to_numeric(df[c["col_low"]], errors="coerce")
        hi = pd.to_numeric(df[c["col_high"]], errors="coerce")
        return (lo > hi).fillna(False)
    if t == "implication":
        A = antecedent_mask(df, c)
        B = _combine([_pred_mask(df, p) for p in c["then"]], c.get("then_mode", "all"))
        return A & ~B
    raise ValueError(t)


def any_violation_mask(df, cs):
    out = pd.Series(False, index=df.index)
    for c in cs: out |= violation_mask(df, c)
    return out


def audit(df, cs):
    per, masks = {}, {}
    for c in cs:
        m = violation_mask(df, c); masks[c["name"]] = m; per[c["name"]] = float(m.mean())
    M = pd.DataFrame(masks) if masks else pd.DataFrame(index=df.index)
    rec = float(M.any(axis=1).mean()) if len(M.columns) else 0.0
    sev = np.array([c["severity"] for c in cs], float)
    rat = np.array([per[c["name"]] for c in cs], float)
    wt = float((sev * rat).sum() / max(sev.sum(), _EPS)) if len(sev) else 0.0
    # severity-3 (safety-critical) violation rate, reported separately in the paper
    s3 = [c["name"] for c in cs if c["severity"] >= 3]
    crit = float(M[s3].any(axis=1).mean()) if s3 and len(M.columns) else 0.0
    return dict(per_constraint=per, record_violation_rate=rec, weighted_violation_score=wt,
                critical_violation_rate=crit, n_constraints=len(cs),
                n_constraints_violated=int((rat > 0).sum()))


def mine_range(real, num):
    out = []
    for c in num:
        x = pd.to_numeric(real[c], errors="coerce").dropna()
        if x.nunique() > 1:
            out.append(dict(name=f"range::{c}", ctype="range", col=c, low=float(x.min()),
                            high=float(x.max()), severity=1, source="classical_range"))
    return out


def mine_domain(real, cat):
    return [dict(name=f"domain::{c}", ctype="domain", col=c,
                 allowed=sorted(real[c].astype(str).unique().tolist()), severity=1,
                 source="classical_domain") for c in cat]


def mine_assoc(real, cat, tau, min_sup, max_card, top_k):
    cands, n = [], len(real)
    usable = [c for c in cat if 1 < real[c].nunique() <= max_card]
    for A in usable:
        for B in usable:
            if A == B: continue
            overall = real[B].value_counts(normalize=True)
            ct = pd.crosstab(real[A], real[B]); sup = ct.sum(axis=1)
            for a in ct.index:
                s = int(sup.loc[a])
                if s < min_sup or s > 0.5 * n: continue
                b = ct.loc[a].idxmax(); conf = ct.loc[a, b] / s
                if conf < 1 - tau or overall.get(b, 0.0) > 0.98: continue
                if conf < overall.get(b, 0.0) + 0.02: continue
                cands.append((s, dict(name=f"assoc::{A}={a}->{B}={b}", ctype="implication",
                    **{"if": [dict(col=A, op="==", value=str(a))]}, if_mode="all",
                    then=[dict(col=B, op="==", value=str(b))], then_mode="all",
                    severity=2, source="classical_assoc")))
    cands.sort(key=lambda t: -t[0])
    return [c for _, c in cands[:top_k]]


def mine_ordering(real, num, tau):
    out = []
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            xa, xb = pd.to_numeric(real[a], errors="coerce"), pd.to_numeric(real[b], errors="coerce")
            if xa.nunique() <= 1 or xb.nunique() <= 1: continue
            for lo, hi in ((a, b), (b, a)):
                xl, xh = (xa, xb) if lo == a else (xb, xa)
                if float((xl <= xh).mean()) >= 1 - tau and float((xl < xh).mean()) > 0.05:
                    out.append(dict(name=f"order::{lo}<={hi}", ctype="ordering", col_low=lo,
                                    col_high=hi, severity=1, source="classical_ordering"))
    return out


_PRIO = {"knowledge_bank": 3, "llm": 2, "classical_assoc": 1, "classical_ordering": 1,
         "classical_range": 0, "classical_domain": 0}


def _ckey(c):
    return json.dumps({k: c.get(k) for k in ("ctype", "col", "low", "high", "allowed",
                       "col_low", "col_high", "if", "if_mode", "then", "then_mode")},
                      sort_keys=True, default=str)


def _prefer(a, b):
    ka = (a["severity"], _PRIO.get(a.get("source", ""), 0))
    kb = (b["severity"], _PRIO.get(b.get("source", ""), 0))
    return a if ka >= kb else b


def validate_candidates(cands, real, tau, min_sup):
    by, srcs = {}, {}
    for c in cands:
        k = _ckey(c); srcs.setdefault(k, set()).add(c.get("source", ""))
        by[k] = c if k not in by else _prefer(by[k], c)
    kept, rej = [], []
    for k, c in by.items():
        try:
            v = violation_mask(real, c)
            if c["ctype"] == "implication":
                sup = int(antecedent_mask(real, c).sum()); rate = float(v.sum() / max(sup, 1))
            else:
                sup, rate = len(real), float(v.mean())
        except Exception as e:
            rej.append((c, f"eval-error:{e}")); continue
        if sup < min_sup: rej.append((c, f"support={sup}<{min_sup}")); continue
        if rate > tau:    rej.append((c, f"real-viol={rate:.4f}>{tau}")); continue
        c = dict(c); c["real_support"], c["real_violation_rate"] = sup, rate
        c["sources"] = sorted(s for s in srcs[k] if s)
        kept.append(c)
    return kept, rej
