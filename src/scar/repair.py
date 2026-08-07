"""SCAR repair operator and the rejection-sampling baseline.

Minimal-distortion repair by clipping, marginal-preserving swaps, and donor-pool
resampling under a greedy severity-ordered schedule (Algorithm 2 of the paper),
plus the rejection-sampling baseline it is compared against.

Extracted verbatim from the reference notebook ``notebooks/01_scar_pipeline.ipynb``,
which is the canonical artifact that produced the results in ``results/``.
The notebook remains the recommended entry point for a full run; these modules
exist so the implementation can be read, imported, and unit-tested in isolation.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from .constraints import _EPS, _ckey, _pred_mask, any_violation_mask, violation_mask

def _pool(donor, glob_, pred, negate=False):
    for src in (donor, glob_):
        if pred["col"] not in src.columns or len(src) == 0: continue
        m = _pred_mask(src, pred); m = ~m if negate else m
        pool = src.loc[m, pred["col"]]
        if len(pool) > 0:
            return pool.value_counts(normalize=True), ("donor" if src is donor else "global")
    return None, "none"


def _cost(vc, n):
    if vc is None: return np.inf
    return 0.75 * (n - 1) + 0.25 * float(-(vc * np.log(vc + _EPS)).sum()) + 1.0


def _apply(df, idx, col, vc, rng):
    vals, p = vc.index.to_numpy(), vc.to_numpy(); p = p / p.sum()
    df.loc[idx, col] = rng.choice(vals, size=len(idx), p=p)
    return len(idx)


def scar_repair(synth, cs, seed=0, max_passes=5):
    t0 = time.time(); df = synth.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed); cells = 0; fb = 0
    order = sorted(cs, key=lambda c: -c["severity"]); p = 0
    for p in range(max_passes):
        anyv = any_violation_mask(df, order)
        if not anyv.any(): break
        donor = df[~anyv]
        if len(donor) < 100: donor = df
        for c in order:
            m = violation_mask(df, c)
            if not m.any(): continue
            idx = df.index[m]
            if c["ctype"] == "range":
                x = pd.to_numeric(df.loc[idx, c["col"]], errors="coerce")
                df.loc[idx, c["col"]] = x.clip(lower=c["low"], upper=c["high"]); cells += len(idx)
            elif c["ctype"] == "ordering":
                lo = df.loc[idx, c["col_low"]].copy()
                df.loc[idx, c["col_low"]] = df.loc[idx, c["col_high"]].values
                df.loc[idx, c["col_high"]] = lo.values; cells += 2 * len(idx)
            elif c["ctype"] == "domain":
                vc, _ = _pool(donor, df, dict(col=c["col"], op="in", value=c["allowed"]))
                if vc is None:
                    vc = pd.Series(1.0 / len(c["allowed"]), index=c["allowed"]); fb += 1
                cells += _apply(df, idx, c["col"], vc, rng)
            elif c["ctype"] == "implication":
                tm, im = c.get("then_mode", "all"), c.get("if_mode", "all")
                tp = c["then"] if tm == "all" else [min(c["then"],
                        key=lambda q: _cost(_pool(donor, df, q)[0], 1))]
                vt = [(q, *_pool(donor, df, q)) for q in tp]
                ct_ = sum(_cost(v, len(tp)) for _, v, _ in vt) if all(v is not None for _, v, _ in vt) else np.inf
                ci, vi, pi = np.inf, None, None
                if im == "all":
                    for q in c["if"]:
                        v, _ = _pool(donor, df, q, negate=True)
                        if _cost(v, 1) < ci: ci, vi, pi = _cost(v, 1), v, q
                if ct_ <= ci:
                    for q, v, tag in vt:
                        if tag == "global": fb += 1
                        cells += _apply(df, idx, q["col"], v, rng)
                elif vi is not None:
                    cells += _apply(df, idx, pi["col"], vi, rng)
        for cn in [c for c in df.columns if pd.api.types.is_numeric_dtype(synth[c])]:
            df[cn] = pd.to_numeric(df[cn], errors="coerce").round()
    resid = any_violation_mask(df, order); dropped = int(resid.sum())
    df = df[~resid].reset_index(drop=True)
    return df, dict(n_input=len(synth), n_output=len(df), n_dropped=dropped,
                    cells_changed=int(cells), fallback_uses=int(fb), passes=p + 1,
                    seconds=time.time() - t0)


def rejection_baseline(synth, cs):
    t0 = time.time(); m = any_violation_mask(synth, cs)
    out = synth[~m].reset_index(drop=True)
    return out, dict(n_input=len(synth), n_output=len(out), n_dropped=int(m.sum()),
                     cells_changed=0, fallback_uses=0, passes=1, seconds=time.time() - t0)


def marginal_tv_shift(before, after, cat, num):
    tvs = []
    for c in cat:
        if c not in before.columns or c not in after.columns: continue
        p = before[c].astype(str).value_counts(normalize=True)
        q = after[c].astype(str).value_counts(normalize=True)
        idx = p.index.union(q.index)
        tvs.append(0.5 * float(np.abs(p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).sum()))
    for c in num:
        if c not in before.columns or c not in after.columns: continue
        x = pd.to_numeric(before[c], errors="coerce").dropna()
        y = pd.to_numeric(after[c], errors="coerce").dropna()
        if len(x) == 0 or len(y) == 0: continue
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 21)))
        if len(edges) < 3: continue
        a, _ = np.histogram(x, bins=edges); b, _ = np.histogram(y, bins=edges)
        a = a / max(a.sum(), 1); b = b / max(b.sum(), 1)
        tvs.append(0.5 * float(np.abs(a - b).sum()))
    return float(np.mean(tvs)) if tvs else 0.0


def _norm_preds(preds):
    return frozenset((p["col"], p["op"],
                      frozenset(str(v) for v in (p["value"] if isinstance(p["value"], list)
                                                 else [p["value"]]))) for p in preds)


def constraint_matches(a, b):
    if a["ctype"] != b["ctype"]: return False
    if a["ctype"] == "implication":
        return _norm_preds(a["if"]) == _norm_preds(b["if"]) and _norm_preds(a["then"]) == _norm_preds(b["then"])
    return _ckey(a) == _ckey(b)
# ================================== ENGINE END ==================================
print("[engine] ready")
