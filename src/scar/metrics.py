"""Fidelity, utility, and privacy metrics.

PRDC, authenticity, membership-inference AUC, TSTR utility, SDMetrics fidelity,
and the DCR ratio, plus the top-level per-table evaluation entry point.

Extracted verbatim from the reference notebook ``notebooks/01_scar_pipeline.ipynb``,
which is the canonical artifact that produced the results in ``results/``.
The notebook remains the recommended entry point for a full run; these modules
exist so the implementation can be read, imported, and unit-tested in isolation.
"""

from __future__ import annotations

from .config import CFG
import numpy as np
import pandas as pd
from scipy import stats as scistats
from .constraints import audit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist
from xgboost import XGBClassifier
from sdmetrics.reports.single_table import QualityReport

def _enc_fit(ctx):
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                              ctx["feature_cats"]), ("n", MinMaxScaler(), ctx["num"])])
    pre.fit(ctx["real_train"][ctx["feature_cats"] + ctx["num"]]); return pre


def _enc(pre, ctx, df): return pre.transform(df[ctx["feature_cats"] + ctx["num"]])


def compute_prdc(real, fake, k):
    def kth(X):
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(X))).fit(X)
        return nn.kneighbors(X)[0][:, -1]
    rnn, fnn = kth(real), kth(fake); D = cdist(real, fake)
    return dict(precision=float((D <= rnn[:, None]).any(0).mean()),
                recall=float((D <= fnn[None, :]).any(1).mean()),
                density=float((1.0 / k) * (D <= rnn[:, None]).sum(0).mean()),
                coverage=float((D <= rnn[:, None]).any(1).mean()))


def compute_authenticity(real, fake):
    nn = NearestNeighbors(n_neighbors=2).fit(real)
    own = nn.kneighbors(real)[0][:, 1]
    d, i = nn.kneighbors(fake, n_neighbors=1)
    return float((d[:, 0] >= own[i[:, 0]]).mean())


def mia_auc(ctx, pre, synth, seed):
    m = min(CFG["MIA_N"], len(ctx["real_train"]), len(ctx["real_holdout"]))
    mem = _enc(pre, ctx, ctx["real_train"].sample(m, random_state=seed))
    non = _enc(pre, ctx, ctx["real_holdout"].sample(m, random_state=seed))
    syn = _enc(pre, ctx, synth.sample(min(len(synth), CFG["DCR_N_REF"]), random_state=seed))
    nn = NearestNeighbors(n_neighbors=1, metric="manhattan").fit(syn)
    dm, dn = nn.kneighbors(mem)[0][:, 0], nn.kneighbors(non)[0][:, 0]
    return float(roc_auc_score(np.r_[np.ones(len(dm)), np.zeros(len(dn))], -np.r_[dm, dn]))


def tstr(ctx, train_df, seed):
    tgt, pos, fc, num = ctx["target"], ctx["positive"], ctx["feature_cats"], ctx["num"]
    ytr = (train_df[tgt].astype(str) == pos).astype(int)
    yte = (ctx["real_holdout"][tgt].astype(str) == pos).astype(int)
    if ytr.nunique() < 2 or yte.nunique() < 2:
        return dict(auroc_xgb=np.nan, f1_xgb=np.nan, auroc_lr=np.nan)
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), fc),
                             ("n", StandardScaler(), num)])
    Xtr = pre.fit_transform(train_df[fc + num]); Xte = pre.transform(ctx["real_holdout"][fc + num])
    xg = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, subsample=0.9,
                       colsample_bytree=0.9, tree_method="hist", eval_metric="logloss",
                       random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    p = xg.predict_proba(Xte)[:, 1]
    lr = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    return dict(auroc_xgb=float(roc_auc_score(yte, p)),
                f1_xgb=float(f1_score(yte, (p >= 0.5).astype(int))),
                auroc_lr=float(roc_auc_score(yte, lr.predict_proba(Xte)[:, 1])))


def fidelity(ctx, synth, seed):
    n = min(CFG["QUALITY_SUBSAMPLE"], len(synth), len(ctx["real_train"]))
    rep = QualityReport()
    rep.generate(ctx["real_train"].sample(n, random_state=seed),
                 synth.sample(n, random_state=seed), ctx["metadata"], verbose=False)
    pr = rep.get_properties().set_index("Property")["Score"]
    return dict(quality_score=float(rep.get_score()),
                col_shapes=float(pr.get("Column Shapes", np.nan)),
                pair_trends=float(pr.get("Column Pair Trends", np.nan)))


def privacy_refs(ctx):
    pre = _enc_fit(ctx)
    ref = _enc(pre, ctx, ctx["real_train"].sample(min(CFG["DCR_N_REF"], len(ctx["real_train"])),
                                                  random_state=CFG["MASTER_SEED"]))
    nn = NearestNeighbors(n_neighbors=1, metric="manhattan").fit(ref)
    ho = _enc(pre, ctx, ctx["real_holdout"].sample(min(CFG["DCR_N_QUERY"], len(ctx["real_holdout"])),
                                                   random_state=CFG["MASTER_SEED"]))
    return dict(pre=pre, nn=nn, baseline=float(np.median(nn.kneighbors(ho)[0])))


def dcr_ratio(ctx, synth, seed):
    p = ctx["_priv"]
    q = _enc(p["pre"], ctx, synth.sample(min(CFG["DCR_N_QUERY"], len(synth)), random_state=seed))
    return float(np.median(p["nn"].kneighbors(q)[0]) / max(p["baseline"], _EPS))


def evaluate(ctx, df, base, seed):
    a = audit(df, ctx["constraints"])
    out = dict(n_rows=len(df), record_violation_rate=a["record_violation_rate"],
               weighted_violation_score=a["weighted_violation_score"],
               critical_violation_rate=a["critical_violation_rate"],
               n_constraints_violated=a["n_constraints_violated"],
               unique_frac=float(df.drop_duplicates().shape[0] / max(len(df), 1)),
               n_target_classes=int(df[ctx["target"]].nunique()))
    out.update(fidelity(ctx, df, seed))
    pre = ctx["_priv"]["pre"]
    m = min(CFG["DIST_SUBSAMPLE"], len(df), len(ctx["real_train"]))
    rf = _enc(pre, ctx, ctx["real_train"].sample(m, random_state=seed))
    sf = _enc(pre, ctx, df.sample(m, random_state=seed))
    out.update({f"prdc_{k}": v for k, v in compute_prdc(rf, sf, CFG["PRDC_K"]).items()})
    out["authenticity"] = compute_authenticity(rf, sf)
    out.update(tstr(ctx, df, seed))
    out["dcr_ratio"] = dcr_ratio(ctx, df, seed)
    out["mia_auc"] = mia_auc(ctx, pre, df, seed)
    out["tv_shift_vs_original"] = marginal_tv_shift(base, df, ctx["cat"], ctx["num"])
    return out


print("[metrics] ready")
