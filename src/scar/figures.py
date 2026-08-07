"""Publication figures.

The seven result figures, rendered from the results ledger.

Extracted verbatim from the reference notebook ``notebooks/01_scar_pipeline.ipynb``,
which is the canonical artifact that produced the results in ``results/``.
The notebook remains the recommended entry point for a full run; these modules
exist so the implementation can be read, imported, and unit-tested in isolation.
"""

from __future__ import annotations

from .config import CFG
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

matplotlib.use('Agg')
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300,
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "axes.labelsize": 11.5, "axes.titlesize": 12.5, "axes.titleweight": "semibold",
    "legend.fontsize": 9.5, "legend.frameon": False,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "-", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#333333", "axes.linewidth": 0.9,
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.bbox": "tight",
})
CB = sns.color_palette("colorblind")
VCOL = {"Original": "#B03A2E", "Rejection": "#E59866", "SCAR": "#1A5276"}   # red→orange→blue
GCOL = {g: CB[i % len(CB)] for i, g in enumerate(CFG["GENERATORS"])}
MK = ["o", "s", "^", "D", "v", "P"]

def savefig(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{stem}.{ext}"), dpi=300, bbox_inches="tight")


def fig_guard(stem, fn):
    try:
        f = fn()
        if f is None: print(f"[fig] {stem}: skipped"); return
        savefig(f, stem); plt.show(); plt.close(f); print(f"[fig] {stem}: OK")
    except Exception as e:
        print(f"[fig] {stem}: FAILED ({type(e).__name__}: {e})")


def _annotate_bars(ax, fmt="{:.0%}", size=8):
    for p in ax.patches:
        h = p.get_height()
        if np.isfinite(h) and h > 0:
            ax.annotate(fmt.format(h), (p.get_x() + p.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=size, color="#333333",
                        xytext=(0, 1.5), textcoords="offset points")


# ---------- Figure 1: violation prevalence (RQ1) — the opening figure ----------
def f1():
    if not len(synth_rows): return None
    o = synth_rows[synth_rows.variant == "Original"]
    fig, axes = plt.subplots(1, len(DSETS), figsize=(4.6 * len(DSETS), 4.0), squeeze=False)
    for ax, ds in zip(axes[0], DSETS):
        s = o[o.dataset == ds]
        means = [s[s.generator == g].record_violation_rate.mean() for g in GEN_ORDER]
        stds = [s[s.generator == g].record_violation_rate.std() for g in GEN_ORDER]
        crit = [s[s.generator == g].critical_violation_rate.mean()
                if "critical_violation_rate" in s else 0 for g in GEN_ORDER]
        x = np.arange(len(GEN_ORDER))
        ax.bar(x, means, 0.62, yerr=stds, capsize=3, color=[GCOL[g] for g in GEN_ORDER],
               edgecolor="black", linewidth=0.5, label="any violation")
        ax.bar(x, crit, 0.62, color="none", edgecolor="black", linewidth=1.4, hatch="///",
               label="safety-critical")
        ax.set_xticks(x); ax.set_xticklabels(GEN_ORDER, rotation=18, ha="right")
        ax.set_title(ds); ax.set_ylabel("Record violation rate" if ds == DSETS[0] else "")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.legend(loc="upper right")
    fig.suptitle("Semantic violations are prevalent and generator-dependent (RQ1)",
                 fontsize=13.5, fontweight="semibold", y=1.02)
    fig.tight_layout(); return fig


# ---------- Figure 2: RQ2 invisibility — two panels, the core argument ----------
def f2():
    if not len(orig): return None
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    for ax, (xm, xlab, title) in zip(axes, [
            ("quality_score", "SDMetrics fidelity score",
             "(a) The score practitioners report\nbarely tracks logical validity"),
            ("authenticity", "Authenticity (higher = less memorised)",
             "(b) Authenticity *rewards* impossible records")]):
        if xm not in orig.columns: continue
        for g in GEN_ORDER:
            s = orig[orig.generator == g]
            ax.scatter(s[xm], s.record_violation_rate, s=95, color=GCOL[g],
                       marker=MK[GEN_ORDER.index(g) % len(MK)], edgecolor="black",
                       linewidth=0.6, alpha=0.9, label=g, zorder=3)
        # trend line
        if orig[xm].nunique() > 2:
            z = np.polyfit(orig[xm], orig.record_violation_rate, 1)
            xs = np.linspace(orig[xm].min(), orig[xm].max(), 50)
            ax.plot(xs, np.polyval(z, xs), ls="--", lw=1.6, color="#555555", zorder=2)
            rho, p = scistats.spearmanr(orig[xm], orig.record_violation_rate)
            ax.text(0.03, 0.96, f"Spearman $\\rho$ = {rho:+.2f}\np = {p:.1e}",
                    transform=ax.transAxes, va="top", fontsize=10.5,
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#999999", lw=0.8))
        ax.set_xlabel(xlab); ax.set_ylabel("Record-level semantic violation rate")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(title)
    axes[0].legend(title="Generator", loc="upper right", fontsize=8.5, title_fontsize=9)
    fig.suptitle("Standard fidelity metrics do not capture semantic validity (RQ2)",
                 fontsize=13.5, fontweight="semibold", y=1.03)
    fig.tight_layout(); return fig


# ---------- Figure 3: repair effect across all metrics (RQ3/RQ4) ----------
def f3():
    if not len(synth_rows): return None
    panels = [("record_violation_rate", "Violation rate", True, "lower is better"),
              ("quality_score", "SDMetrics fidelity", False, "higher is better"),
              ("auroc_xgb", "TSTR AUROC", False, "higher is better"),
              ("mia_auc", "Membership-inference AUC", False, "0.5 is ideal")]
    panels = [p for p in panels if p[0] in synth_rows.columns]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.7 * len(panels), 4.2))
    for ax, (m, title, pct, note) in zip(np.atleast_1d(axes), panels):
        data = [synth_rows[synth_rows.variant == v][m].dropna() for v in VARIANTS]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                        medianprops=dict(color="black", lw=1.6))
        for patch, v in zip(bp["boxes"], VARIANTS):
            patch.set_facecolor(VCOL[v]); patch.set_alpha(0.85); patch.set_edgecolor("black")
        for i, v in enumerate(VARIANTS):
            y = synth_rows[synth_rows.variant == v][m].dropna()
            ax.scatter(np.random.normal(i + 1, 0.055, len(y)), y, s=8, color="black",
                       alpha=0.25, zorder=3)
        if m == "mia_auc": ax.axhline(0.5, ls=":", color="gray", lw=1.3)
        ax.set_xticklabels(VARIANTS, rotation=12)
        ax.set_title(f"{title}\n({note})", fontsize=11)
        if pct: ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.suptitle("SCAR eliminates violations without harming fidelity, utility, or privacy (RQ3–RQ4)",
                 fontsize=13.5, fontweight="semibold", y=1.03)
    fig.tight_layout(); return fig


# ---------- Figure 4: SCAR vs Rejection — the headline repair comparison ----------
def f4():
    if not len(synth_rows) or "n_rows" not in synth_rows.columns: return None
    pv = synth_rows.pivot_table(index=["dataset", "generator"], columns="variant",
                                values="record_violation_rate")
    ptv = synth_rows.pivot_table(index=["dataset", "generator"], columns="variant",
                                 values="tv_shift_vs_original")
    prow = synth_rows.pivot_table(index=["dataset", "generator"], columns="variant", values="n_rows")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    ax = axes[0]
    for v, mk in (("Rejection", "s"), ("SCAR", "o")):
        if v in ptv.columns:
            ax.scatter(pv["Original"], ptv[v], s=110, marker=mk, color=VCOL[v],
                       edgecolor="black", linewidth=0.6, label=v, zorder=3, alpha=0.9)
    for idx in pv.index:
        if {"Rejection", "SCAR"} <= set(ptv.columns):
            ax.plot([pv.loc[idx, "Original"]] * 2,
                    [ptv.loc[idx, "Rejection"], ptv.loc[idx, "SCAR"]],
                    color="#999999", lw=0.9, zorder=1)
    ax.set_xlabel("Original violation rate")
    ax.set_ylabel("Marginal TV shift after repair")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("(a) SCAR distorts the distribution less"); ax.legend()

    ax = axes[1]
    if {"Original", "Rejection", "SCAR"} <= set(prow.columns):
        keep_r = (100 * prow["Rejection"] / prow["Original"]).sort_values()
        labels = [f"{d}\n{g}" for d, g in keep_r.index]
        y = np.arange(len(keep_r))
        ax.barh(y - 0.2, keep_r.values, 0.38, color=VCOL["Rejection"], edgecolor="black",
                linewidth=0.5, label="Rejection")
        ax.barh(y + 0.2, (100 * prow["SCAR"] / prow["Original"]).loc[keep_r.index].values, 0.38,
                color=VCOL["SCAR"], edgecolor="black", linewidth=0.5, label="SCAR")
        ax.axvline(100, ls=":", color="gray", lw=1.2)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Records retained (%)"); ax.set_xlim(0, 108)
        ax.set_title("(b) SCAR keeps every record; rejection discards data")
        ax.legend(loc="lower right")
    fig.suptitle("Minimal-distortion repair dominates rejection sampling (RQ4)",
                 fontsize=13.5, fontweight="semibold", y=1.03)
    fig.tight_layout(); return fig


# ---------- Figure 5: per-constraint violation heatmap ----------
def f5():
    rows = []
    for f in glob.glob(os.path.join(DRIVE_ROOT, "artifacts", "perconstraint__*.json")):
        b = os.path.basename(f)[:-5].split("__")
        if len(b) < 4: continue
        try: d = json.load(open(f))
        except Exception: continue
        for cn, r in d.items():
            rows.append(dict(dataset=b[1], generator=b[2], constraint=cn, rate=r))
    if not rows: return None
    pc = pd.DataFrame(rows)
    pc = pc[pc.rate > 0.001]
    if pc.empty: return None
    # focus on semantic (sem::) and top assoc constraints
    top = (pc.groupby("constraint").rate.mean().sort_values(ascending=False).head(14).index)
    piv = (pc[pc.constraint.isin(top)]
           .pivot_table(index="constraint", columns="generator", values="rate", aggfunc="mean")
           .reindex(columns=[g for g in GEN_ORDER if g in set(pc.generator)]))
    fig, ax = plt.subplots(figsize=(1.55 * max(len(piv.columns), 3) + 4.5, 0.42 * len(piv) + 2.6))
    sns.heatmap(piv, annot=True, fmt=".1%", cmap="Reds", linewidths=0.6, linecolor="white",
                cbar_kws=dict(label="mean violation rate"), ax=ax,
                annot_kws=dict(fontsize=8))
    ax.set_title("Which constraints break, and for which generator?",
                 fontsize=13, fontweight="semibold", pad=12)
    ax.set_xlabel("Generator"); ax.set_ylabel("")
    plt.setp(ax.get_yticklabels(), fontsize=8.5)
    fig.tight_layout(); return fig


# ---------- Figure 6: mining validity ----------
def f6():
    if not len(validity_df): return None
    vd = validity_df.sort_values("dataset")
    has = "automatic_recall" in vd.columns and vd.automatic_recall.notna().any()
    fig, axes = plt.subplots(1, 2 if has else 1, figsize=(11.5 if has else 6, 4.3), squeeze=False)
    ax = axes[0][0]
    b = ax.bar(vd.dataset, vd.holdout_precision, 0.55, color=CB[0], edgecolor="black", linewidth=0.5)
    ax.axhline(1.0, ls=":", color="gray", lw=1.3); ax.set_ylim(0, 1.08)
    ax.set_ylabel("Held-out precision"); ax.set_title("(a) Mined constraints generalise")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _annotate_bars(ax)
    if has:
        ax = axes[0][1]; gt = vd[vd.automatic_recall.notna()]
        x = np.arange(len(gt)); w = 0.34
        ax.bar(x - w / 2, gt.automatic_recall, w, color=CB[1], edgecolor="black",
               linewidth=0.5, label="Automatic miners only")
        ax.bar(x + w / 2, gt.total_recall, w, color=CB[2], edgecolor="black",
               linewidth=0.5, label="Hybrid (+ expert bank)")
        ax.set_xticks(x); ax.set_xticklabels(gt.dataset); ax.set_ylim(0, 1.12)
        ax.set_ylabel("Ground-truth recall")
        ax.set_title("(b) Recovery of guaranteed constraints")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        _annotate_bars(ax); ax.legend(loc="lower right")
    fig.suptitle("The mined constraint set is trustworthy (RQ5)",
                 fontsize=13.5, fontweight="semibold", y=1.03)
    fig.tight_layout(); return fig


# ---------- Figure 7: convergence ----------
def f7():
    lf = sorted(glob.glob(os.path.join(DRIVE_ROOT, "artifacts", "loss__*.parquet")))
    if not lf: return None
    fig, axes = plt.subplots(1, len(lf), figsize=(3.9 * len(lf), 3.6), squeeze=False)
    for ax, f in zip(axes[0], lf):
        lh = pd.read_parquet(f); lab = os.path.basename(f)[6:-8].replace("__", " / ")
        xs = lh["Epoch"] if "Epoch" in lh.columns else np.arange(len(lh))
        for i, c in enumerate([c for c in lh.columns if c.lower() != "epoch"]):
            ax.plot(xs, pd.to_numeric(lh[c], errors="coerce"), lw=1.8, color=CB[i % len(CB)],
                    label=str(c))
        ax.set_title(lab, fontsize=10.5); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.legend()
    fig.suptitle("Generator training convergence", fontsize=13, fontweight="semibold", y=1.04)
    fig.tight_layout(); return fig


def render_all(rows=None):
    """Render every publication figure from the results ledger.

    Parameters
    ----------
    rows : pandas.DataFrame, optional
        Result rows to plot. Defaults to the module-level ``synth_rows``
        loaded from the ledger, matching the notebook behaviour.
    """
    data = synth_rows if rows is None else rows
    if not len(data):
        print("[figures] no rows to plot"); return
    print("Building figures ...\n")
    fig_guard("F1_violation_prevalence", f1)
    fig_guard("F2_rq2_invisibility", f2)
    fig_guard("F3_repair_effect", f3)
    fig_guard("F4_scar_vs_rejection", f4)
    fig_guard("F5_constraint_heatmap", f5)
    fig_guard("F6_mining_validity", f6)
    fig_guard("F7_convergence", f7)


if __name__ == "__main__":  # pragma: no cover
    render_all()
