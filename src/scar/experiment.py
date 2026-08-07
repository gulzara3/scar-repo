"""Experiment driver.

The resumable, ledger-backed driver that executes the generator x dataset x seed
grid and records every evaluation.

Extracted verbatim from the reference notebook ``notebooks/01_scar_pipeline.ipynb``,
which is the canonical artifact that produced the results in ``results/``.
The notebook remains the recommended entry point for a full run; these modules
exist so the implementation can be read, imported, and unit-tested in isolation.
"""

from __future__ import annotations

from .config import CFG
import gc
import time
import numpy as np
import pandas as pd
from .constraints import audit
from .repair import rejection_baseline, scar_repair

VARIANTS = ["Original", "Rejection", "SCAR"]
_t0 = time.time()

def free_gpu(*o):
    for x in o:
        try: del x
        except Exception: pass
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def progress():
    df = LEDGER_CACHE[0]
    n = int((df.variant == "Original").sum()) if len(df) and "variant" in df else 0
    el = (time.time() - _t0) / 60
    print(f"[progress] {n}/{N_EXPECTED_ORIG} cells evaluated | {el:.0f} min elapsed")


def run_experiment():
    for ds in CFG["DATASETS"]:
        print("\n" + "#" * 92 + f"\n#  DATASET: {ds}\n" + "#" * 92)
        try:
            ctx = prepare_dataset(ds)
        except Exception as e:
            print(f"[dataset] FAILED '{ds}': {type(e).__name__}: {e} — skipping"); continue
        ctx["metadata"] = make_metadata(ctx["real_train"], ctx["cat"], ctx["num"])
        ctx["constraints"] = mine_constraints(ctx)
        ctx["_priv"] = privacy_refs(ctx)

        vkey = skey("validity", ds); vpath = dpath("artifacts", f"validity__{ds}.json")
        if not is_done(vkey, vpath):
            vr = mining_validity(ctx, ctx["constraints"])
            save_json_verified(vpath, vr); mark_done(vkey)
            msg = f"precision={vr['holdout_precision']:.3f}"
            if vr["n_ground_truth"]:
                msg += f" | GT recall auto={vr['automatic_recall']:.2f} total={vr['total_recall']:.2f}"
            print(f"[validity] {ds}: {msg}")

        if not ledger_has(ds, "REAL-DATA", CFG["MASTER_SEED"], "Reference"):
            row = dict(dataset=ds, generator="REAL-DATA", seed=CFG["MASTER_SEED"],
                       variant="Reference", n_rows=len(ctx["real_train"]),
                       record_violation_rate=float(any_violation_mask(
                           ctx["real_train"], ctx["constraints"]).mean()))
            row.update(tstr(ctx, ctx["real_train"], CFG["MASTER_SEED"]))
            ledger_append(row); LEDGER_CACHE[0] = ledger_read()

        fseed = CFG["SEEDS"][0]
        for gen in CFG["GENERATORS"]:
            for seed in CFG["SEEDS"]:
                sfit = seed if retrains_per_seed(gen) else fseed
                mdir = dpath("models", ds, gen, f"seed{sfit}", "saved")

                fkey = skey("fit", ds, gen, sfit)
                if not is_done(fkey, mdir):
                    print(f"\n[fit] {ds}/{gen}/seed{sfit}")
                    set_all_seeds(sfit)
                    try:
                        m = build_gen(gen, ctx, sfit); t = time.time(); m.fit(ctx["real_train"])
                        m.save(mdir)
                        if not (os.path.isdir(mdir) and os.listdir(mdir)):
                            raise RuntimeError("model save produced no files")
                        mark_done(fkey, dict(seconds=time.time() - t))
                        lv = m.loss_values()
                        if lv is not None:
                            save_df_verified(dpath("artifacts", f"loss__{ds}__{gen}.parquet"), lv)
                        free_gpu(m); print(f"[fit] done in {time.time()-t:.0f}s")
                    except Exception as e:
                        print(f"[fit] FAILED {gen}: {type(e).__name__}: {e} — skipping generator")
                        break

                skey_ = skey("sample", ds, gen, seed)
                spath = dpath("samples", ds, gen, f"seed{seed}", "synth.parquet")
                if is_done(skey_, spath):
                    synth = pd.read_parquet(spath)
                else:
                    try:
                        set_all_seeds(seed); m = load_gen(gen, ctx, sfit, mdir)
                        synth = m.sample(CFG["N_SYNTH"])[ctx["cat"] + ctx["num"]].reset_index(drop=True)
                        uf = synth.drop_duplicates().shape[0] / max(len(synth), 1)
                        if uf < 0.05:
                            print(f"[warn] {gen}/seed{seed} MODE-COLLAPSED (unique={uf:.1%})")
                        save_df_verified(spath, synth); mark_done(skey_); free_gpu(m)
                    except Exception as e:
                        print(f"[sample] FAILED {gen}/seed{seed}: {e}"); continue

                need = [v for v in VARIANTS if not ledger_has(ds, gen, seed, v)]
                if not need:
                    continue
                scar_df, sst = scar_repair(synth, ctx["constraints"], seed=seed,
                                           max_passes=CFG["REPAIR_MAX_PASSES"])
                rej_df, rst = rejection_baseline(synth, ctx["constraints"])
                a0 = audit(synth, ctx["constraints"])
                save_json_verified(dpath("artifacts", f"perconstraint__{ds}__{gen}__{seed}.json"),
                                   a0["per_constraint"])
                bundle = {"Original": (synth, None), "Rejection": (rej_df, rst),
                          "SCAR": (scar_df, sst)}
                for v in need:
                    vdf, vst = bundle[v]
                    row = dict(dataset=ds, generator=gen, seed=int(seed), variant=v)
                    row.update(evaluate(ctx, vdf, synth, seed))
                    if vst:
                        row.update(cells_changed=vst["cells_changed"], n_dropped=vst["n_dropped"],
                                   repair_seconds=vst["seconds"])
                    ledger_append(row)          # <-- the durable write
                    print(f"[eval] {ds}/{gen}/s{seed}/{v}: viol={row['record_violation_rate']:.3%} "
                          f"qual={row.get('quality_score', float('nan')):.3f} "
                          f"auroc={row.get('auroc_xgb', float('nan')):.3f}")
                LEDGER_CACHE[0] = ledger_read()
                progress()
        free_gpu()
    print("\n[driver] pass complete.")


if __name__ == "__main__":  # pragma: no cover
    run_experiment()
