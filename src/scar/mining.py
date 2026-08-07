"""LLM proposer and the hybrid mining driver.

The language-model constraint proposer, the hybrid mining driver that merges all
three proposers through the validation gate, and the mining-validity evaluation.

Extracted verbatim from the reference notebook ``notebooks/01_scar_pipeline.ipynb``,
which is the canonical artifact that produced the results in ``results/``.
The notebook remains the recommended entry point for a full run; these modules
exist so the implementation can be read, imported, and unit-tested in isolation.
"""

from __future__ import annotations

from .config import CFG
import json
import re
import numpy as np
import pandas as pd
from .constraints import audit, mine_assoc, mine_domain, mine_ordering, mine_range, validate_candidates

_LLM_PROMPT = """You are a clinical data-quality expert. Below is a hospital table schema and
three example rows.
SCHEMA:
{schema}
EXAMPLE ROWS (JSON):
{rows}
Propose 5-8 DOMAIN-SEMANTIC integrity constraints any medically valid record must satisfy.
Output ONLY a JSON array; each element MUST use this DSL exactly:
{{"name":"<id>","ctype":"implication",
  "if":[{{"col":"<column>","op":"==|in","value":<string or list>}}],"if_mode":"all",
  "then":[{{"col":"<column>","op":"==|in","value":<string or list>}}],"then_mode":"all"}}
Use ONLY the column names and values shown. Output the JSON array and nothing else."""

def llm_propose(real, num, model_name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"[llm] loading {model_name} ...")
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map="auto")
    lines = []
    for c in real.columns:
        if c in num:
            x = pd.to_numeric(real[c], errors="coerce")
            lines.append(f"- {c} (numeric): min={x.min()}, max={x.max()}, median={x.median()}")
        else:
            lines.append(f"- {c} (categorical): values={real[c].astype(str).value_counts().index.tolist()[:12]}")
    prompt = _LLM_PROMPT.format(schema="\n".join(lines),
        rows=json.dumps(real.sample(3, random_state=7).to_dict(orient="records"), default=str)[:1500])
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        out = mdl.generate(**inp, max_new_tokens=900, do_sample=True, temperature=0.3,
                           top_p=0.9, pad_token_id=tok.eos_token_id)
    dec = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    del mdl
    if DEVICE == "cuda": torch.cuda.empty_cache()
    m = re.search(r"\[.*\]", dec, flags=re.DOTALL)
    if not m: return []
    try: items = json.loads(re.sub(r",\s*([\]}])", r"\1", m.group(0)))
    except Exception: return []
    obs = {c: set(real[c].astype(str).unique()) for c in real.columns}
    out_c = []
    for i, it in enumerate(items if isinstance(items, list) else []):
        try:
            ok = True
            for side in ("if", "then"):
                clean = []
                for p in it.get(side, []):
                    col, op = p.get("col"), p.get("op")
                    if col not in real.columns or op not in {"==", "in"}: ok = False; break
                    v = p.get("value")
                    if op == "in":
                        v = [str(x) for x in (v if isinstance(v, list) else [v]) if str(x) in obs[col]]
                        if not v: ok = False; break
                    else:
                        if str(v) not in obs[col]: ok = False; break
                        v = str(v)
                    clean.append(dict(col=col, op=op, value=v))
                if not ok or not clean: ok = False; break
                it[side] = clean
            if not ok: continue
            out_c.append(dict(name=f"llm::{it.get('name', f'r{i}')}", ctype="implication",
                              **{"if": it["if"]}, if_mode="all", then=it["then"],
                              then_mode="all", severity=2, source="llm"))
        except Exception: continue
    return out_c


def mine_constraints(ctx):
    name = ctx["name"]; key = skey("mine", name); out = dpath("datasets", name, "constraints.json")
    if is_done(key, out):
        p = json.load(open(out))
        print(f"[mine] '{name}': {len(p['constraints'])} constraints from cache")
        return p["constraints"]
    real, cat, num = ctx["real_train"], ctx["cat"], ctx["num"]
    t0 = time.time()
    cands = (mine_range(real, num) + mine_domain(real, cat)
             + mine_assoc(real, cat, CFG["TAU_ASSOC"], CFG["MIN_SUPPORT"],
                          CFG["MAX_CARDINALITY"], CFG["MAX_ASSOC_RULES"])
             + mine_ordering(real, num, CFG["TAU_ASSOC"]))
    n_class = len(cands)
    cands += ctx["kb_fn"](cat, num)
    llm_raw = []
    if CFG["USE_LLM_MINER"]:
        try: llm_raw = llm_propose(real, num, CFG["LLM_MINER_MODEL"])
        except Exception as e: print(f"[llm] disabled: {type(e).__name__}: {e}")
    cands += llm_raw
    cs, rej = validate_candidates(cands, real, CFG["TAU_SEMANTIC"], CFG["MIN_SUPPORT"])
    llm_kept = sum(1 for c in cs if "llm" in c.get("sources", []))
    meta = dict(dataset=name, n_candidates=len(cands), n_classical=n_class,
                n_llm_raw=len(llm_raw), n_llm_kept=llm_kept, n_validated=len(cs),
                n_rejected=len(rej), seconds=time.time() - t0,
                llm_acceptance=(llm_kept / len(llm_raw)) if llm_raw else None,
                rejected_examples=[[c["name"], w] for c, w in rej[:10]])
    save_json_verified(out, dict(constraints=cs, meta=meta)); mark_done(key)
    print(f"[mine] '{name}': {len(cs)} validated, {len(rej)} rejected, "
          f"LLM acceptance={meta['llm_acceptance']}")
    for c in cs:
        if c["severity"] >= 3:
            print(f"    [critical] {c['name']} (support={c['real_support']}, "
                  f"viol={c['real_violation_rate']:.4f})")
    return cs


def mining_validity(ctx, cs):
    name, ho = ctx["name"], ctx["real_holdout"]
    rates, ok = [], 0
    for c in cs:
        v = violation_mask(ho, c)
        if c["ctype"] == "implication":
            sup = int(antecedent_mask(ho, c).sum())
            r = float(v.sum() / max(sup, 1)) if sup else 0.0
        else:
            r = float(v.mean())
        rates.append(r); ok += int(r <= CFG["TAU_SEMANTIC"])
    res = dict(dataset=name, n_constraints=len(cs),
               holdout_precision=ok / max(len(cs), 1),
               mean_holdout_violation=float(np.mean(rates)) if rates else 0.0,
               n_ground_truth=0, automatic_recall=None, total_recall=None)
    gt = GROUND_TRUTH.get(name, [])
    if gt:
        # Re-derive the automatic candidate set: dedup relabels merged rules as
        # 'knowledge_bank', which would otherwise hide what the miner found on its own.
        real, cat, num = ctx["real_train"], ctx["cat"], ctx["num"]
        auto = (mine_assoc(real, cat, CFG["TAU_ASSOC"], CFG["MIN_SUPPORT"],
                           CFG["MAX_CARDINALITY"], top_k=10 ** 9)
                + mine_ordering(real, num, CFG["TAU_ASSOC"])
                + mine_range(real, num) + mine_domain(real, cat))
        res["n_ground_truth"] = len(gt)
        res["automatic_recall"] = sum(any(constraint_matches(g, c) for c in auto) for g in gt) / len(gt)
        res["total_recall"] = sum(any(constraint_matches(g, c) for c in cs) for g in gt) / len(gt)
    return res
