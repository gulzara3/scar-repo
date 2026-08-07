"""Dataset loaders and expert knowledge banks.

Loaders for Diabetes-130, SUPPORT2, and Synthea, together with the small
dataset-specific expert constraint banks (including the deliberately false
negative controls used to test the validation gate).

Extracted verbatim from the reference notebook ``notebooks/01_scar_pipeline.ipynb``,
which is the canonical artifact that produced the results in ``results/``.
The notebook remains the recommended entry point for a full run; these modules
exist so the implementation can be read, imported, and unit-tested in isolation.
"""

from __future__ import annotations

from .config import CFG
import io
import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd

def _group_icd9(code):
    if code is None or (isinstance(code, float) and math.isnan(code)):
        return "Missing"
    c = str(code).strip()
    if c in ("", "?", "nan", "None"): return "Missing"
    if c.startswith("V"):
        d = re.findall(r"\d+", c); v = int(d[0]) if d else -1
        return "Pregnancy" if v in (22, 23, 27, 28) else "Other"
    if c.startswith("E"): return "Injury"
    try: f = float(c)
    except ValueError: return "Other"
    if 250 <= f < 251:              return "Diabetes"
    if 390 <= f <= 459 or f == 785: return "Circulatory"
    if 460 <= f <= 519 or f == 786: return "Respiratory"
    if 520 <= f <= 579 or f == 787: return "Digestive"
    if 580 <= f <= 629 or f == 788: return "Genitourinary"
    if 630 <= f <= 679:             return "Pregnancy"
    if 680 <= f <= 709 or f == 782: return "Skin"
    if 710 <= f <= 739:             return "Musculoskeletal"
    if 800 <= f <= 999:             return "Injury"
    if 140 <= f <= 239:             return "Neoplasms"
    return "Other"


DIAB_MEDS = ["metformin", "glipizide", "glyburide", "pioglitazone", "rosiglitazone", "insulin"]


def load_diabetes130():
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=296)
    df = pd.concat([p for p in (ds.data.ids, ds.data.features, ds.data.targets)
                    if p is not None], axis=1).replace("?", np.nan)
    if "patient_nbr" in df.columns:
        sc = "encounter_id" if "encounter_id" in df.columns else df.columns[0]
        df = df.sort_values(sc).drop_duplicates(subset="patient_nbr", keep="first")
    for c in ("encounter_id", "patient_nbr", "weight", "payer_code", "medical_specialty"):
        if c in df.columns: df = df.drop(columns=c)
    df = df[df["gender"].isin(["Male", "Female"])]
    df["diag1_group"] = df["diag_1"].apply(_group_icd9)
    df["race"] = df["race"].fillna("Unknown")
    for c in ("max_glu_serum", "A1Cresult"): df[c] = df[c].fillna("None")
    for c in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
        df[c] = df[c].astype("Int64").astype(str)
    cat = (["race", "gender", "age", "admission_type_id", "discharge_disposition_id",
            "admission_source_id", "diag1_group", "max_glu_serum", "A1Cresult"]
           + DIAB_MEDS + ["change", "diabetesMed", "readmitted"])
    num = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
    df = df[cat + num].dropna().reset_index(drop=True)
    for c in num: df[c] = pd.to_numeric(df[c], errors="coerce").round().astype(int)
    for c in cat: df[c] = df[c].astype(str)
    return dict(df=df, cat=cat, num=num, target="readmitted", positive="<30")


def kb_diabetes(cat, num):
    act, dose = ["Up", "Down", "Steady"], ["Up", "Down"]
    med = [m for m in DIAB_MEDS if m in cat]
    return [
        dict(name="sem::pregnancy_implies_female", ctype="implication", severity=3,
             **{"if": [dict(col="diag1_group", op="==", value="Pregnancy")]}, if_mode="all",
             then=[dict(col="gender", op="==", value="Female")], then_mode="all",
             source="knowledge_bank"),
        dict(name="sem::expired_never_readmitted", ctype="implication", severity=3,
             **{"if": [dict(col="discharge_disposition_id", op="in",
                            value=["11", "19", "20", "21"])]}, if_mode="all",
             then=[dict(col="readmitted", op="==", value="NO")], then_mode="all",
             source="knowledge_bank"),
        dict(name="sem::active_med_implies_diabetesMed", ctype="implication", severity=2,
             **{"if": [dict(col=m, op="in", value=act) for m in med]}, if_mode="any",
             then=[dict(col="diabetesMed", op="==", value="Yes")], then_mode="all",
             source="knowledge_bank"),
        dict(name="sem::dose_change_implies_change_flag", ctype="implication", severity=2,
             **{"if": [dict(col=m, op="in", value=dose) for m in med]}, if_mode="any",
             then=[dict(col="change", op="==", value="Ch")], then_mode="all",
             source="knowledge_bank"),
        dict(name="sem::change_implies_dose(EXPECT-REJECT)", ctype="implication", severity=2,
             **{"if": [dict(col="change", op="==", value="Ch")]}, if_mode="all",
             then=[dict(col=m, op="in", value=dose) for m in med], then_mode="any",
             source="knowledge_bank"),
    ]


def load_support2():
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=880)
    df = pd.concat([p for p in (ds.data.ids, ds.data.features, ds.data.targets)
                    if p is not None], axis=1)
    df.columns = [str(c) for c in df.columns]
    kc = [c for c in ["sex", "dzgroup", "dzclass", "race", "ca", "diabetes", "dementia",
                      "death", "hospdead"] if c in df.columns]
    kn = [c for c in ["age", "num.co", "scoma", "meanbp", "hrt", "resp", "temp", "slos",
                      "d.time"] if c in df.columns]
    df = df[kc + kn].copy()
    for c in kc:
        df[c] = df[c].astype(str).str.strip().replace({"0.0": "0", "1.0": "1"})
    df = df.replace({"nan": np.nan, "None": np.nan, "": np.nan}).dropna().reset_index(drop=True)
    for c in kn: df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    for c in kn: df[c] = df[c].round().astype(int)
    for c in kc: df[c] = df[c].astype(str)
    return dict(df=df, cat=kc, num=kn, target="death", positive="1")


def kb_support2(cat, num):
    kb = []
    if {"hospdead", "death"} <= set(cat):
        kb.append(dict(name="sem::hospdead_implies_death", ctype="implication", severity=3,
                       **{"if": [dict(col="hospdead", op="==", value="1")]}, if_mode="all",
                       then=[dict(col="death", op="==", value="1")], then_mode="all",
                       source="knowledge_bank"))
    if {"sex", "dzclass"} <= set(cat):
        kb.append(dict(name="sem::male_implies_ARF(EXPECT-REJECT)", ctype="implication",
                       severity=2,
                       **{"if": [dict(col="sex", op="==", value="male")]}, if_mode="all",
                       then=[dict(col="dzclass", op="==", value="ARF/MOSF")], then_mode="all",
                       source="knowledge_bank"))
    return kb


def _synthea_csv(n, seed, workdir):
    os.makedirs(workdir, exist_ok=True)
    if shutil.which("java") is None:
        print("[synthea] installing JRE ...")
        subprocess.run("apt-get -qq update && apt-get -qq install -y default-jre-headless",
                       shell=True, check=False)
    if shutil.which("java") is None:
        raise RuntimeError("Java unavailable; cannot generate Synthea.")
    jar = os.path.join(workdir, "synthea.jar")
    if not os.path.exists(jar):
        print("[synthea] downloading jar ...")
        urllib.request.urlretrieve(
            "https://github.com/synthetichealth/synthea/releases/latest/download/"
            "synthea-with-dependencies.jar", jar)
    out = os.path.join(workdir, "out")
    print(f"[synthea] generating {n} patients (a few minutes) ...")
    subprocess.run(["java", "-jar", jar, "-p", str(n), "-s", str(seed),
                    "--exporter.csv.export", "true", "--exporter.baseDirectory", out,
                    "--generate.only_alive_patients", "false"],
                   capture_output=True, text=True, cwd=workdir)
    csvdir = os.path.join(out, "csv")
    if not os.path.exists(os.path.join(csvdir, "patients.csv")):
        raise RuntimeError("Synthea produced no patients.csv")
    return csvdir


def load_synthea():
    wd = "/content/synthea_work" if os.path.isdir("/content") else os.path.abspath("synthea_work")
    csvdir = _synthea_csv(CFG["SYNTHEA_N"], CFG["MASTER_SEED"], wd)
    pat = pd.read_csv(os.path.join(csvdir, "patients.csv"))
    try:
        con = pd.read_csv(os.path.join(csvdir, "conditions.csv"),
                          usecols=["PATIENT", "DESCRIPTION"])
        d = con["DESCRIPTION"].astype(str)
        preg = set(con.loc[d.str.contains("pregnan|gestation|fetus", case=False, na=False), "PATIENT"])
        pros = set(con.loc[d.str.contains("prostat", case=False, na=False), "PATIENT"])
    except Exception:
        preg, pros = set(), set()
    birth = pd.to_datetime(pat["BIRTHDATE"], errors="coerce")
    death = pd.to_datetime(pat.get("DEATHDATE"), errors="coerce")
    ref = death.fillna(pd.Timestamp("2020-01-01"))
    df = pd.DataFrame({
        "gender": pat["GENDER"].astype(str), "race": pat["RACE"].astype(str),
        "ethnicity": pat["ETHNICITY"].astype(str),
        "marital": pat.get("MARITAL", pd.Series(["Unknown"] * len(pat))).fillna("Unknown").astype(str),
        "deceased": np.where(death.notna(), "Yes", "No"),
        "pregnancy": np.where(pat["Id"].isin(preg), "Yes", "No"),
        "prostate": np.where(pat["Id"].isin(pros), "Yes", "No"),
        "age": ((ref - birth).dt.days // 365).clip(lower=0).fillna(0).astype(int),
        "healthcare_expenses": pd.to_numeric(pat.get("HEALTHCARE_EXPENSES"), errors="coerce")
                                 .fillna(0).round().astype(int),
        "income": pd.to_numeric(pat.get("INCOME"), errors="coerce").fillna(0).round().astype(int)})
    df = df[df["gender"].isin(["M", "F"])].dropna().reset_index(drop=True)
    cat = ["gender", "race", "ethnicity", "marital", "deceased", "pregnancy", "prostate"]
    num = ["age", "healthcare_expenses", "income"]
    for c in cat: df[c] = df[c].astype(str)
    return dict(df=df, cat=cat, num=num, target="deceased", positive="Yes")


def kb_synthea(cat, num):
    return [
        dict(name="sem::pregnancy_implies_female", ctype="implication", severity=3,
             **{"if": [dict(col="pregnancy", op="==", value="Yes")]}, if_mode="all",
             then=[dict(col="gender", op="==", value="F")], then_mode="all",
             source="knowledge_bank"),
        dict(name="sem::prostate_implies_male", ctype="implication", severity=3,
             **{"if": [dict(col="prostate", op="==", value="Yes")]}, if_mode="all",
             then=[dict(col="gender", op="==", value="M")], then_mode="all",
             source="knowledge_bank"),
        dict(name="sem::male_implies_deceased(EXPECT-REJECT)", ctype="implication", severity=2,
             **{"if": [dict(col="gender", op="==", value="M")]}, if_mode="all",
             then=[dict(col="deceased", op="==", value="Yes")], then_mode="all",
             source="knowledge_bank"),
    ]


LOADERS = dict(diabetes130=load_diabetes130, support2=load_support2, synthea=load_synthea)
KBANKS = dict(diabetes130=kb_diabetes, support2=kb_support2, synthea=kb_synthea)

GROUND_TRUTH = dict(synthea=[
    dict(name="GT::pregnancy_implies_female", ctype="implication",
         **{"if": [dict(col="pregnancy", op="==", value="Yes")]}, if_mode="all",
         then=[dict(col="gender", op="==", value="F")], then_mode="all"),
    dict(name="GT::prostate_implies_male", ctype="implication",
         **{"if": [dict(col="prostate", op="==", value="Yes")]}, if_mode="all",
         then=[dict(col="gender", op="==", value="M")], then_mode="all")])


def prepare_dataset(name):
    key = skey("prep", name, CFG["N_REAL_TRAIN"])
    tr, ho = dpath("datasets", name, "train.parquet"), dpath("datasets", name, "holdout.parquet")
    sc = dpath("datasets", name, "schema.json")
    if is_done(key, tr) and os.path.isfile(ho) and os.path.isfile(sc):
        schema = json.load(open(sc))
        schema["real_train"], schema["real_holdout"] = pd.read_parquet(tr), pd.read_parquet(ho)
        print(f"[data] '{name}' from cache: {schema['real_train'].shape}")
    else:
        print(f"[data] preparing '{name}' ...")
        spec = LOADERS[name]()
        from sklearn.model_selection import train_test_split
        y = (spec["df"][spec["target"]].astype(str) == spec["positive"]).astype(int)
        strat = y if y.nunique() == 2 and y.value_counts().min() >= 2 else None
        trp, hop = train_test_split(spec["df"], test_size=0.25,
                                    random_state=CFG["MASTER_SEED"], stratify=strat)
        rt = trp.sample(min(CFG["N_REAL_TRAIN"], len(trp)),
                        random_state=CFG["MASTER_SEED"]).reset_index(drop=True)
        rh = hop.sample(min(CFG["N_REAL_HOLDOUT"], len(hop)),
                        random_state=CFG["MASTER_SEED"]).reset_index(drop=True)
        save_df_verified(tr, rt); save_df_verified(ho, rh)
        schema = dict(name=name, cat=spec["cat"], num=spec["num"],
                      target=spec["target"], positive=spec["positive"])
        save_json_verified(sc, schema); mark_done(key)
        schema["real_train"], schema["real_holdout"] = rt, rh
        print(f"[data] '{name}': train={rt.shape} holdout={rh.shape}")
    schema["kb_fn"] = KBANKS[name]
    schema["feature_cats"] = [c for c in schema["cat"] if c != schema["target"]]
    return schema
