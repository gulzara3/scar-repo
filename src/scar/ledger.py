"""Durable, append-only result storage.

Run-lock, fsync-verified writes, and an append-only JSONL ledger. Results are
never rebuilt from a directory listing, which is what makes a partial or stale
filesystem view unable to corrupt a completed run.

Extracted verbatim from the reference notebook ``notebooks/01_scar_pipeline.ipynb``,
which is the canonical artifact that produced the results in ``results/``.
The notebook remains the recommended entry point for a full run; these modules
exist so the implementation can be read, imported, and unit-tested in isolation.
"""

from __future__ import annotations

from .config import QUICK_TEST
import atexit
import glob
import hashlib
import json
import os
import shutil
import time
import pandas as pd

PROJECT = "SCAR_v4"
MODE = "quick" if QUICK_TEST else "full"

def mount_root():
    try:
        from google.colab import drive
        if not os.path.ismount("/content/drive"):
            drive.mount("/content/drive")
        root = f"/content/drive/MyDrive/{PROJECT}/{MODE}"
    except Exception as e:
        root = os.path.abspath(f"{PROJECT}/{MODE}")
        print(f"[drive] not on Colab ({type(e).__name__}); local root {root}")
    os.makedirs(root, exist_ok=True)
    return root


DRIVE_ROOT = mount_root()
LOCAL_ROOT = "/content/scar_v4_local" if os.path.isdir("/content") else os.path.abspath("scar_local")
os.makedirs(LOCAL_ROOT, exist_ok=True)
print(f"[root] drive={DRIVE_ROOT}\n[root] local={LOCAL_ROOT}")

# ------------------------------- hard run-lock --------------------------------
LOCK = os.path.join(DRIVE_ROOT, "RUN.lock")
RUN_ID = hashlib.md5(f"{time.time()}{os.getpid()}".encode()).hexdigest()[:10]


def acquire_lock():
    if os.path.exists(LOCK) and not FORCE_UNLOCK:
        try:
            info = json.load(open(LOCK))
            age = (time.time() - info.get("ts", 0)) / 60
        except Exception:
            info, age = {}, 999
        if age < 240:      # a live run within the last 4h
            raise RuntimeError(
                f"\n\n*** ANOTHER RUN HOLDS THE LOCK ***\n"
                f"  started {age:.0f} min ago by run_id={info.get('run_id')}\n"
                f"  Close other notebooks writing to {DRIVE_ROOT}.\n"
                f"  Concurrent writes are what created the 'support2 (1)' folder previously.\n"
                f"  If that run is definitely dead, set FORCE_UNLOCK = True and re-run.\n")
        print(f"[lock] stale lock ({age:.0f} min old) — taking over.")
    json.dump(dict(run_id=RUN_ID, ts=time.time()), open(LOCK, "w"))
    print(f"[lock] acquired (run_id={RUN_ID})")


def release_lock():
    try:
        if os.path.exists(LOCK) and json.load(open(LOCK)).get("run_id") == RUN_ID:
            os.remove(LOCK)
    except Exception:
        pass


acquire_lock()
atexit.register(release_lock)


# --------------------------- append-only results ledger ------------------------
# THE core fix. Each evaluation appends ONE json line. We never rebuild results by
# listing a directory, and nothing ever rewrites the ledger.
LEDGER_DRIVE = os.path.join(DRIVE_ROOT, "results_ledger.jsonl")
LEDGER_LOCAL = os.path.join(LOCAL_ROOT, "results_ledger.jsonl")


def _jdefault(o):
    if isinstance(o, (np.integer,)):  return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray):     return o.tolist()
    if isinstance(o, (np.bool_,)):    return bool(o)
    return str(o)


def ledger_append(record: dict):
    """Append one record to BOTH ledgers, flushing+fsync so a disconnect can't lose it."""
    line = json.dumps(record, default=_jdefault) + "\n"
    for path in (LEDGER_LOCAL, LEDGER_DRIVE):
        try:
            with open(path, "a") as fh:
                fh.write(line); fh.flush(); os.fsync(fh.fileno())
        except Exception as e:
            print(f"[ledger] warn: append to {path} failed ({e})")


def ledger_read() -> pd.DataFrame:
    """Read the ledger, preferring whichever copy has MORE records. Dedups on the key."""
    frames = []
    for path in (LEDGER_DRIVE, LEDGER_LOCAL):
        if not os.path.isfile(path):
            continue
        recs = []
        with open(path) as fh:
            for ln in fh:
                ln = ln.strip()
                if ln:
                    try: recs.append(json.loads(ln))
                    except Exception: pass       # tolerate a torn final line
        if recs:
            frames.append(pd.DataFrame(recs))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    keys = [k for k in ("dataset", "generator", "seed", "variant") if k in df.columns]
    if keys:
        df = df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    return df


def ledger_has(dataset, generator, seed, variant) -> bool:
    df = LEDGER_CACHE[0]
    if df.empty:
        return False
    m = ((df.dataset == dataset) & (df.generator == generator)
         & (df.seed == seed) & (df.variant == variant))
    return bool(m.any())


LEDGER_CACHE = [ledger_read()]     # single-element list so helpers can refresh it
print(f"[ledger] {len(LEDGER_CACHE[0])} records already recorded")


# ----------------------------- verified atomic writes --------------------------
def save_json_verified(path, obj, retries=3):
    for _ in range(retries):
        tmp = f"{path}.tmp"
        with open(tmp, "w") as fh:
            json.dump(obj, fh, indent=2, default=_jdefault); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, path)
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return True
        time.sleep(1)
    print(f"[io] WARNING: could not verify write of {path}")
    return False


def save_df_verified(path, df, retries=3):
    for _ in range(retries):
        tmp = f"{path}.tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return True
        time.sleep(1)
    return False


# ------------------------------ verified sentinels -----------------------------
SUCC = os.path.join(DRIVE_ROOT, "_success"); os.makedirs(SUCC, exist_ok=True)
for sub in ("datasets", "models", "samples", "figures", "tables", "artifacts"):
    os.makedirs(os.path.join(DRIVE_ROOT, sub), exist_ok=True)


def skey(*parts):
    return re.sub(r"[^0-9A-Za-z._=-]+", "_", "__".join(str(p) for p in parts))


def mark_done(key, meta=None):
    save_json_verified(os.path.join(SUCC, f"{key}.done"),
                       dict(key=key, ts=time.time(), run_id=RUN_ID, meta=meta or {}))


def is_done(key, artifact=None) -> bool:
    """A sentinel counts ONLY if its artifact really exists (files, or a non-empty dir)."""
    if not os.path.exists(os.path.join(SUCC, f"{key}.done")):
        return False
    if artifact is None:
        return True
    if os.path.isdir(artifact):
        return bool(os.listdir(artifact))
    return os.path.isfile(artifact) and os.path.getsize(artifact) > 0


def dpath(*parts):
    p = os.path.join(DRIVE_ROOT, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
