"""Synthetic data generators.

Wrappers for the five evaluated generators: GaussianCopula, CTGAN, TVAE
(via SDV), a self-contained tabular diffusion model, and the GReaT LLM generator.

Extracted verbatim from the reference notebook ``notebooks/01_scar_pipeline.ipynb``,
which is the canonical artifact that produced the results in ``results/``.
The notebook remains the recommended entry point for a full run; these modules
exist so the implementation can be read, imported, and unit-tested in isolation.
"""

from __future__ import annotations

from .config import CFG
import gc
import os
import time
import numpy as np
import pandas as pd
from sdv.metadata import SingleTableMetadata
from sdv.single_table import GaussianCopulaSynthesizer, CTGANSynthesizer, TVAESynthesizer
import torch.nn as nn

try:  # torch is only needed for the neural generators
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:  # pragma: no cover
    torch = None
    DEVICE = "cpu"

def make_metadata(df, cat, num):
    md = SingleTableMetadata(); md.detect_from_dataframe(df)
    for c in cat: md.update_column(column_name=c, sdtype="categorical")
    for c in num: md.update_column(column_name=c, sdtype="numerical")
    return md.to_dict()


def _inst(cls, md, **kw):
    meta = SingleTableMetadata.load_from_dict(md)
    while True:
        try: return cls(meta, **kw)
        except TypeError as e:
            bad = re.findall(r"'(\w+)'", str(e))
            if bad and bad[0] in kw: kw.pop(bad[0]); continue
            raise


class SDVGen:
    def __init__(self, kind, md, ctx, seed):
        self.kind = kind
        conf = dict(GaussCopula=(GaussianCopulaSynthesizer, {}),
                    CTGAN=(CTGANSynthesizer, dict(epochs=CFG["CTGAN_EPOCHS"], verbose=True,
                                                  cuda=torch.cuda.is_available())),
                    TVAE=(TVAESynthesizer, dict(epochs=CFG["TVAE_EPOCHS"], verbose=True,
                                                cuda=torch.cuda.is_available())))
        cls, kw = conf[kind]; self.model = _inst(cls, md, **kw)

    def fit(self, df): self.model.fit(df)
    def sample(self, n): return self.model.sample(n)
    def loss_values(self):
        try: return pd.DataFrame(self.model.get_loss_values())
        except Exception: return None
    def save(self, d):
        os.makedirs(d, exist_ok=True); self.model.save(os.path.join(d, "model.pkl"))

    @classmethod
    def load(cls_, kind, md, ctx, seed, d):
        o = cls_.__new__(cls_); o.kind = kind
        loader = dict(GaussCopula=GaussianCopulaSynthesizer, CTGAN=CTGANSynthesizer,
                      TVAE=TVAESynthesizer)[kind]
        o.model = loader.load(os.path.join(d, "model.pkl")); return o


class _Time(nn.Module):
    def __init__(self, d): super().__init__(); self.d = d
    def forward(self, t):
        h = self.d // 2
        f = torch.exp(-math.log(10000) * torch.arange(h, device=t.device) / max(h - 1, 1))
        a = t.float()[:, None] * f[None]
        return torch.cat([torch.sin(a), torch.cos(a)], -1)


class _Den(nn.Module):
    def __init__(self, d, td=128, hid=(256, 256, 256)):
        super().__init__()
        self.temb = nn.Sequential(_Time(td), nn.Linear(td, td), nn.SiLU())
        dims = [d + td] + list(hid); L = []
        for i in range(len(dims) - 1): L += [nn.Linear(dims[i], dims[i + 1]), nn.SiLU()]
        self.body = nn.Sequential(*L); self.head = nn.Linear(dims[-1], d)
    def forward(self, x, t): return self.head(self.body(torch.cat([x, self.temb(t)], -1)))


class TabDiffusion:
    """Self-contained Gaussian tabular diffusion (numeric branch = TabDDPM; categorical
    branch = Gaussian relaxation of the one-hot simplex, argmax-decoded)."""
    def __init__(self, ctx, seed, T=1000, epochs=600, lr=1e-3, batch=4096,
                 hid=(256, 256, 256), ckpt=None, every=50):
        self.cat, self.num, self.seed = ctx["cat"], ctx["num"], seed
        self.T, self.epochs, self.lr, self.batch, self.hid = T, epochs, lr, batch, hid
        self.ckpt, self.every = ckpt, every
        self.enc, self.model, self.loss_hist = None, None, []
        b = torch.linspace(1e-4, 0.02, T)
        self.beta, self.alpha = b, 1 - b; self.abar = torch.cumprod(self.alpha, 0)

    def _fit_enc(self, df):
        cats = {c: sorted(df[c].astype(str).unique().tolist()) for c in self.cat}
        mean = {c: float(pd.to_numeric(df[c]).mean()) for c in self.num}
        std = {c: float(pd.to_numeric(df[c]).std() + 1e-6) for c in self.num}
        isint = {c: bool(pd.to_numeric(df[c]).round().eq(pd.to_numeric(df[c])).all()) for c in self.num}
        off, o = {}, 0
        for c in self.num: off[f"num|{c}"] = (o, o + 1); o += 1
        for c in self.cat: off[f"cat|{c}"] = (o, o + len(cats[c])); o += len(cats[c])
        self.enc = dict(cats=cats, mean=mean, std=std, isint=isint, off=off, dim=o)

    def _encode(self, df):
        X = np.zeros((len(df), self.enc["dim"]), np.float32)
        for c in self.num:
            s, _ = self.enc["off"][f"num|{c}"]
            X[:, s] = (pd.to_numeric(df[c]).to_numpy() - self.enc["mean"][c]) / self.enc["std"][c]
        for c in self.cat:
            s, _ = self.enc["off"][f"cat|{c}"]
            idx = {v: i for i, v in enumerate(self.enc["cats"][c])}
            X[np.arange(len(df)), s + df[c].astype(str).map(idx).fillna(0).astype(int).to_numpy()] = 1.0
        return X

    def _decode(self, X):
        out = {}
        for c in self.num:
            s, _ = self.enc["off"][f"num|{c}"]
            v = X[:, s] * self.enc["std"][c] + self.enc["mean"][c]
            out[c] = np.round(v).astype(int) if self.enc["isint"][c] else v
        for c in self.cat:
            s, e = self.enc["off"][f"cat|{c}"]
            out[c] = np.array(self.enc["cats"][c])[X[:, s:e].argmax(1)]
        return pd.DataFrame(out)[self.cat + self.num]

    def _save_ck(self, ep):
        if not self.ckpt: return
        os.makedirs(self.ckpt, exist_ok=True)
        tmp = os.path.join(self.ckpt, "ck.pt.tmp")
        torch.save(dict(epoch=ep, model=self.model.state_dict(), opt=self.opt.state_dict(),
                        enc=self.enc, loss=self.loss_hist, hid=self.hid), tmp)
        os.replace(tmp, os.path.join(self.ckpt, "ck.pt"))

    def _resume(self):
        p = os.path.join(self.ckpt, "ck.pt") if self.ckpt else None
        if p and os.path.exists(p):
            ck = torch.load(p, map_location=DEVICE)
            self.enc = ck["enc"]; self.hid = tuple(ck["hid"])
            self.model = _Den(self.enc["dim"], hid=self.hid).to(DEVICE)
            self.model.load_state_dict(ck["model"])
            self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
            self.opt.load_state_dict(ck["opt"]); self.loss_hist = ck["loss"]
            print(f"[diff] resumed @epoch {ck['epoch']}")
            return ck["epoch"] + 1
        return 0

    def fit(self, df):
        set_all_seeds(self.seed)
        if self.enc is None: self._fit_enc(df)
        start = self._resume() if self.model is None else 0
        if self.model is None:
            self.model = _Den(self.enc["dim"], hid=self.hid).to(DEVICE)
            self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        X = torch.tensor(self._encode(df), device=DEVICE); abar = self.abar.to(DEVICE); n = len(X)
        for ep in range(start, self.epochs):
            perm = torch.randperm(n, device=DEVICE); tot = 0.0
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]; x0 = X[b]
                t = torch.randint(0, self.T, (len(b),), device=DEVICE)
                eps = torch.randn_like(x0); at = abar[t][:, None]
                xt = torch.sqrt(at) * x0 + torch.sqrt(1 - at) * eps
                loss = ((self.model(xt, t) - eps) ** 2).mean()
                self.opt.zero_grad(); loss.backward(); self.opt.step()
                tot += float(loss) * len(b)
            self.loss_hist.append(tot / n)
            if self.every and (ep + 1) % self.every == 0: self._save_ck(ep)
        self._save_ck(self.epochs - 1)

    @torch.no_grad()
    def sample(self, n):
        self.model.eval()
        beta, alpha, abar = self.beta.to(DEVICE), self.alpha.to(DEVICE), self.abar.to(DEVICE)
        x = torch.randn(n, self.enc["dim"], device=DEVICE)
        for t in reversed(range(self.T)):
            tt = torch.full((n,), t, device=DEVICE, dtype=torch.long)
            eps = self.model(x, tt); a, ab, bt = alpha[t], abar[t], beta[t]
            mean = (x - bt / torch.sqrt(1 - ab) * eps) / torch.sqrt(a)
            x = mean + (torch.sqrt(bt) * torch.randn_like(x) if t > 0 else 0.0)
        return self._decode(x.cpu().numpy())

    def loss_values(self):
        return pd.DataFrame({"Loss": self.loss_hist}) if self.loss_hist else None

    def save(self, d):
        os.makedirs(d, exist_ok=True)
        torch.save(dict(model=self.model.state_dict(), enc=self.enc, hid=self.hid,
                        loss=self.loss_hist, T=self.T), os.path.join(d, "diff.pt"))

    @classmethod
    def load(cls, ctx, seed, d):
        o = cls(ctx, seed); ck = torch.load(os.path.join(d, "diff.pt"), map_location=DEVICE)
        o.enc, o.hid, o.T = ck["enc"], tuple(ck["hid"]), ck["T"]; o.loss_hist = ck.get("loss", [])
        b = torch.linspace(1e-4, 0.02, o.T); o.beta, o.alpha = b, 1 - b
        o.abar = torch.cumprod(o.alpha, 0)
        o.model = _Den(o.enc["dim"], hid=o.hid).to(DEVICE); o.model.load_state_dict(ck["model"])
        return o


class GReaTGen:
    def __init__(self, ctx, seed, expdir):
        self.cat, self.num, self.seed, self.expdir = ctx["cat"], ctx["num"], seed, expdir
        self.model = None
        self.med = {c: int(pd.to_numeric(ctx["real_train"][c]).median()) for c in self.num}

    def fit(self, df):
        from be_great import GReaT
        os.makedirs(self.expdir, exist_ok=True)
        kw = dict(llm="distilgpt2", experiment_dir=self.expdir, epochs=CFG["GREAT_EPOCHS"],
                  batch_size=32, save_strategy="steps", save_steps=CFG["GREAT_SAVE_STEPS"],
                  save_total_limit=2, logging_steps=100)
        try: self.model = GReaT(**kw, fp16=torch.cuda.is_available())
        except TypeError: self.model = GReaT(**kw)
        sub = df.sample(min(CFG["GREAT_TRAIN_ROWS"], len(df)), random_state=self.seed)
        resume = bool(glob.glob(os.path.join(self.expdir, "checkpoint-*")))
        print(f"[great] fit (resume={resume})")
        try: self.model.fit(sub, resume_from_checkpoint=resume)
        except TypeError: self.model.fit(sub)

    def sample(self, n):
        s = self.model.sample(n_samples=n, k=50, max_length=400,
                              device=DEVICE if DEVICE == "cuda" else "cpu")
        for c in self.num:
            s[c] = pd.to_numeric(s[c], errors="coerce").fillna(self.med[c]).round().astype(int)
        for c in self.cat: s[c] = s[c].astype(str)
        return s[self.cat + self.num].reset_index(drop=True)

    def loss_values(self): return None
    def save(self, d):
        os.makedirs(d, exist_ok=True)
        try: self.model.save(d)
        except Exception as e: print(f"[great] save warn: {e}")

    @classmethod
    def load(cls, ctx, seed, expdir, d):
        from be_great import GReaT
        o = cls(ctx, seed, expdir); o.model = GReaT.load_from_dir(d); return o


def build_gen(kind, ctx, seed):
    if kind in ("GaussCopula", "CTGAN", "TVAE"): return SDVGen(kind, ctx["metadata"], ctx, seed)
    if kind == "TabDiffusion":
        ck = dpath("models", ctx["name"], kind, f"seed{seed}", "diffck") + "/"
        return TabDiffusion(ctx, seed, T=CFG["DIFF_T"], epochs=CFG["DIFF_EPOCHS"],
                            ckpt=ck, every=max(CFG["DIFF_EPOCHS"] // 8, 5))
    if kind == "GReaT-LLM":
        return GReaTGen(ctx, seed, dpath("models", ctx["name"], kind, f"seed{seed}", "hf") + "/")
    raise ValueError(kind)


def load_gen(kind, ctx, seed, d):
    if kind in ("GaussCopula", "CTGAN", "TVAE"): return SDVGen.load(kind, ctx["metadata"], ctx, seed, d)
    if kind == "TabDiffusion": return TabDiffusion.load(ctx, seed, d)
    if kind == "GReaT-LLM":
        return GReaTGen.load(ctx, seed, dpath("models", ctx["name"], kind, f"seed{seed}", "hf") + "/", d)
    raise ValueError(kind)
