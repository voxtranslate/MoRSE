"""
Trainer of MoRSE.

Full-batch training of the stage autoencoder (shared monotone basis + one code per training reach) on the
training curves; every EVAL_EVERY epochs a quick forest is fitted on the current codes and the validation-fold stage RMSE of the whole
pipeline is recorded; the best checkpoint on the validation fold is kept, then the final forest (FOREST_TREES) is fitted on its codes.
Model loading / saving, automatic resume from the last checkpoint (every CKPT_EVERY epochs), train vs validation curves.
The two choices made on the validation fold are here too: the number J of basis curves (select_rank) and the blend weight w of the
boosted expert (build_blend); options within SELECTION_TOL of the best criterion are tied and the simplest one is kept.
"""
import json
import os
import pickle
import time

import pandas as pd

import numpy as np
import torch

from Loss import StageLoss
from Inferencer import curve_stats, depth_stats
from Model import BoostingExpert, CodeRegionaliser, MoRSEBlend, MoRSEMember, StageAutoencoder, n_params, predict_curves
from Utils import seed_all

_NOT_IN_SIGNATURE = {"OUT_DIR", "DATA_ROOT", "SEARCH_ROOTS", "DEVICE", "NUM_THREADS", "VERBOSE", "SELECTION_TOL"}


def config_signature(c):
    """Hash of every setting that changes what is trained, plus the code version: a checkpoint is resumed only when it matches."""
    import hashlib
    items = {}
    for k in sorted(dir(c)):
        if k.isupper() and k not in _NOT_IN_SIGNATURE:
            v = getattr(c, k)
            if isinstance(v, (int, float, str, bool, tuple, list, dict, type(None))):
                items[k] = repr(v)
    return hashlib.sha1(json.dumps(items, sort_keys=True).encode()).hexdigest()


def val_rmse(d, H, rows):
    days = d.days_f["test"] if d.c.VAL_ON_TEST_PERIOD else d.days_f["val"]
    hp = d.stage_at(H[rows], d.q[days]); ht = d.HSEG[days][:, rows].astype("float64")
    return float(np.sqrt(((hp - ht) ** 2).mean()))


class Trainer:
    def __init__(self, c, data, tag="main", seed=42, out_dir=None, verbose=True):
        self.c, self.data, self.tag, self.seed, self.verbose = c, data, tag, int(seed), verbose
        self.dir = os.path.join(out_dir or os.path.join(c.OUT_DIR, "checkpoints"), f"{tag}_s{seed}")
        os.makedirs(self.dir, exist_ok=True)
        self.sig = config_signature(c)
        sp = os.path.join(self.dir, "signature.txt")
        old = open(sp).read().strip() if os.path.exists(sp) else None
        if old != self.sig:                                                  # checkpoints of another configuration or code version
            for f in os.listdir(self.dir):
                os.remove(os.path.join(self.dir, f))
            open(sp, "w").write(self.sig)
        self.dev = torch.device(c.DEVICE)

    def _t(self, a, dt=torch.float32):
        return torch.as_tensor(a, dtype=dt, device=self.dev)

    def fit(self):
        seed_all(self.seed); torch.set_num_threads(self.c.NUM_THREADS)
        return self._fit_morse()

    # ------------------------------------------------------------------------------------------------- shared loop
    def _loop(self, model, step_fn, eval_fn, params):
        c = self.c; lr = c.LR_AE
        opt = torch.optim.Adam(params, lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c.EPOCHS, eta_min=lr * 0.02)
        last = os.path.join(self.dir, "last.pt"); best_p = os.path.join(self.dir, "best.pt")
        ep0, best, hist = 0, 1e9, []
        if os.path.exists(last):
            ck = torch.load(last, map_location=self.dev, weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            ep0, best, hist = ck["epoch"], ck["best"], ck["hist"]
            torch.set_rng_state(ck["rng"].cpu())                            # the RNG state must be a CPU ByteTensor (map_location moves it)
            if torch.cuda.is_available() and ck.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all([t.cpu() for t in ck["cuda_rng"]])
            if self.verbose:
                print(f"  [{self.tag} s{self.seed}] resumed at epoch {ep0}", flush=True)
        t0 = time.time()
        for ep in range(ep0, c.EPOCHS):
            model.train(); out = step_fn()
            opt.zero_grad(set_to_none=True); out["loss"].backward(); opt.step(); sched.step()
            if (ep + 1) % c.EVAL_EVERY == 0 or ep + 1 == c.EPOCHS:
                model.eval(); v, tr_rmse = eval_fn()
                hist.append(dict(epoch=ep + 1, train_loss=float(out["loss"].detach()), train_rmse=float(tr_rmse), val_rmse=v))
                if v < best:
                    best = v; torch.save({"model": model.state_dict(), "epoch": ep + 1, "val_rmse": v}, best_p)
            if (ep + 1) % c.CKPT_EVERY == 0 or ep + 1 == c.EPOCHS:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep + 1,
                            "best": best, "hist": hist, "rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, last)
                json.dump(hist, open(os.path.join(self.dir, "history.json"), "w"))
        ck = torch.load(best_p, map_location=self.dev, weights_only=False)
        model.load_state_dict(ck["model"]); model.eval()
        self.history, self.best, self.train_s = hist, ck, time.time() - t0
        return model

    # ------------------------------------------------------------------------------------------------- MoRSE
    def _fit_morse(self):
        c, d = self.c, self.data; tr = d.reaches["train"]; rv = d.reaches["val"]
        ae = StageAutoencoder(len(tr), d.levels, d.K_in, c.RANK, c.ONSET_SHIFT, c.GATE).to(self.dev)
        Y, A = self._t(d.Y[tr]), self._t(d.active[tr], torch.bool)
        W = self._t(d.reach_w[tr] if c.WEIGHT_BY_PIXELS else np.ones(len(tr)))
        crit = StageLoss(c)
        quick = type("Q", (c,), dict(FOREST_TREES=c.FOREST_TREES_EVAL))

        def step():
            h, p, _ = ae(); out = crit(h, p, Y, A, W)
            out["loss"] = out["loss"] + c.CODE_L2 * (ae.codes ** 2).mean(); return out

        def ev():
            with torch.no_grad():
                h, p, _ = ae(); rec = crit(h, p, Y, A, W)["rmse"]
            reg = CodeRegionaliser(quick, self.seed).fit(d.X[tr], ae.codes.detach().cpu().numpy())
            H, _, _ = reg.predict(ae.basis, d.X[rv], self.dev, decode_mean_code=c.DECODE_MEAN_CODE)
            Hfull = np.zeros((d.n_seg, len(d.levels))); Hfull[rv] = H
            return val_rmse(d, Hfull, rv), rec

        self._loop(ae, step, ev, list(ae.parameters()))
        reg_p = os.path.join(self.dir, "forest.pkl")
        if os.path.exists(reg_p) and os.path.getmtime(reg_p) >= os.path.getmtime(os.path.join(self.dir, "best.pt")):
            reg = pickle.load(open(reg_p, "rb"))
        else:
            reg = CodeRegionaliser(c, self.seed).fit(d.X[tr], ae.codes.detach().cpu().numpy())
            pickle.dump(reg, open(reg_p, "wb"))
        member = MoRSEMember(ae, reg, c)
        if self.verbose:
            print(f"  [{self.tag} s{self.seed}] best val stage RMSE {self.best['val_rmse']:.5f} at epoch {self.best['epoch']} | "
                  f"{n_params(member)} | {self.train_s:.1f}s", flush=True)
        self.model = member
        return member

    def plot_curves(self, path):
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        h = self.history
        if not h:
            return
        e = [r["epoch"] for r in h]
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        ax.plot(e, [r["train_rmse"] for r in h], label="training reaches (reconstruction)")
        ax.plot(e, [r["val_rmse"] for r in h], label="validation fold (unseen reaches)")
        ax.axvline(self.best["epoch"], color="0.5", lw=0.8, ls="--")
        ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("stage RMSE (m)"); ax.legend(frameon=False, fontsize=6)
        fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


# ------------------------------------------------------------------------------------------------- choices on the validation fold
def cfg(c, **kw):
    return type("Cfg", (c,), kw)


def val_scores(d, H):
    """Stage RMSE (validation reaches, validation period) and depth RMSE on wet pixel-days of the validation fold over the validation
    period. Neither touches zone B or the test period."""
    days = d.days_f["val"]
    st = curve_stats(d, H, d.reaches["val"], days); dp, _ = depth_stats(d, H, d.dom["val"], days)
    return st, dp


def select_rank(c, d, out_dir):
    """Number J of basis curves: one member per option, criterion = stage RMSE / smallest + depth RMSE / smallest on the validation fold;
    the simplest option (SELECTION is ordered from simple to complex) within SELECTION_TOL of the best is kept."""
    rows = []
    for name, kw in c.SELECTION.items():
        cc = cfg(c, **kw); d.c = cc
        tr = Trainer(cc, d, "sel_" + name.replace(" ", "_"), c.SELECTION_SEED, out_dir=os.path.join(out_dir, "checkpoints"), verbose=False)
        H, S, P = predict_curves([tr.fit()], d.X, c.DEVICE)
        st, dp = val_scores(d, H)
        rows.append(dict(config=name, stage_rmse_m=st["stage_rmse_m"], depth_rmse_wet_m=dp["depth_rmse_wet_m"]))
        print(f"  {name}: validation stage RMSE {st['stage_rmse_m']:.5f} m, depth RMSE {dp['depth_rmse_wet_m']:.4f} m", flush=True)
    d.c = c
    df = pd.DataFrame(rows)
    df["criterion"] = df.stage_rmse_m / df.stage_rmse_m.min() + df.depth_rmse_wet_m / df.depth_rmse_wet_m.min()
    df.to_csv(os.path.join(out_dir, "rank_selection_validation_fold.csv"), index=False)
    best = df[df.criterion <= df.criterion.min() * (1 + c.SELECTION_TOL)].iloc[0]["config"]
    return best, c.SELECTION[best]


def build_blend(c, d, members, out_dir):
    """MoRSE predictor: ensemble of structured members + boosted expert, with the weight w chosen on the validation fold
    (criterion: stage RMSE / stage RMSE at w = 1 + depth RMSE / depth RMSE at w = 1; the largest w within SELECTION_TOL of the best)."""
    if not c.BLEND_EXPERT:
        return MoRSEBlend(members, None, 1.0)
    ex = BoostingExpert(c).fit(d)
    Hm, Sm, Pm = predict_curves(members, d.X, c.DEVICE); He = ex.predict(d.X); rows = []
    for w in c.BLEND_WEIGHTS:
        st, dp = val_scores(d, w * Hm + (1 - w) * He)
        rows.append(dict(w=w, stage_rmse_m=st["stage_rmse_m"], depth_rmse_wet_m=dp["depth_rmse_wet_m"]))
    ref = [r for r in rows if r["w"] == 1.0][0]
    for r in rows:
        r["criterion"] = r["stage_rmse_m"] / ref["stage_rmse_m"] + r["depth_rmse_wet_m"] / ref["depth_rmse_wet_m"]
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "blend_weight_validation_fold.csv"), index=False)
    cmin = min(r["criterion"] for r in rows)
    best = max((r for r in rows if r["criterion"] <= cmin * (1 + c.SELECTION_TOL)), key=lambda r: r["w"])
    return MoRSEBlend(members, ex, best["w"])
