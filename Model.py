"""
MoRSE - Monotone low-Rank Stage Emulator.

Two parts, fitted in sequence on the training reaches only:

 1. StageBasis + StageAutoencoder (neural, learned end to end on the training curves)
        H_r(q) = p_r * sum_j w_rj * B_j( max(0, q - q0_r) )
    B_j are J shared monotone basis curves of the EXCESS discharge above a reach-specific onset q0_r; each reach is summarised by a code
    c_r = (raw w_r1..w_rJ, raw q0_r, raw p_r) of J + 2 numbers (w = softplus, q0 = q_floor + softplus, p = sigmoid). The onset separates
    'when the reach starts to rise' from 'how it rises' (measured onsets span 1.37-5.87 mm/d), the excess-discharge form mirrors the
    power law H = a (q - q0)^b that fits the archive (median R2 0.986), and non-negative mixing of non-decreasing curves keeps every
    decoded curve monotone in q. Above the largest training discharge each decoded curve continues along its own chord over the last
    eight in-range grid levels (linear in q), up to the upper end of the T100 discharge band.

 2. CodeRegionaliser: a random forest maps the terrain descriptors of a reach to its code. Every tree's code is DECODED and the curves are
    averaged: the prediction is a mixture of monotone curves (hence monotone), and the spread of the decoded tree curves is a local measure
    of disagreement that normalises the conformal scores.

 3. BoostingExpert and MoRSEBlend: a gradient-boosted expert, made monotone, is blended with the ensemble of structured members with a
    weight w chosen on the validation fold; the blend of two monotone curves is monotone.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class StageBasis(nn.Module):
    """J monotone basis curves of the excess discharge and the decoder code -> curve on the discharge grid."""
    def __init__(self, levels, k_in, rank=3, shift=True, gate=True, n_basis=128, onset_init=1.8, y_scale=0.05):
        super().__init__()
        lv = torch.as_tensor(levels, dtype=torch.float32); self.register_buffer("levels", lv)
        self.rank, self.shift, self.gate, self.k_in = rank, shift, gate, k_in
        self.q_floor = float(lv[0]); self.G = n_basis; self.de = float(lv[k_in - 1] - lv[0]) / (n_basis - 1)
        self.theta = nn.Parameter(torch.randn(rank, n_basis - 1) * 0.5 - 2.0)
        self.y_scale = y_scale
        self.onset_bias = float(np.log(np.expm1(max(onset_init - self.q_floor, 1e-3))))
        self.code_dim = rank + 2

    def basis(self):
        inc = F.softplus(self.theta)
        return torch.cat([inc[:, :1] * 0.0, torch.cumsum(inc, 1)], 1) * self.y_scale / self.G * 8      # (J, G), B_j(0) = 0

    def params(self, code):
        w = F.softplus(code[:, :self.rank])
        q0 = self.q_floor + (F.softplus(code[:, self.rank] + self.onset_bias) if self.shift else 0.0 * code[:, self.rank])
        p = torch.sigmoid(code[:, self.rank + 1]) if self.gate else torch.ones(len(code), device=code.device)
        return w, q0, p

    def _raw(self, w, q0, q):
        e = (q[None, :] - q0[:, None]).clamp_min(0.0); u = e / self.de; B = self.basis()
        i0 = u.floor().clamp(max=self.G - 2).long(); fr = (u - i0.float()).clamp(max=1.0)
        b0 = B[:, i0]; b1 = B[:, i0 + 1]
        return torch.einsum("nj,jnk->nk", w, b0 + (b1 - b0) * fr[None])

    def decode(self, code, q=None):
        """Curve on the discharges q (default: the grid). Inside the training range the basis is used; above the largest training
        discharge tau_K each curve continues along ITS OWN chord over the last eight in-range levels (linear in q, slope >= 0), so that
        the continuation is continuous, monotone and set by the part of the curve that the data constrain, not by the last segment of a
        basis curve, which no reach with a late onset ever reaches."""
        w, q0, p = self.params(code); q = self.levels if q is None else q
        lv = self.levels; tK = lv[self.k_in - 1]; tA = lv[self.k_in - 9]
        stage = self._raw(w, q0, q.clamp(max=float(tK)))
        ends = self._raw(w, q0, torch.stack([tA, tK]))
        slope = ((ends[:, 1] - ends[:, 0]) / (tK - tA)).clamp_min(0.0)
        stage = stage + slope[:, None] * (q - tK).clamp_min(0.0)[None, :]
        return p[:, None] * stage, p, stage


class StageAutoencoder(nn.Module):
    """Basis + one free code per training reach (the 'encoder' of the training curves is the code table itself)."""
    def __init__(self, n_reach, levels, k_in, rank=3, shift=True, gate=True):
        super().__init__()
        self.basis = StageBasis(levels, k_in, rank, shift, gate)
        code = torch.zeros(n_reach, self.basis.code_dim); code[:, :rank] = -1.0; code[:, rank + 1] = 2.0
        self.codes = nn.Parameter(code)

    def forward(self, idx=None):
        c = self.codes if idx is None else self.codes[idx]
        return self.basis.decode(c)


class CodeRegionaliser:
    """Forest: descriptors -> code; prediction = mean (and spread) of the curves decoded from every tree's code."""
    def __init__(self, c, seed=0):
        self.seed = seed                                                   # the config class itself is not kept (the forest is pickled)
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
        Cls = ExtraTreesRegressor if c.REGIONALISER == "extratrees" else RandomForestRegressor
        self.forest = Cls(c.FOREST_TREES, min_samples_leaf=c.FOREST_MIN_LEAF, max_features=c.FOREST_MAX_FEATURES, n_jobs=-1, random_state=seed)

    def fit(self, X, codes, weight=None):
        self.forest.fit(X, codes, sample_weight=weight); return self

    @torch.no_grad()
    def predict(self, basis, X, device="cpu", decode_mean_code=False, chunk=50):
        if decode_mean_code:
            h, p, _ = basis.decode(torch.as_tensor(self.forest.predict(X), dtype=torch.float32, device=device))
            h = h.cpu().numpy(); return h, np.zeros_like(h), p.cpu().numpy()
        codes = np.stack([t.predict(X) for t in self.forest.estimators_]).astype("float32")      # (M, n, J+2)
        M, n, D = codes.shape; s1 = s2 = sp = 0.0
        for i in range(0, M, chunk):                                         # trees decoded in batches
            c = torch.as_tensor(codes[i:i + chunk].reshape(-1, D), device=device)
            h, p, _ = basis.decode(c)
            h = h.cpu().numpy().astype("float64").reshape(-1, n, h.shape[1]); p = p.cpu().numpy().reshape(-1, n)
            s1 = s1 + h.sum(0); s2 = s2 + (h ** 2).sum(0); sp = sp + p.sum(0)
        m = s1 / M
        return m, np.sqrt(np.maximum(s2 / M - m ** 2, 0)), sp / M

    def n_nodes(self):
        return int(sum(t.tree_.node_count for t in self.forest.estimators_))


class MoRSEMember:
    """One ensemble member: a fitted autoencoder basis and its code regionaliser."""
    def __init__(self, ae, reg, c):
        self.ae, self.reg, self.c = ae, reg, c

    def predict(self, X, device="cpu"):
        return self.reg.predict(self.ae.basis, X, device, decode_mean_code=self.c.DECODE_MEAN_CODE)

    def n_params(self):
        return dict(basis_params=int(self.ae.basis.theta.numel()), code_dim=self.ae.basis.code_dim, forest_nodes=self.reg.n_nodes())


class BoostingExpert:
    """Direct gradient-boosted regression of the stage on (descriptors, log runoff), made monotone along the grid by a running maximum.
    It is the second expert of MoRSE: its errors are weakly correlated with those of the structured low-rank expert (it fits every grid
    level directly instead of a few codes), so a convex combination of the two monotone curves is monotone and less biased at both ends
    of the stage range (shallow reaches over-predicted, deep reaches under-predicted by the forest of codes)."""
    def __init__(self, c, seed=0):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.m = HistGradientBoostingRegressor(max_iter=c.GBM_ITERS, learning_rate=0.05, random_state=seed)

    @staticmethod
    def _feat(X, lq):
        return np.hstack([np.repeat(X, len(lq), 0), np.tile(lq, len(X))[:, None]])

    def fit(self, d):
        tr = d.reaches["train"]; k = d.K_in; self.lq = np.log(d.levels)
        self.m.fit(self._feat(d.X[tr], self.lq[:k]), d.Y[tr].ravel()); return self

    def predict(self, X):
        h = self.m.predict(self._feat(X, self.lq)).reshape(len(X), -1)
        return np.maximum.accumulate(np.maximum(h, 0.0), 1)


class MoRSEBlend:
    """MoRSE prediction: w * (ensemble of structured members) + (1 - w) * boosting expert, with w chosen on the validation fold.
    The spread used by the conformal step is the spread of the structured part, scaled by w."""
    def __init__(self, members, expert, w):
        self.members, self.expert, self.w = members, expert, float(w)

    def predict(self, X, device="cpu"):
        H, S, P = predict_curves(self.members, X, device)
        if self.expert is None or self.w >= 1.0:
            return H, S, P
        return self.w * H + (1 - self.w) * self.expert.predict(X), self.w * S, P


def n_params(m):
    if isinstance(m, MoRSEBlend):
        out = dict(n_params(m.members[0])); out["blend_weight"] = m.w
        out["expert_leaves"] = int(sum(t.get_n_leaf_nodes() for it in m.expert.m._predictors for t in it)) if m.expert else 0
        return out
    return m.n_params()


@torch.no_grad()
def predict_curves(models, X, device):
    """Ensemble curves on all levels: mean, spread (law of total variance: within-member tree spread + between members) and activity
    probability -> numpy arrays (n_reach, K)."""
    if len(models) == 1 and isinstance(models[0], MoRSEBlend):
        return models[0].predict(X, device)
    H, V, P = [], [], []
    for m in models:
        h, s, p = m.predict(X, device)
        H.append(h); V.append(np.asarray(s) ** 2); P.append(p)
    H = np.stack(H)
    return H.mean(0), np.sqrt(H.var(0) + np.mean(V, 0)), np.mean(P, 0)
