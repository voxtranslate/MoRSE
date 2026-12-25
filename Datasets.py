"""
StageDataset of MoRSE (real DjadoFlood-30m data only).

It provides, for the 482 drainage reaches:
  * terrain descriptors computed from DEM products and HAND only (hypsometry, slopes, channel length and slope, drainage area from
    priority-flood routing, mean soil and runoff layers, conveyance / flooded volume / flooded area at five heights, Manning trigger proxy);
  * the stage-discharge curve H_r(tau_k) on a grid of discharges tau_k built from the TRAINING days (value on the last training day with
    q <= tau_k; H_r is strictly monotone in q), the daily stages of every period, the GLUE 5-95 % discharge band;
  * the spatial folds (3 km blocks, a reach belongs to the fold that holds most of its floodplain pixels) and the pixel sets used to
    score depths (floodplain pixels with HAND <= HAND_EVAL_MAX);
  * the provided design-flood depth rasters T10 and T100, the built-up mask and the georeferencing for GeoTIFF outputs.
"""
import glob
import json
import os
import zipfile

import numpy as np
import pandas as pd

from Utils import drainage_area_km2

MARKER = os.path.join("jeux_entrainement", "variables_terrain_normalisees_30m.npz")                 # part 1
SERIES = os.path.join("sorties", "2_hydrologie", "debits_journaliers_Djadombe_1985_2026.csv")    # part 2


def find_root(c):
    if c.DATA_ROOT and os.path.exists(os.path.join(c.DATA_ROOT, MARKER)):
        return c.DATA_ROOT
    for r in c.SEARCH_ROOTS:
        hits = glob.glob(os.path.join(r, "**", MARKER), recursive=True)
        if hits:
            return os.path.dirname(os.path.dirname(hits[0]))
    for r in c.SEARCH_ROOTS:
        zips = sorted(glob.glob(os.path.join(r, "**", c.DATASET_ZIP), recursive=True))
        if zips:
            dest = os.path.join(c.OUT_DIR, "dataset")
            if not glob.glob(os.path.join(dest, "**", MARKER), recursive=True) or not glob.glob(os.path.join(dest, "**", SERIES), recursive=True):
                os.makedirs(dest, exist_ok=True)
                for zp in zips:                                           # one zip, or its two parts, into the same folder
                    with zipfile.ZipFile(zp) as z:
                        z.extractall(dest)
            hits = glob.glob(os.path.join(dest, "**", MARKER), recursive=True)
            if not hits or not glob.glob(os.path.join(dest, "**", SERIES), recursive=True):
                raise FileNotFoundError("DjadoFlood-30m is incomplete: both DjadoFlood-30m_part1.zip and DjadoFlood-30m_part2.zip are needed")
            return os.path.dirname(os.path.dirname(hits[0]))
    raise FileNotFoundError("DjadoFlood-30m not found: put DjadoFlood-30m_part1.zip and DjadoFlood-30m_part2.zip (or the extracted folder) "
                            "next to the code, or set Config.DATA_ROOT")


def spatial_folds_full_grid(H, W, block, n, seed):
    rr, cc = np.mgrid[0:H, 0:W]
    b = (rr.ravel() // block) * 1000 + (cc.ravel() // block)
    ub = np.unique(b); rng = np.random.default_rng(seed); rng.shuffle(ub)
    pli = {k: i % n for i, k in enumerate(ub)}
    return np.array([pli[k] for k in b]).reshape(H, W)


class StageDataset:
    def __init__(self, c, test_fold=None, val_fold=None):
        self.c = c
        self.root = find_root(c); R = self.root; P1 = os.path.join(R, "sorties", "1_pretraitement")
        print(f"data root: {R}", flush=True)
        hyd = pd.read_csv(os.path.join(R, "sorties", "2_hydrologie", "debits_journaliers_Djadombe_1985_2026.csv"), index_col=0, parse_dates=True)
        jf = pd.to_datetime(pd.read_csv(os.path.join(P1, "fim_jours.csv")).iloc[:, 0])
        assert len(jf) == len(hyd) and (jf.values == hyd.index.values).all(), "HAND-FIM days and discharge days differ"
        self.dates = pd.DatetimeIndex(jf); self.N = len(self.dates)
        self.q = hyd.q_mm_j.values.astype("float64"); self.q05 = hyd.q05_mm_j.values.astype("float64"); self.q95 = hyd.q95_mm_j.values.astype("float64")
        cut = lambda s: int(self.dates.searchsorted(pd.Timestamp(s), side="right"))      # pandas-native: safe with every numpy/pandas version
        i_spin, i_tr, i_va = cut(c.SPINUP_END), cut(c.TRAIN_END), cut(c.VAL_END)
        self.days_f = {"train": np.arange(i_spin, i_tr), "val": np.arange(i_tr, i_va), "test": np.arange(i_va, self.N)}
        z = np.load(os.path.join(R, MARKER))
        self.Xs = z["X"]; self.noms = [str(n) for n in z["noms"]]
        self.H, self.W, self.Fs = self.Xs.shape; self.Xs_flat = self.Xs.reshape(-1, self.Fs)
        norm = json.load(open(os.path.join(P1, "normalisation_statique.json")))
        self.norm_mean = np.array(norm["moyenne"], "float64"); self.norm_sd = np.array(norm["ecart_type"], "float64")
        self.HSEG = np.load(os.path.join(P1, "fim_hauteur_troncons_jour.npy")).astype("float32")
        HAND = np.load(os.path.join(P1, "fim_hand.npy")); PSEG = np.load(os.path.join(P1, "fim_troncon_pixel.npy"))
        RIV = np.load(os.path.join(P1, "fim_lit_mineur.npy")).astype(bool); valide = np.load(os.path.join(P1, "masque_valide.npy")).astype(bool)
        # the provided design-flood rasters hold stage - HAND (negative above the water surface): depth = max(0, value)
        self.T10 = np.maximum(np.nan_to_num(np.load(os.path.join(P1, "fim_profondeur_T10.npy"))), 0).ravel()
        self.T100 = np.maximum(np.nan_to_num(np.load(os.path.join(P1, "fim_profondeur_T100.npy"))), 0).ravel()
        self.HAND_raw, self.PSEG, self.RIV, self.valide = HAND, PSEG, RIV, valide
        self.OKF = np.isfinite(HAND) & (PSEG >= 0) & ~RIV & valide
        self.PS0 = np.where(self.OKF, PSEG, 0).ravel(); self.HAND0 = np.nan_to_num(HAND, nan=999.0).ravel()
        self.n_seg = self.HSEG.shape[1]
        self.dem30 = self.dem()
        self.A_km2 = drainage_area_km2(np.nan_to_num(self.dem30, nan=np.nanmax(self.dem30)))
        self.built = (self.layer("occ_bati") > 0.5)
        self.pli = spatial_folds_full_grid(self.H, self.W, c.BLOCK_PX, c.N_FOLDS, c.SPLIT_SEED).ravel()
        self.okf_idx = np.where(self.OKF.ravel())[0]
        self._grid()
        self.tables = self.reach_tables(self.HAND0)
        self.set_folds(c.TEST_FOLD if test_fold is None else test_fold, c.VAL_FOLD if val_fold is None else val_fold)

    # ------------------------------------------------------------------------------------------------------------- discharge grid, curves
    def _grid(self):
        c = self.c; qtr = self.q[self.days_f["train"]]
        lv = np.unique(np.quantile(qtr, np.linspace(c.Q_GRID_FROM_QUANTILE, 1.0, c.N_LEVELS)))
        ext = np.exp(np.linspace(np.log(lv[-1]), np.log(c.EXTRAP_FACTOR * lv[-1]), c.N_EXTRAP + 1))[1:]
        self.levels = np.r_[lv, ext]; self.K = len(self.levels); self.K_in = len(lv)       # in-range levels carry training targets
        dtr = self.days_f["train"]; o = np.argsort(self.q[dtr], kind="stable"); qs = self.q[dtr][o]
        Hs = np.maximum.accumulate(self.HSEG[dtr][o], axis=0)
        idx = np.searchsorted(qs, lv, side="right") - 1
        self.Y = np.where(idx[None, :] >= 0, Hs[np.maximum(idx, 0)].T, 0.0).astype("float32")       # (n_seg, K_in), training days only
        print(f"discharge grid: {self.K_in} in-range levels {lv[0]:.3f}-{lv[-1]:.3f} mm/d + {self.K - self.K_in} extrapolation levels up to "
              f"{self.levels[-1]:.3f} mm/d", flush=True)

    def stage_at(self, curves, q):
        """Stage of every reach (rows of curves, on self.levels) at the discharges q (piecewise linear, 0 below the grid) -> (len(q), n)."""
        lv = self.levels; q = np.asarray(q, "float64")
        i = np.clip(np.searchsorted(lv, q, side="right") - 1, 0, len(lv) - 2)
        w = np.clip((q - lv[i]) / (lv[i + 1] - lv[i]), 0, 1)
        out = (1 - w)[:, None] * curves[:, i].T + w[:, None] * curves[:, i + 1].T
        out[q < lv[0]] = 0.0
        return out

    # ------------------------------------------------------------------------------------------------------------- folds
    def set_folds(self, test_fold, val_fold):
        c = self.c; self.test_fold, self.val_fold = int(test_fold), int(val_fold)
        okf = self.okf_idx; fold = self.pli[okf]; seg = self.PS0[okf]
        cnt = np.zeros((self.n_seg, c.N_FOLDS)); np.add.at(cnt, (seg, fold), 1)
        has = cnt.sum(1) > 0
        self.reach_fold = np.where(has, cnt.argmax(1), -1)
        train_r = has & ~np.isin(self.reach_fold, [self.test_fold, self.val_fold])
        if c.REACH_SPLIT == "strict":
            train_r &= cnt[:, self.test_fold] == 0
        self.reaches = {"train": np.where(train_r)[0], "val": np.where(has & (self.reach_fold == self.val_fold))[0],
                        "test": np.where(has & (self.reach_fold == self.test_fold))[0]}
        self.reaches["seen"] = np.where(has & (self.reach_fold != self.test_fold))[0]
        self.pix = {"train": okf[~np.isin(fold, [self.test_fold, self.val_fold])], "val": okf[fold == self.val_fold],
                    "test": okf[fold == self.test_fold], "seen": okf[fold != self.test_fold]}
        self.dom = {k: v[self.HAND0[v] <= c.HAND_EVAL_MAX] for k, v in self.pix.items()}
        self.zoneB = self.pli == self.test_fold
        D = self.tables["D"]; tr = self.reaches["train"]
        self.x_mean = D[tr].mean(0); self.x_sd = D[tr].std(0) + 1e-9
        self.X = ((D - self.x_mean) / self.x_sd).astype("float32")
        self.active = (self.Y.max(1) > c.STAGE_FLOOR)
        npx = np.bincount(self.PS0[okf[self.HAND0[okf] <= 2.0]], minlength=self.n_seg)
        self.reach_w = (1.0 + np.log1p(npx)).astype("float32")
        print(f"folds: test {self.test_fold} val {self.val_fold} | reaches train {len(tr)} ({int(self.active[tr].sum())} active) "
              f"val {len(self.reaches['val'])} ({int(self.active[self.reaches['val']].sum())}) test {len(self.reaches['test'])} "
              f"({int(self.active[self.reaches['test']].sum())}) | depth-domain pixels val {len(self.dom['val'])} test {len(self.dom['test'])}", flush=True)
        return self

    # ------------------------------------------------------------------------------------------------------------- reach descriptors (DEM only)
    def layer(self, nm):
        j = self.noms.index(nm)
        return self.Xs_flat[:, j].astype("float64") * self.norm_sd[j] + self.norm_mean[j]

    def reach_tables(self, hand_flat):
        c = self.c; n = self.n_seg
        ok = (self.valide.ravel() & (hand_flat < 900) & (self.PSEG.ravel() >= 0))
        seg = self.PSEG.ravel()[ok]; h = hand_flat[ok]; riv = self.RIV.ravel()[ok]
        z = self.dem30.ravel()[ok]; A = self.A_km2.ravel()[ok]
        cnt = lambda m: np.bincount(seg[m], minlength=n).astype("float64")
        mean = lambda v, m: np.bincount(seg[m], weights=v[m], minlength=n) / np.maximum(cnt(m), 1)
        nch = cnt(riv)
        zmax = np.full(n, -np.inf); zmin = np.full(n, np.inf); amax = np.zeros(n)
        np.maximum.at(zmax, seg[riv], z[riv]); np.minimum.at(zmin, seg[riv], z[riv]); np.maximum.at(amax, seg[riv], A[riv])
        L = np.maximum(nch, 1) * 30.0 * c.SINUOSITY
        S = np.where(np.isfinite(zmax - zmin), (zmax - zmin) / L, 0.0); logS = np.log(np.clip(S, 1e-4, None))
        logA = np.log(np.maximum(amax, 0.01))
        grid = np.asarray(c.TABLE_HEIGHTS, "float64"); lgrid = np.log(grid)
        lgK = np.zeros((n, len(grid))); lgV = np.zeros((n, len(grid))); lgB = np.zeros((n, len(grid)))
        for i, hk in enumerate(grid):
            m = h < hk
            V = np.bincount(seg[m], weights=(hk - h[m]) * 900.0, minlength=n); B = cnt(m) * 900.0
            K = (V / L) * (V / np.maximum(B, 1.0)) ** (2.0 / 3.0)
            lgK[:, i], lgV[:, i], lgB[:, i] = np.log1p(K), np.log1p(V), np.log1p(B)
        def interp(tab, hk):
            x = np.log(hk); i = int(np.clip(np.searchsorted(lgrid, x) - 1, 0, len(lgrid) - 2)); w = (x - lgrid[i]) / (lgrid[i + 1] - lgrid[i])
            return (1 - w) * tab[:, i] + w * tab[:, i + 1]
        pente = self.layer("pente")[ok]
        F, names = [], []
        for hk in c.REACH_HEIGHTS:
            F.append(np.log1p(cnt(h <= hk))); names.append(f"land with HAND<={hk:g} m (log count)")
        for hk in (1.0, 3.0):
            F.append(mean(pente, h <= hk)); names.append(f"mean slope where HAND<={hk:g} m (deg)")
        F.append(np.log1p(nch)); names.append("channel length (log cells)")
        F.append(logS); names.append("channel slope (log m/m)")
        F.append(logA); names.append("drainage area (log km2)")
        F.append(np.log1p(cnt(np.ones_like(seg, bool)))); names.append("reach size (log pixels)")
        for nm in ("ruiss_T10", "cn2", "qp10_voisin", "ksat", "twi"):
            F.append(mean(self.layer(nm)[ok], np.ones_like(seg, bool))); names.append(f"mean {nm}")
        for hk in (0.05, 0.15, 0.5, 1.0, 2.0):
            for tab, lab in ((lgK, "conveyance"), (lgV, "flooded volume"), (lgB, "flooded area")):
                F.append(interp(tab, hk)); names.append(f"log {lab} at {hk:g} m")
        F.append(interp(lgK, c.PROF_MIN) + 0.5 * logS - logA); names.append("Manning trigger proxy at 0.15 m")
        return dict(D=np.nan_to_num(np.column_stack(F)).astype("float64"), D_names=names)

    # ------------------------------------------------------------------------------------------------------------- DEM, georeferencing
    def dem(self):
        import tifffile
        with tifffile.TiffFile(os.path.join(self.root, "geotiff", "altitude_m.tif")) as tf:
            a = tf.pages[0].asarray().astype("float64"); nod = tf.pages[0].tags.get("GDAL_NODATA")
        a[~np.isfinite(a)] = np.nan
        if nod is not None:
            a[a == float(str(nod.value).strip("\x00"))] = np.nan
        return a

    def geotiff_tags(self):
        import tifffile
        with tifffile.TiffFile(os.path.join(self.root, "geotiff", "altitude_m.tif")) as tf:
            p = tf.pages[0]; ex = []
            for code in (33550, 33922, 34735, 34736, 34737):
                t = p.tags.get(code)
                if t is not None:
                    ex.append((code, t.dtype, t.count, t.value, True))
            return ex
