"""
Inferencer of MoRSE: everything the article needs, from the ensemble of trained networks.

  * stage-discharge curves of every reach (ensemble mean, spread, activity probability) and daily stages on the test period;
  * reach-level, locally normalised split-conformal bands calibrated on the validation fold, propagated through the monotone depth decoder;
  * exact pixel-day depth scores on the held-out zone B (RMSE, MAE on wet pixel-days, depth-class agreement, CSI at 5 and 15 cm,
    interval coverage and width), coverage-versus-nominal curve;
  * return-period discharges (Gumbel, bootstrap and GLUE band), depth atlases T2-T100 with 5-95 % bands, validation of the T10 and T100
    atlases against the provided HAND-FIM rasters, dominant uncertainty source per pixel, built-up exposure by depth class;
  * figures, CSV tables and GeoTIFF maps.
"""
import json
import os
import time

import numpy as np
import pandas as pd

from Model import n_params, predict_curves
from Utils import save_map

# ------------------------------------------------------------------------------------------------------------- shared scoring functions


def curve_stats(d, curves, rows, days):
    """Daily stage scores of the reaches `rows` over `days` (curves on d.levels)."""
    hp = d.stage_at(curves[rows], d.q[days]); ht = d.HSEG[days][:, rows].astype("float64")
    act = ht.max(0) > 0.02
    err = hp - ht
    out = dict(stage_rmse_m=float(np.sqrt((err ** 2).mean())),
               stage_mae_active_m=float(np.abs(err[:, act]).mean()) if act.any() else np.nan,
               stage_nse=float(1 - (err ** 2).sum() / max(((ht - ht.mean()) ** 2).sum(), 1e-12)),
               peak_mae_m=float(np.abs(hp.max(0) - ht.max(0)).mean()),
               peak_bias_m=float((hp.max(0) - ht.max(0)).mean()),
               n_reaches=int(len(rows)), n_active=int(act.sum()))
    return out


def depth_stats(d, curves, pix, days, lo=None, hi=None, chunk=256):
    """Exact pixel-day depth scores over the pixels `pix` (flat indices) and `days`."""
    c = d.c; seg = d.PS0[pix]; hand = d.HAND0[pix].astype("float32")
    edges = np.asarray(c.DEPTH_CLASSES, "float32"); ncl = len(edges) - 1
    acc = dict(se=0.0, n=0, se_w=0.0, ae_w=0.0, n_w=0, tp15=0, fp15=0, fn15=0, tp05=0, fp05=0, fn05=0, cov=0, width=0.0, n_cov=0)
    conf = np.zeros((ncl, ncl), "int64")
    for s in range(0, len(days), chunk):
        dd = days[s:s + chunk]
        ht = d.HSEG[dd][:, seg].astype("float32"); dt = np.maximum(ht - hand, 0)
        hp = d.stage_at(curves, d.q[dd])[:, seg].astype("float32"); dp = np.maximum(hp - hand, 0)
        e = dp - dt; acc["se"] += float((e.astype("float64") ** 2).sum()); acc["n"] += e.size
        wet = (dt > 0) | (dp > 0)
        acc["se_w"] += float((e[wet].astype("float64") ** 2).sum()); acc["ae_w"] += float(np.abs(e[wet]).sum()); acc["n_w"] += int(wet.sum())
        for thr, k in ((0.15, "15"), (0.05, "05")):
            ft, fp_ = dt >= thr, dp >= thr
            acc["tp" + k] += int((ft & fp_).sum()); acc["fp" + k] += int((~ft & fp_).sum()); acc["fn" + k] += int((ft & ~fp_).sum())
        ct = np.clip(np.searchsorted(edges, dt[wet], side="right") - 1, 0, ncl - 1)
        cp = np.clip(np.searchsorted(edges, dp[wet], side="right") - 1, 0, ncl - 1)
        np.add.at(conf, (ct, cp), 1)
        if lo is not None:
            dl = np.maximum(d.stage_at(lo, d.q[dd])[:, seg] - hand, 0); dh = np.maximum(d.stage_at(hi, d.q[dd])[:, seg] - hand, 0)
            w = wet | (dh > 0)
            acc["cov"] += int(((dt >= dl - 1e-6) & (dt <= dh + 1e-6))[w].sum()); acc["width"] += float((dh - dl)[w].sum()); acc["n_cov"] += int(w.sum())
    csi = lambda k: acc["tp" + k] / max(acc["tp" + k] + acc["fp" + k] + acc["fn" + k], 1)
    tot = conf.sum(); po = np.trace(conf) / max(tot, 1); pe = (conf.sum(0) * conf.sum(1)).sum() / max(tot, 1) ** 2
    f1 = []
    for i in range(ncl):
        tp = conf[i, i]; p_ = conf[:, i].sum(); r_ = conf[i, :].sum()
        if r_ > 0:
            f1.append(2 * tp / max(p_ + r_, 1))
    out = dict(depth_rmse_all_m=float(np.sqrt(acc["se"] / max(acc["n"], 1))), depth_rmse_wet_m=float(np.sqrt(acc["se_w"] / max(acc["n_w"], 1))),
               depth_mae_wet_m=float(acc["ae_w"] / max(acc["n_w"], 1)), class_agreement=float(po), class_kappa=float((po - pe) / max(1 - pe, 1e-12)),
               class_macro_f1=float(np.mean(f1)) if f1 else np.nan, csi_015=float(csi("15")), csi_005=float(csi("05")),
               n_wet_pixel_days=int(acc["n_w"]))
    if lo is not None:
        out.update(depth_coverage=float(acc["cov"] / max(acc["n_cov"], 1)), depth_width_m=float(acc["width"] / max(acc["n_cov"], 1)))
    return out, conf


def conformal_band(d, H, S, rows_cal, alpha, eps, normalised=True, mode=None):
    """Reach-level split conformal calibrated on the validation-fold reaches (their training-day curves), propagated monotonically.
    mode 'marginal': scores of the wet daily stages of the calibration reaches over the validation period (coverage of the wet daily
    stages of a new reach); with CONFORMAL_WET_ONLY False, the level-wise scores of their curves;
    mode 'simultaneous': one score per reach, the worst level (coverage of the whole curve of a new reach)."""
    mode = mode or d.c.CONFORMAL_MODE; k = d.K_in
    r = np.abs(d.Y[rows_cal] - H[rows_cal, :k]); den = (S[rows_cal, :k] + eps) if normalised else 1.0
    sc = r / den; n = len(rows_cal)
    if mode == "simultaneous":
        s = sc.max(1); qhat = float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))
    elif getattr(d.c, "CONFORMAL_WET_ONLY", False):
        # marginal, on the unit that is evaluated: wet daily stages of the calibration reaches over the validation period
        # (validation-fold reaches, validation days: disjoint from zone B and from the test period)
        days = d.days_f["val"]; qd = d.q[days]
        ht = d.HSEG[days][:, rows_cal]; hp = d.stage_at(H[rows_cal], qd)
        sp = d.stage_at(S[rows_cal], qd) if normalised else 1.0
        sc_d = np.abs(ht - hp) / ((sp + eps) if normalised else 1.0)
        wet = ht > 1e-3                                                     # reach-days on which the reach is inundated
        flat_s = np.sort(sc_d[wet]); level = min(1.0, (1 - alpha) * (n + 1) / n)
        qhat = float(flat_s[min(int(np.ceil(level * flat_s.size)) - 1, flat_s.size - 1)])
    else:
        flat_s = np.sort(sc.ravel()); level = min(1.0, (1 - alpha) * (n + 1) / n)
        qhat = float(flat_s[min(int(np.ceil(level * flat_s.size)) - 1, flat_s.size - 1)])
    w = qhat * ((S + eps) if normalised else 1.0)
    lo = np.maximum.accumulate(np.maximum(H - w, 0.0), 1); hi = np.maximum.accumulate(H + w, 1)
    return lo, hi, qhat


def curve_coverage(d, lo, hi, rows, days):
    k = d.K_in; yy = d.Y[rows]
    inside = ((yy >= lo[rows, :k] - 1e-6) & (yy <= hi[rows, :k] + 1e-6)).all(1)
    ht = d.HSEG[days][:, rows]; l_ = d.stage_at(lo[rows], d.q[days]); h_ = d.stage_at(hi[rows], d.q[days])
    ok = (ht >= l_ - 1e-6) & (ht <= h_ + 1e-6); wet = ht > 1e-3
    return dict(curve_coverage=float(inside.mean()), daily_stage_coverage=float(ok.mean()),
                wet_stage_coverage=float(ok[wet].mean()) if wet.any() else np.nan,
                mean_band_width_m=float((hi[rows, :k] - lo[rows, :k]).mean()),
                wet_band_width_m=float((h_ - l_)[wet].mean()) if wet.any() else np.nan)


def gumbel_quantiles(amax, T):
    from scipy.stats import gumbel_r
    loc, sc = gumbel_r.fit(amax)
    return np.array([gumbel_r.ppf(1 - 1 / t, loc, sc) for t in T])


def true_curves_all_days(d):
    """Reference stage-discharge curves from ALL days (only for the atlas reference check and figures; never used to fit)."""
    o = np.argsort(d.q, kind="stable"); qs = d.q[o]; Hs = np.maximum.accumulate(d.HSEG[o].astype("float32"), 0)
    idx = np.searchsorted(qs, d.levels, side="right") - 1
    return np.where(idx[None, :] >= 0, Hs[np.maximum(idx, 0)].T, 0.0)


# ------------------------------------------------------------------------------------------------------------- Inferencer


class Inferencer:
    def __init__(self, c, data, models, trainers=None, tag="morse"):
        self.c, self.d, self.models, self.trainers, self.tag = c, data, models, trainers or [], tag
        self.out = os.path.join(c.OUT_DIR, "inference"); self.fig = os.path.join(self.out, "figures"); self.geo = os.path.join(self.out, "geotiff")
        for p in (self.out, self.fig, self.geo):
            os.makedirs(p, exist_ok=True)

    def _plt(self):
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
        return plt

    def run(self):
        c, d = self.c, self.d; t0 = time.time(); R = {}
        H, S, P = predict_curves(self.models, d.X, c.DEVICE); self.H, self.S, self.P = H, S, P
        lo, hi, qhat = conformal_band(d, H, S, d.reaches["val"], c.ALPHA, c.CONF_EPS); self.lo, self.hi = lo, hi
        dte = d.days_f["test"]; rt, rv = d.reaches["test"], d.reaches["val"]
        R["n_params_per_member"] = n_params(self.models[0])
        R["ensemble_members"] = len(getattr(self.models[0], "members", self.models)); R["blend_weight"] = getattr(self.models[0], "w", 1.0)
        R["conformal_qhat"] = qhat
        R["stage_test_zoneB"] = curve_stats(d, H, rt, dte); R["stage_val_fold"] = curve_stats(d, H, rv, dte)
        R["curve_band_test_zoneB"] = curve_coverage(d, lo, hi, rt, dte)
        # activity gate
        act_true = d.Y.max(1) > c.STAGE_FLOOR; pr = P[rt] >= 0.5
        R["activity_gate_test"] = dict(accuracy=float((pr == act_true[rt]).mean()), recall_active=float(pr[act_true[rt]].mean()),
                                       specificity=float((~pr[~act_true[rt]]).mean()) if (~act_true[rt]).any() else np.nan)
        # depth on held-out pixels x test days
        R["depth_test_zoneB"], conf = depth_stats(d, H, d.dom["test"], dte, lo, hi)
        pd.DataFrame(conf, index=[f"true {i}" for i in range(len(conf))], columns=[f"pred {i}" for i in range(len(conf))]).to_csv(
            os.path.join(self.out, "depth_class_confusion_test.csv"))
        # coverage vs nominal (calibration on validation fold, evaluated on zone B)
        cov = []
        for a in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
            l_, h_, q_ = conformal_band(d, H, S, rv, a, c.CONF_EPS, mode="marginal")
            l2, h2, _ = conformal_band(d, H, S, rv, a, c.CONF_EPS, mode="simultaneous")
            l3, h3, _ = conformal_band(d, H, S, rv, a, c.CONF_EPS, normalised=False, mode="marginal")
            cov.append(dict(nominal=1 - a, qhat=q_, **curve_coverage(d, l_, h_, rt, dte),
                            **{k + "_simultaneous": v for k, v in curve_coverage(d, l2, h2, rt, dte).items()},
                            **{k + "_constant": v for k, v in curve_coverage(d, l3, h3, rt, dte).items()}))
        pd.DataFrame(cov).to_csv(os.path.join(self.out, "coverage_vs_nominal.csv"), index=False); R["coverage_vs_nominal"] = cov
        R.update(self.atlases(H, lo, hi))
        R["latency_ms_all_482_reaches"] = self.latency()
        self.reach_table(H, S, P, lo, hi)
        self.figures(H, lo, hi, conf, cov)
        for i, tr in enumerate(self.trainers):
            tr.plot_curves(os.path.join(self.fig, f"training_curves_seed{tr.seed}.png"))
        R["inference_seconds"] = time.time() - t0
        json.dump(R, open(os.path.join(self.out, "results.json"), "w"), indent=2, default=float)
        print(json.dumps({k: R[k] for k in ("stage_test_zoneB", "curve_band_test_zoneB", "depth_test_zoneB", "atlas_vs_reference_zoneB")},
                         indent=1, default=float), flush=True)
        self.R = R
        return R

    # --------------------------------------------------------------------------------------------- atlases
    def atlases(self, H, lo, hi):
        c, d = self.c, self.d; T = list(c.RETURN_PERIODS); yrs = d.dates.year
        full = [y for y in np.unique(yrs) if (yrs == y).sum() >= 360]
        amax = lambda s: np.array([s[yrs == y].max() for y in full])
        qT = gumbel_quantiles(amax(d.q), T)
        rng = np.random.default_rng(0); am = amax(d.q); boot = np.array([gumbel_quantiles(rng.choice(am, len(am)), T) for _ in range(500)])
        q_lo = np.minimum(np.quantile(boot, 0.05, 0), gumbel_quantiles(amax(d.q05), T))
        q_hi = np.maximum(np.quantile(boot, 0.95, 0), gumbel_quantiles(amax(d.q95), T))
        tab = pd.DataFrame(dict(T=T, q_T=qT, q_T_low=q_lo, q_T_high=q_hi, q_T_m3s=qT * 1.4736))
        tab.to_csv(os.path.join(self.out, "return_period_discharges.csv"), index=False)
        Htrue = true_curves_all_days(d); self.Htrue = Htrue
        dom = np.where(d.OKF.ravel() & (d.HAND0 <= 3.0))[0]; seg = d.PS0[dom]; hand = d.HAND0[dom]
        zB = d.zoneB[dom]; built = d.built[dom]
        dep = lambda curves, q: np.maximum(d.stage_at(curves, np.array([q]))[0][seg] - hand, 0)
        res, expo, ref_chk = {}, [], {}
        edges = np.asarray(c.DEPTH_CLASSES)
        for t, q, ql, qh in zip(T, qT, q_lo, q_hi):
            m = dep(H, q); l_curve, h_curve = dep(lo, q), dep(hi, q); l_q, h_q = dep(H, ql), dep(H, qh)
            l_tot, h_tot = dep(lo, ql), dep(hi, qh)
            w_curve, w_q = h_curve - l_curve, h_q - l_q
            unc = np.maximum(w_curve, w_q) > 0                                  # pixels whose depth is uncertain at all
            dom_src = np.where(unc & (w_curve >= w_q), 1, np.where(unc, 2, 0))  # 1 curve, 2 discharge, 0 no uncertainty
            for nm, arr in (("depth", m), ("depth_low", l_tot), ("depth_high", h_tot)):
                full_ = np.full(d.H * d.W, np.nan, "float32"); full_[dom] = arr
                save_map(os.path.join(self.geo, f"atlas_T{t}_{nm}.tif"), full_.reshape(d.H, d.W), d.geotiff_tags())
            full_ = np.zeros(d.H * d.W, "uint8"); full_[dom] = dom_src
            save_map(os.path.join(self.geo, f"atlas_T{t}_dominant_uncertainty.tif"), full_.reshape(d.H, d.W), d.geotiff_tags())
            self.__dict__.setdefault("atl", {})[t] = dict(m=m, lo=l_tot, hi=h_tot, src=dom_src, w_curve=w_curve, w_q=w_q)
            for i in range(len(edges) - 1):
                if edges[i] <= 0:
                    continue
                sel = lambda a: ((a >= edges[i]) & (a < edges[i + 1]) & built).sum() * 0.09     # ha
                expo.append(dict(T=t, depth_class=f"{edges[i]:g}-{edges[i + 1]:g} m" if edges[i + 1] < 1e8 else f">{edges[i]:g} m",
                                 built_ha=sel(m), built_ha_low=sel(l_tot), built_ha_high=sel(h_tot)))
            res[f"T{t}"] = dict(flooded_015_ha=float((m >= 0.15).sum() * 0.09), flooded_015_ha_low=float((l_tot >= 0.15).sum() * 0.09),
                                flooded_015_ha_high=float((h_tot >= 0.15).sum() * 0.09),
                                share_px_curve_dominant=float((dom_src == 1).sum() / max((dom_src > 0).sum(), 1)),
                                share_flooded_px_curve_dominant=float(((dom_src == 1) & (m > 0)).sum() / max(((dom_src > 0) & (m > 0)).sum(), 1)))
            if t in (10, 100):
                ref = (d.T10 if t == 10 else d.T100)[dom]
                oracle = dep(Htrue, q)
                ref_chk[f"T{t}_oracle_vs_provided_all_px"] = dict(rmse_m=float(np.sqrt(((oracle - ref) ** 2).mean())),
                                                                   csi_015=float(((oracle >= .15) & (ref >= .15)).sum() / max(((oracle >= .15) | (ref >= .15)).sum(), 1)))
                for nm, sel in (("zoneB", zB), ("all", np.ones_like(zB))):
                    e = m[sel] - ref[sel]; wet = (m[sel] > 0) | (ref[sel] > 0)
                    ft, fp_ = ref[sel] >= 0.15, m[sel] >= 0.15
                    ref_chk[f"T{t}_{nm}"] = dict(rmse_wet_m=float(np.sqrt((e[wet] ** 2).mean())), mae_wet_m=float(np.abs(e[wet]).mean()),
                                                 csi_015=float((ft & fp_).sum() / max((ft | fp_).sum(), 1)),
                                                 area_015_pred_ha=float(fp_.sum() * .09), area_015_ref_ha=float(ft.sum() * .09),
                                                 band_coverage_wet=float(((ref[sel] >= l_tot[sel] - 1e-6) & (ref[sel] <= h_tot[sel] + 1e-6))[wet].mean()))
        pd.DataFrame(expo).to_csv(os.path.join(self.out, "exposure_builtup_by_depth_class.csv"), index=False)
        self.qT, self.atl_dom = dict(zip(T, qT)), dom
        return dict(return_periods=tab.to_dict("records"), atlas=res, atlas_vs_reference_zoneB={k: v for k, v in ref_chk.items() if "zoneB" in k},
                    atlas_vs_reference=ref_chk, exposure=expo)

    def latency(self):
        t0 = time.time()
        for _ in range(3):
            predict_curves(self.models, self.d.X, self.c.DEVICE)
        return (time.time() - t0) / 3 * 1000

    def reach_table(self, H, S, P, lo, hi):
        d = self.d; dte = d.days_f["test"]
        hp = d.stage_at(H, d.q[dte]); ht = d.HSEG[dte].astype("float64")
        df = pd.DataFrame(dict(reach=np.arange(d.n_seg), fold=d.reach_fold, p_active=P, train_curve_max_m=d.Y.max(1),
                               pred_curve_max_in_range_m=H[:, :d.K_in].max(1), test_peak_true_m=ht.max(0), test_peak_pred_m=hp.max(0),
                               band_width_mean_m=(hi - lo)[:, :d.K_in].mean(1), stage_rmse_test_m=np.sqrt(((hp - ht) ** 2).mean(0))))
        df["split"] = np.select([np.isin(df.reach, d.reaches["train"]), np.isin(df.reach, d.reaches["val"]), np.isin(df.reach, d.reaches["test"])],
                                ["train", "val", "test"], "none")
        df.to_csv(os.path.join(self.out, "reach_table.csv"), index=False)

    # --------------------------------------------------------------------------------------------- figures
    def figures(self, H, lo, hi, conf, cov):
        plt = self._plt(); d, c = self.d, self.c; dte = d.days_f["test"]; rt = d.reaches["test"]
        # 1 stage curves of the six deepest zone-B reaches
        top = rt[np.argsort(-self.Htrue[rt, :d.K_in].max(1))[:6]]
        fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=True)
        for ax, r in zip(axs.ravel(), top):
            ax.fill_between(d.levels, lo[r], hi[r], color="#9ecae1", alpha=0.6, lw=0, label="90 % conformal band")
            ax.plot(d.levels[:d.K_in], d.Y[r], color="0.2", lw=1.2, label="reference (training days)")
            ax.scatter(d.q[dte], d.HSEG[dte][:, r], s=2, color="#d95f02", alpha=0.5, label="test days")
            ax.plot(d.levels, H[r], color="#08519c", lw=1.2, label="MoRSE")
            ax.set_title(f"reach {r}", loc="left")
        for ax in axs[1]:
            ax.set_xlabel("discharge (mm/d)")
        for ax in axs[:, 0]:
            ax.set_ylabel("stage above channel (m)")
        axs[0, 0].legend(frameon=False, fontsize=6, loc="upper left")
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "stage_curves_zoneB.png"), dpi=300); plt.close(fig)
        # 2 peak test stage, predicted vs true
        hp = d.stage_at(H, d.q[dte]); ht = d.HSEG[dte]
        fig, ax = plt.subplots(figsize=(3.4, 3.2))
        for rows, col, lab in ((d.reaches["val"], "#7570b3", "validation fold"), (rt, "#d95f02", "zone B (test)")):
            ax.scatter(ht[:, rows].max(0), hp[:, rows].max(0), s=8, color=col, label=lab, alpha=0.8)
        mx = float(max(ht[:, rt].max(), hp[:, rt].max())) * 1.05; ax.plot([0, mx], [0, mx], color="0.5", lw=0.8)
        ax.set_xlabel("observed peak stage, test period (m)"); ax.set_ylabel("predicted peak stage (m)"); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "peak_stage_scatter.png"), dpi=300); plt.close(fig)
        # 3 coverage vs nominal
        cv = pd.DataFrame(cov)
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        ax.plot(cv.nominal, cv.wet_stage_coverage, "o-", label="wet daily stages, marginal (MoRSE)")
        ax.plot(cv.nominal, cv.curve_coverage_simultaneous, "s-", label="whole curves, simultaneous")
        ax.plot(cv.nominal, cv.wet_stage_coverage_constant, "^--", label="wet daily stages, constant width")
        ax.plot([0.45, 1], [0.45, 1], color="0.5", lw=0.8); ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage, zone B")
        ax.legend(frameon=False, fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(self.fig, "coverage_vs_nominal.png"), dpi=300); plt.close(fig)
        # 4 atlas maps T10 / T100: prediction, reference, difference (crop to the domain)
        dom = self.atl_dom; rr, cc = np.unravel_index(dom, (d.H, d.W)); r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
        fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.8))
        for i, t in enumerate((10, 100)):
            ref = (d.T10 if t == 10 else d.T100); pm = np.full(d.H * d.W, np.nan); pm[dom] = self.atl[t]["m"]
            rm = np.full(d.H * d.W, np.nan); rm[dom] = ref[dom]
            from matplotlib.colors import PowerNorm
            vmax = 0.5
            for j, (arr, ttl, cmap, vr) in enumerate(((pm, f"MoRSE T{t} depth (m)", "Blues", (0, vmax)), (rm, f"HAND-FIM reference T{t} (m)", "Blues", (0, vmax)),
                                                      (pm - rm, "difference (m)", "RdBu_r", (-0.3, 0.3)))):
                a = arr.reshape(d.H, d.W)[r0:r1, c0:c1]; a = np.where(np.abs(a) > 0, a, np.nan) if j < 2 else np.where(np.isfinite(a) & ((pm.reshape(d.H, d.W)[r0:r1, c0:c1] > 0) | (rm.reshape(d.H, d.W)[r0:r1, c0:c1] > 0)), a, np.nan)
                norm = PowerNorm(0.5, vmin=vr[0], vmax=vr[1]) if j < 2 else None
                im = axs[i, j].imshow(a, cmap=cmap, norm=norm, vmin=None if norm else vr[0], vmax=None if norm else vr[1], interpolation="nearest")
                axs[i, j].contour(d.zoneB.reshape(d.H, d.W)[r0:r1, c0:c1].astype(float), levels=[0.5], colors="0.3", linewidths=0.4)
                axs[i, j].set_title(ttl, loc="left"); axs[i, j].axis("off")
                fig.colorbar(im, ax=axs[i, j], fraction=0.046, pad=0.02)
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "atlas_T10_T100_vs_reference.png"), dpi=300); plt.close(fig)
        # 5 T100 band width and dominant uncertainty source
        a = self.atl[100]; wm = np.full(d.H * d.W, np.nan); wm[dom] = np.where(a["hi"] > 0, a["hi"] - a["lo"], np.nan)
        sm = np.full(d.H * d.W, np.nan); sm[dom] = np.where(a["src"] > 0, a["src"], np.nan)
        from matplotlib.colors import ListedColormap
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
        im = axs[0].imshow(wm.reshape(d.H, d.W)[r0:r1, c0:c1], cmap="magma_r", interpolation="nearest"); fig.colorbar(im, ax=axs[0], fraction=0.046)
        axs[0].set_title("T100 depth band width, 5-95 % (m)", loc="left")
        axs[1].imshow(sm.reshape(d.H, d.W)[r0:r1, c0:c1], cmap=ListedColormap(["#1b9e77", "#d95f02"]), vmin=1, vmax=2, interpolation="nearest")
        axs[1].set_title("dominant source: green curve, orange discharge", loc="left")
        for ax in axs:
            ax.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "atlas_T100_uncertainty.png"), dpi=300); plt.close(fig)
        # 6 depth-class confusion
        edges = list(c.DEPTH_CLASSES); labs = [f"{edges[i]:g}-{edges[i + 1]:g}" if edges[i + 1] < 1e8 else f">{edges[i]:g}" for i in range(len(edges) - 1)]
        cn = conf / np.maximum(conf.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(3.6, 3.2)); im = ax.imshow(cn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(cn)):
            for j in range(len(cn)):
                ax.text(j, i, f"{cn[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if cn[i, j] > .6 else "k")
        ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=45, ha="right"); ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs)
        ax.set_xlabel("predicted depth class (m)"); ax.set_ylabel("reference depth class (m)")
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "depth_class_confusion.png"), dpi=300); plt.close(fig)
        # 7 exposure
        ex = pd.read_csv(os.path.join(self.out, "exposure_builtup_by_depth_class.csv")); tot = ex.groupby("T")[["built_ha", "built_ha_low", "built_ha_high"]].sum()
        fig, ax = plt.subplots(figsize=(3.4, 2.8))
        ax.errorbar(tot.index, tot.built_ha, yerr=[tot.built_ha - tot.built_ha_low, tot.built_ha_high - tot.built_ha], fmt="o-", capsize=2)
        ax.set_xscale("log"); ax.set_xlabel("return period (years)"); ax.set_ylabel("built-up land reached by water (ha)")
        fig.tight_layout(); fig.savefig(os.path.join(self.fig, "exposure_builtup.png"), dpi=300); plt.close(fig)
