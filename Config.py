"""
MoRSE - configuration: every setting in one place (no argparse, no sys.argv).

MoRSE = Monotone low-Rank Stage Emulator: uncertainty-aware flood-depth atlases for ungauged reaches.

Structure of the target, measured on the archive (DjadoFlood-30m):
  * the water-surface height of every reach above its channel, H_r(t), is a strictly monotone function of the daily discharge q_t
    (0 violations over 15,286 days and 482 reaches): the stage-discharge curve H_r(q) of a reach determines its whole daily record;
  * above an onset discharge each curve follows a power law (median R2 0.986) and the curves are of very low rank (two shape modes
    explain 99.8 % of the normalised curves); 425 reaches rise above their channel, 158 above 5 cm, 64 above 0.15 m;
  * the depth of a pixel is exact once the stage is known: depth_p(t) = max(0, H_r(p)(q_t) - HAND_p).
MoRSE learns J shared monotone basis curves of the excess discharge above a reach-specific onset with a neural autoencoder of the
training curves (each reach becomes a code of J + 2 numbers), regionalises the codes from terrain descriptors with a forest, decodes every
tree's code and averages the curves (a monotone mixture whose spread normalises the conformal scores), and blends this ensemble with a
monotone gradient-boosted expert (weight w chosen on the validation fold). Depth maps, return-period atlases
(Gumbel quantiles of the annual maxima) and their uncertainty follow exactly: the discharge band (bootstrap and GLUE 5-95 %) and a
reach-level, locally normalised split-conformal band of the curve are propagated through the monotone depth decoder.
"""
import os

import torch


class Config:
    # ---- paths
    CODE_VERSION = "morse-3"              # part of the checkpoint signature: older checkpoints are not resumed
    DATA_ROOT = None
    DATASET_ZIP = "DjadoFlood-30m*.zip"   # DjadoFlood-30m_part1.zip + _part2.zip (or one DjadoFlood-30m.zip), extracted once if no folder
    SEARCH_ROOTS = ["/kaggle/input", "/kaggle/working", "."]
    OUT_DIR = "/kaggle/working/morse_outputs" if os.path.isdir("/kaggle/working") else "./morse_outputs"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_THREADS = 4

    # ---- periods and spatial folds (identical to NESTOR v3.1 and angle A)
    SPINUP_END = "1985-12-31"
    TRAIN_END = "2012-12-31"
    VAL_END = "2018-12-31"
    BLOCK_PX = 100
    N_FOLDS = 5
    SPLIT_SEED = 42
    TEST_FOLD = 0                         # zone B: never used for fitting, training, early stopping or conformal calibration
    VAL_FOLD = 1                          # spatial validation fold: early stopping, configuration selection, conformal calibration
    REACH_SPLIT = "majority"
    PROF_MIN = 0.15                       # m, flooded criterion of HAND-FIM (used for the extent scores)

    # ---- discharge grid of the stage-discharge curves (from the TRAINING days)
    Q_GRID_FROM_QUANTILE = 0.75           # lowest grid discharge = this quantile of the training days (every onset lies above it)
    N_LEVELS = 128                        # grid points, equal numbers of training days between them
    EXTRAP_FACTOR = 3.0                   # the grid is extended up to EXTRAP_FACTOR x the largest training discharge, so that the upper end of
                                          # the T100 discharge band (GLUE 95 % series) stays on the grid; curves continue linearly there
    N_EXTRAP = 24

    # ---- reach inputs (DEM products only)
    REACH_HEIGHTS = (0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0)
    TABLE_HEIGHTS = tuple(float(x) for x in torch.logspace(-2, 1.0792, 48).tolist())   # 0.01 .. 12 m
    SINUOSITY = 1.2

    # ---- MoRSE
    RANK = 3                              # J shared monotone basis curves (low rank)
    ONSET_SHIFT = True                    # reach-specific onset discharge q0_r: basis curves act on the excess discharge q - q0_r
    GATE = True                           # two-part model: P(reach rises above its channel) x stage
    STAGE_FLOOR = 0.002                   # m, a reach is 'active' when its training stage exceeds this value
    LAMBDA_LOG = 0.1                      # weight of the error on log(H + LOG_EPS) (small stages)
    LOG_EPS = 0.01
    LAMBDA_GATE = 0.1                     # weight of the activity cross-entropy
    CODE_L2 = 0.0                         # penalty on the reach codes of the autoencoder
    WEIGHT_BY_PIXELS = True               # reach weight in the loss: 1 + log(1 + floodplain pixels below 2 m)
    REGIONALISER = "rf"                   # forest that maps descriptors to codes: "rf" | "extratrees"
    FOREST_TREES = 500
    FOREST_TREES_EVAL = 100               # trees of the quick forest used for checkpoint selection on the validation fold
    FOREST_MIN_LEAF = 2
    FOREST_MAX_FEATURES = 1.0
    DECODE_MEAN_CODE = False              # False: decode every tree's code and average the curves (mixture); True: decode the mean code
    BLEND_EXPERT = True                   # second expert: direct gradient boosting of (descriptors, log q) -> stage, monotone by running max
    BLEND_WEIGHTS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)   # weight of the structured expert; chosen on the validation fold
    GBM_ITERS = 600                       # boosting iterations of the second expert

    # ---- training (full batch)
    EPOCHS = 1500                         # the validation error of the pipeline is flat beyond about 1000 epochs
    LR_AE = 1e-2                          # autoencoder (basis + codes)
    EVAL_EVERY = 250                      # validation-fold stage RMSE every N epochs; best checkpoint kept
    CKPT_EVERY = 500
    VAL_ON_TEST_PERIOD = False            # validation reaches are scored on the validation period 2013-2018 (never on the test period)
    SEEDS = [42, 43, 44, 45, 46]          # ensemble members (autoencoder initialisation and forest bootstrap)

    # ---- uncertainty
    ALPHA = 0.10                          # conformal miscoverage (90 % bands)
    CONFORMAL_MODE = "marginal"           # "marginal" (daily stages of a new reach) | "simultaneous" (its whole curve)
    CONFORMAL_WET_ONLY = True             # marginal calibration on wet daily stages of the validation reaches, validation period
    CONF_EPS = 0.005                      # m, floor of the normalising spread
    RETURN_PERIODS = (2, 5, 10, 25, 50, 100)

    # ---- evaluation
    DEPTH_CLASSES = (0.0, 0.05, 0.15, 0.30, 0.50, 1e9)    # m: dry / <5 cm / 5-15 cm / 15-30 cm / 30-50 cm / >50 cm (the archive has 218 px > 0.5 m)
    HAND_EVAL_MAX = 2.0                   # m: pixels that can be wet (the deepest reach stage is 1.38 m)
    EVAL_CHUNK_DAYS = 256

    # ---- configuration selection on the validation fold (one seed each)
    SELECTION_TOL = 0.01                  # options within 1 % of the best validation criterion count as tied: the simplest is kept
    SELECTION = {"rank 1": dict(RANK=1), "rank 2": dict(RANK=2), "rank 3": dict(RANK=3), "rank 4": dict(RANK=4)}
    # validation criterion (selection of the rank and of the blend weight): stage RMSE / stage RMSE of the reference option
    # + depth RMSE on wet pixel-days / depth RMSE of the reference option, both on the validation fold and the validation period
    SELECTION_SEED = 42
