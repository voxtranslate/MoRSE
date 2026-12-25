# MoRSE: Monotone low-Rank Stage Emulator

Code and data of the article *Uncertainty-Aware Flood Depth Atlases for Ungauged River Reaches in Data-Scarce Urbanizing Watersheds: Monotone Low-Rank Neural Rating Curves, Machine-Learning Regionalization and Conformal Prediction*, submitted to *Environmental Modelling & Software*.

MoRSE predicts the rating curve (water-surface height against discharge) of river reaches that were never gauged, attaches a verified uncertainty band to it, and turns both into daily flood depth maps and return-period depth atlases with their bands. It needs only an elevation model, HAND (height above the nearest drainage), a daily discharge series and the rating curves of a subset of reaches.

## Method in brief

1. **Stage autoencoder.** All training curves share one monotone shape of the discharge in excess of a reach onset: H_r(q) = p_r w_r B((q − q0_r)^+). Each reach becomes a code c_r = (q0_r, w_r, p_r). The number of basis curves J is chosen on a validation fold (J = 1 in the article, 127 parameters).
2. **Regionalisation.** A random forest (500 trees) maps 36 terrain descriptors of a reach, computed from the DEM and HAND only, to its code. The curve of every tree is decoded and the curves are averaged; an ensemble of 5 members gives the mean curve and its spread.
3. **Blend.** A gradient-boosted expert, made monotone, is blended with the ensemble: H̃ = w H̄ + (1 − w) H^GB, with w chosen on the validation fold (w = 0.8 in the article). Every prediction is monotone in discharge by construction.
4. **Uncertainty.** A split-conformal band (α = 0.1), calibrated on wet daily stages of the validation reaches, is combined with the band of the design discharge (Gumbel quantiles, bootstrap and GLUE 5–95 %).
5. **Depth.** The depth of a cell is exact once the stage is known: d_p = [H̃_r(q) − HAND_p]^+. The same holds for the lower and upper bounds of the band.

Choices on the validation fold use one criterion (stage RMSE and wet-pixel depth RMSE, each relative to the best option). Options within 1 % of the best are tied, and the simplest one is kept. Zone B and the test period 2019–2026 are never used for fitting, early stopping, selection or calibration.

## Repository contents

| File | Content |
|---|---|
| `Config.py` | every setting (paths, periods, folds, discharge grid, model, training, uncertainty) |
| `Datasets.py` | reading of DjadoFlood-30m, discharge grid and training curves, spatial folds, reach descriptors |
| `Model.py` | monotone basis and stage autoencoder, forest of codes, ensemble member, boosted expert, blend |
| `Loss.py` | loss of the autoencoder (stage, log-stage and class-balanced activity terms) |
| `Trainer.py` | training with automatic resume from checkpoints, choice of J and of the blend weight w on the validation fold |
| `Inferencer.py` | curves and bands of all reaches, scores on zone B, atlases, uncertainty maps, exposure, figures, tables and GeoTIFF maps |
| `Utils.py` | seeding, priority-flood drainage area, GeoTIFF writing |
| `main.py` | full training and full inference |
| `requirements.txt` | Python packages |
| `DjadoFlood-30m_part1.zip`, `DjadoFlood-30m_part2.zip` | the dataset (both parts are needed) |

## Data

The dataset DjadoFlood-30m (Djadombé basin, East Cameroon; 1001 × 1001 cells of 30 m; 482 drainage reaches; daily series 1985–2026) is split into two zip files to respect GitHub's 25 MB limit for web uploads. Part 1 holds the terrain layers; part 2 holds the elevation, HAND, the reaches, the daily reach stages, the reference flood depths and the daily discharge. The `README.txt` inside each part describes every file.

## Usage

1. Install the packages: `pip install -r requirements.txt` (Python 3.9 or later).
2. Put the two zip files and the `.py` files in the same working folder. The code extracts both by itself into `morse_outputs/dataset`. On a platform that unpacks zip files itself (Kaggle datasets), upload the extracted folder `DjadoFlood-30m/` instead, or set `Config.DATA_ROOT` to it.
3. Run `python main.py`.

All settings are in `Config.py`; there are no command-line arguments. Training resumes automatically from the last checkpoint if it is interrupted. A GPU is used when available; the whole run also works on a CPU.

## Outputs

Everything is written to `morse_outputs/` (or `/kaggle/working/morse_outputs` on Kaggle):

- `selection/`: criterion of every number of basis curves and of every blend weight on the validation fold;
- `checkpoints/`: model checkpoints, training histories and fitted forests;
- `inference/results.json` and CSV tables: stage and depth scores on zone B, coverage of the bands, return-period discharges, atlas scores against the reference rasters, built-up exposure by depth class, table of all reaches;
- `inference/figures/`: training curves, rating curves of zone B, peak stages, coverage, atlases and their uncertainty, depth-class confusion, exposure;
- `inference/geotiff/`: depth atlases for 2 to 100 years with their lower and upper bounds, and the dominant source of uncertainty, as GeoTIFF files.

## Citation

If you use this code or the dataset, please cite the article above (reference to be completed upon publication).
