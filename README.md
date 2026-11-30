# SCION

Code for the paper *What Sentinel-1 Adds to Dense Sentinel-2 Time Series for Canopy Height Mapping*
(M. Alimoussa and A. Bouzaouit).

<p align="center">
  <img src="paper/figures/arch_detailed.png" width="100%" alt="SCION: the THREASURE-Net Sentinel-2 trunk, the Sentinel-1 branch and the gated residual fusion">
</p>

SCION grafts a Sentinel-1 branch onto THREASURE-Net, a Sentinel-2 time-series model for canopy height. A scion is
the branch grafted onto a rootstock: here, every Sentinel-1 pass of the year becomes a token, an attention pools the
passes per pixel, and a gated residual adds the result to the Sentinel-2 features. The repository trains SCION and
the Sentinel-2-only model at three French forest sites against LiDAR HD reference heights, and runs the control
experiments of the paper (shuffled radar, early fusion, radar season and pass count, missing optical dates). It also
holds the results, figures and tables of the paper.

The S2 trunk uses the modules of the official
[THREASURE-Net repository](https://github.com/Global-Earth-Observation/threasure-net) (Kalinicheva et al., 2026)
unchanged. This repository adds the Sentinel-1 branch, the gated fusion, the training and evaluation protocol,
the data preparation and the figures.

## Install

```bash
git clone https://github.com/medalimoussa/SCION && cd SCION
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# THREASURE-Net modules (only torch, numpy and einops are needed from it)
git clone https://github.com/Global-Earth-Observation/threasure-net
git -C threasure-net checkout 92239149ce15d20daf73d9671c07fd8d57fb4afa
export PYTHONPATH=$PWD/threasure-net/src
```

Data go to `data/<site>/` (set `CHM_DATA` to use another folder) and results to `results/<site>/`.

## Data

Sites: `landes`, `bouconne`, `gerardmer` (20 km x 20 km each, defined in `chm/sites.py`). For each site:

```bash
python scripts/prepare_lidar.py --site landes      # LiDAR HD P95 heights at 10, 5, 2.5 m (IGN Géoplateforme)
python scripts/prepare_s2.py --site landes         # up to 12 clear Sentinel-2 L2A dates, May-October
python scripts/prepare_s1_matched.py --site landes # S1 matched to the S2 dates (early fusion only)
python scripts/prepare_s1_passes.py --site landes  # every S1 RTC pass of the year at 20 m (S1 branch)
```

Sentinel-1 and Sentinel-2 come from the Microsoft Planetary Computer (`sentinel-1-rtc`, `sentinel-2-l2a`).
The LiDAR HD canopy height model, classification and metadata and the crop parcels (RPG) come from the IGN
Géoplateforme services. A site needs about 1.1 GB. The lists of the Sentinel-1 passes used in the paper are
included (`data/<site>/s1passes/s1passes_metadata.json`); the rasters are not.

## Experiments

```bash
scripts/run_site.sh landes     # trains, evaluates and aggregates every run of the paper for one site
```

or one run at a time:

```bash
python scripts/train.py --site landes --arm s1branch_nodrop --seed 0
python scripts/evaluate.py --site landes --run s1branch_nodrop_seed0
python scripts/aggregate.py --site landes           # results/landes/summary.json and summary.md
```

The arms are listed in `scripts/train.py`: `s1branch` and `s1branch_nodrop` are SCION with and without date
dropout, `s2` and `s2_nodrop` the Sentinel-2-only model. The paper uses seeds 0-2 for the main arms. A run took 0.7 to 1.5 h of
training on an 8 GB laptop GPU (NVIDIA RTX 2000 Ada) and 10 to 15 min of evaluation; the 57 runs of the paper took
about 70 GPU-hours.

The THREASURE-Net reference run at Bouconne (S2 only, 4000 steps):

```bash
python scripts/train_reference.py --site bouconne
python scripts/evaluate.py --site bouconne --run reference --reference results/bouconne/reference.pt
```

## Results, figures and tables

The outputs of the paper are included:

| Folder | Content |
|---|---|
| `results/<site>/` | evaluation (`eval_<run>.json`) and training log (`<run>_train.json`) of every run, and the site summary (`summary.json`, `summary.md`) |
| `paper/figures/` | figures (PDF, with PNG previews), with the TikZ sources of the architecture diagrams |
| `paper/tables/` | tables (LaTeX) |
| `paper/data/` | per-site rasters behind the maps, and the Natural Earth 1:50m countries for the locator map |

They rebuild on the CPU from these files, without downloading any data:

```bash
python scripts/aggregate.py --site landes         # and bouconne, gerardmer: results/<site>/summary.json and .md
python paper/make_figures.py                      # paper/figures/fig_*.pdf and .png
python paper/make_tables.py                       # paper/tables/tab_*.tex
bash paper/figures/build_arch.sh                  # architecture diagrams (pdflatex with TikZ)
```

`paper/data/` and `paper/figures/thumbs/` come from the trained checkpoints, which are not included. After training,
rebuild them with:

```bash
python paper/extract_site.py --site landes        # and bouconne, gerardmer (CPU)
python paper/make_thumbs.py                       # thumbnails of one Landes test window (CPU)
```

## Layout

```
chm/sites.py       site boxes, LiDAR dates, constants
chm/io.py          reading the rasters, spatial split, metrics
chm/data.py        standardisation, S1 pass tokens and subsets, patch batches
chm/model.py       THREASURE-Net trunk, S1 branch, gated fusion, losses
scripts/           data preparation, training, evaluation, aggregation
paper/             figure and table scripts, with the figures, tables and figure data of the paper
results/           evaluations, training logs and summaries of the runs of the paper
data/              downloaded data (only the Sentinel-1 pass lists are versioned)
```

## Authors

Mohamed Alimoussa and Adnane Bouzaouit.

## Licence

MIT (see `LICENSE`). THREASURE-Net, the satellite data and the LiDAR HD data keep their own terms. The figures and
the figure data contain modified Copernicus Sentinel-1 and Sentinel-2 data (2022-2023) and IGN LiDAR HD data
(Licence Ouverte Etalab 2.0); the Natural Earth boundaries are in the public domain.

## Citation

The paper will be submitted to *IEEE Transactions on Geoscience and Remote Sensing* (TGRS). Until it is published,
please cite:

```bibtex
@unpublished{alimoussa2026scion,
  author = {Mohamed Alimoussa and Adnane Bouzaouit},
  title  = {What {Sentinel-1} Adds to Dense {Sentinel-2} Time Series for Canopy Height Mapping},
  note   = {To be submitted to IEEE Transactions on Geoscience and Remote Sensing},
  year   = {2026}
}
```

The same reference is in `CITATION.cff` (GitHub's "Cite this repository" button).
