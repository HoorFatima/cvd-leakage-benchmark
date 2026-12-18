# Leakage-controlled evaluation of cardiovascular disease prediction models

Code and result files for the manuscript *"Leakage-controlled evaluation of cardiovascular disease prediction models: A multi-dataset benchmark of data leakage, clinical utility and computational cost"*.

## Contents

| File or folder | Description |
|---|---|
| `ccpe_experiments.py` | **Main entry point.** Benchmark with preprocessing learned on each outer training fold, leakage experiments with equal search budget, and parallel and CPU/GPU experiments |
| `benchmark_v2.py`, `leakage_and_scaling.py`, `revision_experiments.py` | Modules used by `ccpe_experiments.py` |
| `clinical_metrics.ps1` | Brier score, calibration, sensitivity, specificity, precision and confidence intervals from the saved predictions |
| `make_figures.ps1` | Builds the study design, speed-up and memory figures and collects the other figures |
| `ccpe_run/` | Results used for the tables and figures in the manuscript and supplement |
| `results_revision/noise_*.csv` | Negative control with uninformative features |
| `results_leakage_scaling/shap_cost.csv` | KernelSHAP and TreeSHAP explanation timings |

## Datasets

The datasets are not redistributed here. The scripts download them on first use (internet access required).

- [Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) (Kaggle)
- [Heart Disease Health Indicators, BRFSS 2015](https://www.kaggle.com/datasets/alexteboul/heart-disease-health-indicators-dataset) (Kaggle)
- [Indicators of Heart Disease, BRFSS 2020](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease) (Kaggle)
- [Framingham Heart Study dataset](https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset) (Kaggle)
- [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) and UCI Statlog (Heart)

## Running

Python 3.11 on Linux (memory measurements read `/proc`). A GPU is needed for the CPU/GPU comparison.

```bash
pip install -r requirements.txt
python -u ccpe_experiments.py quick   # short test of every step
python -u ccpe_experiments.py full    # full run, several hours
```

Finished steps are remembered, so after an interruption the same command continues the run. Output goes to `ccpe_run/`. To recompute from scratch, rename or remove that folder first.

Then, in Windows PowerShell, on the completed `ccpe_run` folder:

```powershell
.\clinical_metrics.ps1 -Run ccpe_run -Out ccpe_run\clinical
.\make_figures.ps1 -Run ccpe_run -Out_ figures
```

These two scripts need the prediction files that a full run writes; those files are not stored here.

The negative control and the explanation timings come from `revision_experiments.py` and `leakage_and_scaling.py`.

## Environment used

Python 3.11.18 and the package versions in `requirements.txt`; 16 CPU cores (Intel Xeon Platinum 8480C), 16 GB RAM and a 16 GB partition of an NVIDIA H100 GPU. Full details are in `ccpe_run/environment_full.txt`. Timings depend on hardware, and results involving the CNN can vary between runs.
