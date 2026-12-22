# Leakage-controlled evaluation of cardiovascular disease classification and risk prediction

Code and result files for the manuscript *"Leakage-controlled evaluation of cardiovascular disease classification and risk prediction: A multi-dataset benchmark of clinical utility and computational cost"*.

## Contents

| File or folder | Description |
|---|---|
| `ccpe_experiments.py` | **Main entry point.** Benchmark with preprocessing learned on each training split (outer and inner), leakage experiments with equal search budget, and parallel and CPU/GPU experiments |
| `benchmark_v2.py`, `leakage_and_scaling.py`, `revision_experiments.py` | Modules used by `ccpe_experiments.py` |
| `clinical_metrics.ps1` | Brier score, calibration, sensitivity, specificity, precision and confidence intervals from the saved predictions |
| `make_paper_figures.ps1` | Figures 1 to 6 of the article |
| `make_figures.ps1` | Supplementary Figures S1 and S2 |
| `supplementary_metrics.ps1` | Precision-recall AUC, negative predictive value, thresholds, fold assignments and the all-model Framingham comparison |
| `leakage_control.py` | Additional control for the leakage experiment: oversampling inside training folds only |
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
.\supplementary_metrics.ps1 -Run ccpe_run -Out ccpe_run\clinical
.\make_paper_figures.ps1 -Run ccpe_run -Dest figures
.\make_figures.ps1 -Run ccpe_run -Out_ figures
```

These scripts need the prediction files that a full run writes; those files are not stored here.

The negative control and the explanation timings come from `revision_experiments.py` and `leakage_and_scaling.py`.

## Seeds and fold assignments

The main benchmark uses seed 42. The leakage experiments use seeds 42 to 51. `ccpe_run/clinical/fold_assignments/` lists the test records of every outer fold; `record` is the row number, starting at 0, of the dataset as returned by its loader in `benchmark_v2.py` (after cleaning and, for BRFSS, stratified subsampling).

## Where each table and figure comes from

| Item | Result files (in `ccpe_run/`) |
|---|---|
| Tables 1 and 2 | `results_v2/preprocessing_summary.csv` |
| Table 3, Figure 2 | `results_v2/cv_all_folds.csv`, `results_v2/auc_average_ranks.csv`, `results_v2/auc_friedman_nemenyi.json`, `robustness_friedman.json` |
| Table 4 | `clinical/hybrid_vs_lr_ci.csv`, `hybrid_vs_lr_holm.csv` |
| Tables 5 and 6, Figure 3, Table S2 | `leakage_matched_summary.csv`, `leakage_matched_seeds.csv` |
| Table 7, Table S4 | `clinical/clinical_metrics_ci.csv` |
| Figure 4 | full-run prediction files (not stored), `results_v2/calibration_metrics.csv` |
| Tables 8 and 9, Table S7 | `results_revision/external_*.csv`, `clinical/external_metrics_ci.csv` |
| Figures 5 and 6 | `results_v2/shap_importance_*.csv` |
| Table 10 | `results_v2/cv_all_folds.csv` (times per fold) |
| Table S3, control bars in Figure 3 | `leakage_infold_oversampling.csv`, `leakage_shared_records.csv` |
| Table S1 | search spaces in `benchmark_v2.py` |
| Tables S5 and S6 | `clinical/prauc_npv_thresholds.csv`, `clinical/framingham_all_models.csv` |
| Table S8 | `subgroups_fold_thresholds.csv` |
| Tables S9 and S10, Figures S1 and S2 | `parallel_summary.csv`, `cpu_gpu_summary.csv` |

## Environment used

Python 3.11 and the package versions in `requirements.txt`; 16 CPU cores (Intel Xeon Platinum 8480C), 16 GB RAM and a 16 GB partition of an NVIDIA H100 GPU. Full details are in `ccpe_run/environment_full.txt`. Timings depend on hardware, and results involving the CNN can vary between runs.
