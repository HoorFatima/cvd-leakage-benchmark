# =====================================================================
# ccpe_experiments.py  -  methodological corrections + computing experiments
#
# Keep it next to benchmark_v2.py, leakage_and_scaling.py and revision_experiments.py.
#
#   python -u ccpe_experiments.py quick     short test of every step (small budgets)
#   python -u ccpe_experiments.py full      the real run
#
# Everything is written to ccpe_quick/ or ccpe_run/. Earlier results are not touched.
# Finished steps are remembered: after an interruption, run the same command again.
#
# Steps
#   environment  hardware, CUDA and package versions
#   benchmark    main benchmark with imputation, scaling, encoding levels and the >60%-missing
#                column rule all learned inside each training fold
#   subgroups    sex / age / race results using each test fold's own training-derived threshold
#   robustness   model ranks when related datasets are merged or left out
#   figures      critical difference diagram + updated Figures 2-4, 600 dpi TIFF
#   external     cross-site validation with source-only preprocessing
#   splines      spline logistic regression with in-fold preprocessing
#   parallel     sequential vs. parallel cross-validation: time, speed-up, efficiency, RAM, AUC
#   gpu          CPU vs. GPU for XGBoost, CatBoost and the CNN, repeated timings
#   leakage      leakage arms with the SAME hyperparameter search budget in every arm, 10 seeds, 95% CI
#   tuning       6 vs. 30 search iterations with the corrected preprocessing (slowest, runs last)
# =====================================================================
import json, os, platform, subprocess, sys, threading, time, warnings, zipfile
warnings.filterwarnings("ignore")

SCRIPT = os.path.abspath(__file__)
HERE = os.path.dirname(SCRIPT)
STEPS = ["environment", "benchmark", "subgroups", "robustness", "figures", "external",
         "splines", "parallel", "gpu", "leakage", "tuning"]

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING_LIMIT = 0.60


def say(msg): print(msg, flush=True)


def save_csv(df, path):
    df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ fold-level preprocessing
class FoldPrep(BaseEstimator, TransformerMixin):
    """Column removal (>60% missing), imputation, scaling and one-hot levels, all learned in fit()."""
    def __init__(self, cat=(), splines=False):
        self.cat = cat; self.splines = splines

    def fit(self, X, y=None):
        miss = X.isna().mean()
        self.cols_ = [c for c in X.columns if miss[c] <= MISSING_LIMIT]
        cat = [c for c in self.cat if c in self.cols_]
        num = [c for c in self.cols_ if c not in cat]
        t = []
        if num:
            steps = [("i", SimpleImputer(strategy="median"))]
            if self.splines:
                from revision_experiments import RestrictedCubicSpline
                steps.append(("r", RestrictedCubicSpline()))
            steps.append(("s", StandardScaler()))
            t.append(("n", Pipeline(steps), num))
        if cat:
            t.append(("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                                     ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
        self.ct_ = ColumnTransformer(t).fit(X[self.cols_])
        return self

    def transform(self, X):
        return self.ct_.transform(X[self.cols_])

    def get_feature_names_out(self, input_features=None):
        return self.ct_.get_feature_names_out()


def fold_make_prep(X, cat):
    return FoldPrep(tuple(cat))


class HalfSelect(BaseEstimator, TransformerMixin):
    """ANOVA selection of half of the columns (at least five), fitted in fit()."""
    def fit(self, X, y):
        from sklearn.feature_selection import SelectKBest, f_classif
        p = X.shape[1]
        self.s_ = SelectKBest(f_classif, k=min(p, max(5, p // 2))).fit(X, y)
        return self

    def transform(self, X):
        return self.s_.transform(X)


# ------------------------------------------------------------------ shared setup
def setup(mode):
    """Import the original scripts and switch them to fold-level preprocessing."""
    sys.path.insert(0, HERE)
    import benchmark_v2 as b
    b.make_prep = fold_make_prep
    b.MISSING_DROP = 1.01                  # the loaders no longer drop columns using the full dataset

    def kaggle_only(pat, slug):
        # never pick up a CSV from the working folder: this script writes result CSVs there
        import glob, kagglehub
        return glob.glob(os.path.join(kagglehub.dataset_download(slug), "**", pat), recursive=True)[0]
    b._find = kaggle_only
    if mode == "quick":
        b.QUICK = True
        b.N_FOLDS_BIG, b.REPEATS_SMALL, b.N_ITER = 3, 1, 2
        b.TUNE_MAX_ROWS, b.THR_MAX_ROWS, b.MAX_ROWS_BIG, b.SHAP_FOLDS = 800, 3000, 6000, 2
    return b


def import_revision(mode):
    sys.argv = [SCRIPT, "quick" if mode == "quick" else "main"]
    import revision_experiments as R
    return R


def make_run_cv(b):
    """Same as benchmark_v2.run_cv, plus: saves each fold's predictions and thresholds,
    and aligns SHAP values by feature name (column sets can differ between folds)."""
    import itertools, shap
    from scipy.stats import spearmanr
    from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

    def run_cv(name, X, y, cat, clin):
        n = len(y)
        cv = StratifiedKFold(b.N_FOLDS_BIG, shuffle=True, random_state=b.SEED) if n > 5000 else \
             RepeatedStratifiedKFold(n_splits=5, n_repeats=b.REPEATS_SMALL, random_state=b.SEED)
        osum = {m: np.zeros(n) for m in b.ALLM}; ocnt = np.zeros(n)
        rows, shap_folds, best_log, store = [], [], [], {}
        for f, (tr, te) in enumerate(cv.split(X, y), 1):
            prep = b.make_prep(X, cat).fit(X.iloc[tr])
            Xa, Xb = prep.transform(X.iloc[tr]).astype("float32"), prep.transform(X.iloc[te]).astype("float32")
            F = b.fit_all(Xa, y[tr], X.iloc[tr], cat); P, T = b.predict_all(F, Xb)
            pipe, thr_c, ccols = b.fit_clinical(X.iloc[tr], y[tr], clin, cat, X)
            P["Clinical LR"] = pipe.predict_proba(X.iloc[te][ccols])[:, 1]
            thr = {**F.thr, "Clinical LR": thr_c}
            store[f"idx|{f}"] = te
            for m in b.ALLM:
                osum[m][te] += P[m]
                store[f"p|{f}|{m}"] = np.asarray(P[m], dtype="float64")
                store[f"thr|{f}|{m}"] = np.array(thr[m])
                rows.append(dict(dataset=name, model=m, fold=f, n_train=len(tr), n_test=len(te),
                                 tune_s=F.tune_s.get(m, np.nan), fit_s=F.fit_s.get(m, np.nan),
                                 predict_s=T.get(m, np.nan), **b.metrics(y[te], P[m], thr[m])))
            ocnt[te] += 1; best_log.append(F.best)
            if len(shap_folds) < b.SHAP_FOLDS:
                sv = shap.TreeExplainer(F.models["XGBoost"]).shap_values(Xb[:500])
                shap_folds.append(pd.Series(np.abs(sv).mean(0), index=b.names_of(prep)))
            say(f"   [{name}] fold {f}  Hybrid AUC={rows[-2]['roc_auc']:.3f}  (LR={rows[-9]['roc_auc']:.3f})")
        S = pd.concat(shap_folds, axis=1).fillna(0.0)
        st = [spearmanr(S[u], S[v])[0] for u, v in itertools.combinations(S.columns, 2)] if S.shape[1] > 1 else [np.nan]
        imp = pd.DataFrame({"feature": S.index, "mean_abs_shap": S.mean(1).values,
                            "sd_across_folds": S.std(1, ddof=0).values}).sort_values("mean_abs_shap", ascending=False)
        np.savez_compressed(f"{b.OUT}/foldpred_{b.safe(name)}.npz", **store)
        return pd.DataFrame(rows), {m: osum[m] / ocnt for m in b.ALLM}, imp, float(np.nanmean(st)), best_log
    return run_cv


# ------------------------------------------------------------------ steps
def step_environment(mode):
    from importlib import metadata
    lines = [f"date: {time.ctime()}", f"platform: {platform.platform()}", f"python: {platform.python_version()}"]
    for p in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "catboost", "tensorflow", "shap", "matplotlib"]:
        try: lines.append(f"{p}: {metadata.version(p)}")
        except Exception: lines.append(f"{p}: not found")
    for d in metadata.distributions():
        n = (d.metadata["Name"] or "").lower()
        if n.startswith("nvidia-") and ("cuda-runtime" in n or "cudnn" in n): lines.append(f"{n}: {d.version}")
    for cmd in ["nvidia-smi", "nvidia-smi -L", "lscpu", "cat /sys/fs/cgroup/cpu.max", "cat /sys/fs/cgroup/memory.max"]:
        r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        lines += ["", f"$ {cmd}", r.stdout.strip()]
    open("environment_full.txt", "w").write("\n".join(lines) + "\n")
    say("\n".join(lines[:15]))


def step_benchmark(mode):
    b = setup(mode)
    b.run_cv = make_run_cv(b)
    b.main()
    missing = [ld.__name__ for ld in b.LOADERS]
    have = pd.read_csv(f"{b.OUT}/cv_all_folds.csv").dataset.nunique()
    if have != len(missing): raise RuntimeError(f"only {have} of {len(missing)} datasets were processed; see SKIPPED lines above")


def step_subgroups(mode):
    b = setup(mode); R = import_revision(mode)
    from sklearn.metrics import roc_auc_score
    out = []
    for ld in [b.load_cardio, b.load_brfss2015, b.load_brfss2020, b.load_framingham]:
        X, y, cat, log = ld(); name = log["dataset"]
        Z = np.load(f"{b.OUT}/foldpred_{b.safe(name)}.npz")
        folds = sorted(int(k.split("|")[1]) for k in Z.files if k.startswith("idx|"))
        for m in ["Logistic Regression", "XGBoost", "CatBoost", "Hybrid Ensemble"]:
            dec = np.zeros(len(y)); ps = np.zeros(len(y)); cnt = np.zeros(len(y))
            for f in folds:
                te = Z[f"idx|{f}"]; p = Z[f"p|{f}|{m}"]
                dec[te] += p >= float(Z[f"thr|{f}|{m}"]); ps[te] += p; cnt[te] += 1
            dec /= cnt; ps /= cnt
            for var, lab in R.groups_for(name, X).items():
                for level in sorted(np.unique(lab)):
                    k = lab == level; yy, dd, pp = y[k], dec[k], ps[k]; ev = int(yy.sum())
                    row = dict(dataset=name, variable=var, group=level, model=m, n=int(k.sum()), events=ev)
                    if min(ev, len(yy) - ev) >= (5 if mode == "quick" else 30):
                        rng = np.random.RandomState(42); A, S, C = [], [], []
                        while len(A) < 500:
                            i = rng.randint(0, len(yy), len(yy))
                            if 0 < yy[i].sum() < len(i):
                                A.append(roc_auc_score(yy[i], pp[i]))
                                S.append(dd[i][yy[i] == 1].mean()); C.append(1 - dd[i][yy[i] == 0].mean())
                        for key, val, b_ in [("auc", roc_auc_score(yy, pp), A), ("sensitivity", dd[yy == 1].mean(), S),
                                             ("specificity", 1 - dd[yy == 0].mean(), C)]:
                            row[key] = val; row[key + "_low"], row[key + "_high"] = np.percentile(b_, [2.5, 97.5])
                    else:
                        row["note"] = "not evaluated: too few events or non-events"
                    out.append(row)
        say(f"   {name} done")
    save_csv(pd.DataFrame(out), "subgroups_fold_thresholds.csv")


def step_robustness(mode):
    from scipy.stats import friedmanchisquare, rankdata
    cv = pd.read_csv("results_v2/cv_all_folds.csv")
    A = cv[cv.dataset != "UCI Statlog"].groupby(["dataset", "model"]).roc_auc.mean().unstack()
    R = pd.DataFrame([rankdata(-r) for r in A.values], index=A.index, columns=A.columns)
    source = {"Kaggle Cardio": "Kaggle", "BRFSS 2015": "BRFSS", "BRFSS 2020": "BRFSS", "Framingham": "Framingham",
              "UCI Cleveland": "UCI", "UCI Hungarian": "UCI", "UCI VA Long Beach": "UCI"}
    src = R.index.map(source)
    scen = {"All 7 datasets": R.mean(), "4 sources, ranks averaged within source": R.groupby(src).mean().mean(),
            "One dataset per source": R.loc[["Kaggle Cardio", "BRFSS 2015", "Framingham", "UCI Cleveland"]].mean()}
    for s in ["Kaggle", "BRFSS", "Framingham", "UCI"]:
        scen[f"Leaving out {s}"] = R[src != s].mean()
    T = pd.DataFrame(scen).round(2); T.to_csv("robustness_average_ranks.csv")
    say(T.to_string())
    S = R.groupby(src).mean()
    chi, p = friedmanchisquare(*[S[c].values for c in S.columns])
    sig = pd.read_csv("results_v2/significance_per_dataset.csv")
    h = sig[(sig.comparison == "Hybrid vs Logistic Regression") & (sig.dataset != "UCI Statlog")].copy()
    h = h.sort_values("nadeau_bengio_p"); k = len(h)
    h["holm_p"] = np.minimum(1, np.maximum.accumulate(h.nadeau_bengio_p.values * (k - np.arange(k))))
    save_csv(h, "hybrid_vs_lr_holm.csv")
    json.dump(dict(friedman_chi2_4_sources=float(chi), friedman_p_4_sources=float(p)), open("robustness_friedman.json", "w"), indent=2)


def step_figures(mode):
    import io, pickle
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from sklearn.calibration import calibration_curve
    os.makedirs("figures_600dpi", exist_ok=True)

    def save(fig, n, tight=True):
        if tight: fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.08)
        plt.close(fig); buf.seek(0)
        Image.open(buf).convert("RGB").save(f"figures_600dpi/Fatima_Figure{n}.tiff", compression="tiff_lzw", dpi=(600, 600))
        say(f"   Fatima_Figure{n}.tiff")

    # Figure 1: critical difference diagram (Demsar style)
    avg = pd.read_csv("results_v2/auc_average_ranks.csv", index_col=0)["avg_rank"].sort_values()
    cd = json.load(open("results_v2/auc_friedman_nemenyi.json"))["nemenyi_CD_0_05"]
    k = len(avg); fig, ax = plt.subplots(figsize=(9, 4.6)); ax.axis("off")
    ax.set_xlim(-3.4, k + 4.4); ax.set_ylim(-4.6, 1.6)
    ax.plot([1, k], [0, 0], "k", lw=1)
    for t in range(1, k + 1):
        ax.plot([t, t], [0, 0.12], "k", lw=1); ax.text(t, 0.25, str(t), ha="center", fontsize=10)
    ax.text((1 + k) / 2, 1.25, "Average rank (lower is better)", ha="center", fontsize=10)
    ax.plot([1, 1 + cd], [0.8, 0.8], "k", lw=1.5); ax.text(1 + cd / 2, 0.92, f"CD = {cd:.2f}", ha="center", fontsize=9)
    vals, names = avg.values, list(avg.index)
    groups = []
    for i in range(k):
        j = max(x for x in range(i, k) if vals[x] - vals[i] <= cd)
        if j > i and not any(a <= i and j <= z for a, z in groups): groups.append((i, j))
    for g, (i, j) in enumerate(groups):
        yy = -0.28 - 0.22 * g
        ax.plot([vals[i] - 0.06, vals[j] + 0.06], [yy, yy], "k", lw=3, solid_capstyle="butt")
    half = (k + 1) // 2; top = -0.45 - 0.22 * len(groups)
    for r, (nme, v) in enumerate(zip(names, vals)):
        left = r < half
        yy = top - 0.55 * (r if left else k - 1 - r)
        xe = 0.6 if left else k + 0.4
        ax.plot([v, v, xe], [0, yy, yy], "k", lw=0.8)
        ax.text(xe - 0.1 if left else xe + 0.1, yy, f"{nme} ({v:.2f})", ha="right" if left else "left", va="center", fontsize=9)
    save(fig, 1, tight=False)

    # Figure 2: calibration and decision curves, Framingham
    ck = pickle.load(open("results_v2/ckpt_Framingham.pkl", "rb")); y, oof = ck["y"], ck["oof"]
    show = [m for m in ["Logistic Regression", "XGBoost", "Hybrid Ensemble", "Clinical LR", "D'Agostino 2008 (HDL imputed)"] if m in oof]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for m in show:
        fp, mp = calibration_curve(y, oof[m], n_bins=10, strategy="quantile"); ax[0].plot(mp, fp, marker="o", label=m)
    ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set(xlabel="Mean predicted risk", ylabel="Observed fraction", title="(a) Calibration")
    ax[0].legend(fontsize=8.5)
    prev = y.mean(); pts = np.linspace(0.01, 0.5 if prev > 0.3 else 0.3, 60)
    ax[1].plot(pts, prev - (1 - prev) * pts / (1 - pts), "gray", label="Treat all"); ax[1].axhline(0, color="k", lw=.8, label="Treat none")
    for m in show + ["Random Forest"]:
        p = oof[m]
        nb = [(((p >= t) & (y == 1)).sum() - ((p >= t) & (y == 0)).sum() * t / (1 - t)) / len(y) for t in pts]
        ax[1].plot(pts, nb, label=m)
    ax[1].set(xlabel="Threshold probability", ylabel="Net benefit", title="(b) Decision curves")
    ax[1].set_ylim(-0.02, max(prev, 0.05) * 1.1); ax[1].legend(fontsize=8.5)
    save(fig, 2)

    for n, tag in [(3, "Kaggle_Cardio"), (4, "Framingham")]:
        top_ = pd.read_csv(f"results_v2/shap_importance_{tag}.csv").head(12)[::-1]
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(top_.feature, top_.mean_abs_shap, xerr=top_.sd_across_folds)
        ax.set_xlabel("Mean |SHAP value|"); ax.tick_params(labelsize=10)
        save(fig, n)


def step_external(mode):
    setup(mode); R = import_revision(mode)
    R.part_external()


def step_splines(mode):
    setup(mode); R = import_revision(mode)
    from sklearn.linear_model import LogisticRegression
    R.spline_pipe = lambda X, cat: Pipeline([("p", FoldPrep(tuple(cat), splines=True)), ("lr", LogisticRegression(max_iter=5000))])
    R.part_splines()


def step_tuning(mode):
    setup(mode); R = import_revision(mode)
    R.part_tuning()


def step_leakage(mode):
    b = setup(mode)
    sys.path.insert(0, HERE)
    import leakage_and_scaling as L
    L.make_prep = fold_make_prep
    from scipy.stats import t as t_dist
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    if mode == "quick": L.QUICK = True
    cap = 2000 if mode == "quick" else 15000
    seeds = [42, 43] if mode == "quick" else list(range(42, 52))

    def pick_by_inner_cv(model, X, y, cat, prep_all, seed):
        scores = []
        inner = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
        cache = []
        for tr, va in inner:
            if prep_all: cache.append((X[tr], X[va], tr, va))
            else:
                pipe = Pipeline([("p", FoldPrep(tuple(cat))), ("s", HalfSelect())])
                cache.append((pipe.fit_transform(X.iloc[tr], y[tr]), pipe.transform(X.iloc[va]), tr, va))
        for kw in L.GRID[model]:
            scores.append(np.mean([roc_auc_score(y[va], L.FAST[model](**kw).fit(A, y[tr]).predict_proba(B)[:, 1]) for A, B, tr, va in cache]))
        return L.GRID[model][int(np.argmax(scores))]

    def run(X, y, cat, model, protocol, seed):
        prep_all, tune_test, over = L.PROTOCOLS[protocol]
        if over: X, y = L.oversample(X, y)
        if prep_all:
            Xp = Pipeline([("p", FoldPrep(tuple(cat))), ("s", HalfSelect())]).fit_transform(X, y)
        aucs = []
        for tr, te in L.splits_for(y):
            if prep_all: Xa, Xb = Xp[tr], Xp[te]
            else:
                pipe = Pipeline([("p", FoldPrep(tuple(cat))), ("s", HalfSelect())])
                Xa, Xb = pipe.fit_transform(X.iloc[tr], y[tr]), pipe.transform(X.iloc[te])
            fit = lambda kw: roc_auc_score(y[te], L.FAST[model](**kw).fit(Xa, y[tr]).predict_proba(Xb)[:, 1])
            if tune_test:
                aucs.append(max(fit(kw) for kw in L.GRID[model]))          # LEAK: chosen on the test fold
            else:
                src = Xp[tr] if prep_all else X.iloc[tr].reset_index(drop=True)
                aucs.append(fit(pick_by_inner_cv(model, src, y[tr], cat, prep_all, seed)))
        return float(np.mean(aucs))

    path = "leakage_matched_seeds.csv"
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["dataset"], r["model"], int(r["seed"]), r["protocol"]) for r in rows}
    loaders = [ld for ld in b.LOADERS if ld is not b.load_statlog]
    if mode == "quick": loaders = [b.load_cleveland, b.load_framingham]
    for ld in loaders:
        X, y, cat, log = ld(); name = log["dataset"]
        if len(y) > 5000 and len(y) > cap: X, y = b._cap(X, y, cap)
        for seed in seeds:
            L.SEED = seed
            for model in L.FAST:
                for protocol in L.PROTOCOLS:
                    if (name, model, seed, protocol) in done: continue
                    rows.append(dict(dataset=name, model=model, seed=seed, protocol=protocol, auc=run(X, y, cat, model, protocol, seed)))
                    save_csv(pd.DataFrame(rows), path)
            say(f"   {name}: seed {seed} done  ({time.strftime('%H:%M')})")
    D = pd.DataFrame(rows)
    W = D.pivot_table(index=["dataset", "model", "seed"], columns="protocol", values="auc")
    out = []
    for (name, model), g in W.groupby(level=["dataset", "model"]):
        for protocol in L.PROTOCOLS:
            d = (g[protocol] - g["clean"]).dropna().values; n = len(d)
            se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            h = t_dist.ppf(0.975, n - 1) * se if n > 1 else np.nan
            out.append(dict(dataset=name, model=model, protocol=protocol, seeds=n, auc_mean=g[protocol].mean(),
                            auc_sd=g[protocol].std(), inflation_mean=d.mean(), inflation_sd=d.std(ddof=1) if n > 1 else np.nan,
                            ci95_low=d.mean() - h, ci95_high=d.mean() + h))
    save_csv(pd.DataFrame(out), "leakage_matched_summary.csv")


# ------------------------------------------------------------------ computing experiments
def cpu_quota():
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max": return max(1, int(int(q) / int(p)))
    except Exception: pass
    return os.cpu_count() or 1


def make_timing_data(mode):
    path = "timing_data.pkl"
    if not os.path.exists(path):
        b = setup(mode)
        X, y, cat, _ = b.load_cardio()
        pd.to_pickle((X, y, cat), path + ".tmp"); os.replace(path + ".tmp", path)
    return os.path.abspath(path)


class PeakRAM:
    """Peak proportional set size (MB) of this process and all of its descendants (Linux)."""
    def __enter__(self):
        self.peak = 0.0; self.stop = False
        self.th = threading.Thread(target=self.loop, daemon=True); self.th.start(); return self

    @staticmethod
    def measure():
        parent = {}
        for d in os.listdir("/proc"):
            if d.isdigit():
                try: parent[int(d)] = int(open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()[1])
                except Exception: pass
        tree = {os.getpid()}; grew = True
        while grew:
            new = {p for p, pp in parent.items() if pp in tree} - tree; grew = bool(new); tree |= new
        kb = 0
        for p in tree:
            try:
                for line in open(f"/proc/{p}/smaps_rollup"):
                    if line.startswith("Pss:"): kb += int(line.split()[1]); break
            except Exception: pass
        return kb / 1024

    def loop(self):
        while not self.stop:
            try: self.peak = max(self.peak, self.measure())
            except Exception: pass
            time.sleep(0.25)

    def __exit__(self, *a):
        self.stop = True; self.th.join()


_W = {}


def _pool_init(path, model, threads, quick):
    warnings.filterwarnings("ignore")
    from sklearn.model_selection import RepeatedStratifiedKFold
    X, y, cat = pd.read_pickle(path)
    _W.update(X=X, y=y, cat=cat, model=model, threads=threads, quick=quick,
              splits=list(RepeatedStratifiedKFold(n_splits=4, n_repeats=4, random_state=42).split(X, y)))
    _make_estimator()          # import the library before timing starts


def _make_estimator():
    t, m, q = _W["threads"], _W["model"], _W["quick"]
    if m == "Random Forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=30 if q else 200, max_depth=12, n_jobs=t, random_state=42)
    if m == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=40 if q else 300, max_depth=4, tree_method="hist", n_jobs=t, random_state=42)
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=40 if q else 300, depth=6, verbose=0, thread_count=t,
                              allow_writing_files=False, random_seed=42)


def _pool_task(i):
    from sklearn.metrics import roc_auc_score
    X, y = _W["X"], _W["y"]; tr, te = _W["splits"][i]
    prep = FoldPrep(tuple(_W["cat"])).fit(X.iloc[tr])
    est = _make_estimator().fit(prep.transform(X.iloc[tr]).astype("float32"), y[tr])
    return float(roc_auc_score(y[te], est.predict_proba(prep.transform(X.iloc[te]).astype("float32"))[:, 1]))


def _pool_ready(_):
    time.sleep(0.5); return os.getpid()


def parallel_one(cfg):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    w = cfg["workers"]
    # ProcessPoolExecutor raises BrokenProcessPool if a worker dies (multiprocessing.Pool would hang)
    with ProcessPoolExecutor(w, mp_context=mp.get_context("spawn"), initializer=_pool_init,
                             initargs=(cfg["data"], cfg["model"], cfg["threads"], cfg["quick"])) as pool:
        ready, t_start = set(), time.time()
        while len(ready) < w:                      # start every worker before the clock starts
            ready |= set(pool.map(_pool_ready, range(w * 2), chunksize=1))
            if time.time() - t_start > 300: raise RuntimeError(f"only {len(ready)} of {w} workers started")
        with PeakRAM() as ram:
            t0 = time.perf_counter()
            aucs = list(pool.map(_pool_task, range(16), chunksize=1))
            secs = time.perf_counter() - t0
    print("RESULT " + json.dumps(dict(seconds=secs, peak_ram_mb=ram.peak, roc_auc=float(np.mean(aucs)))), flush=True)


def run_child(kind, cfg, env_extra):
    env = {**os.environ, **env_extra}
    r = subprocess.run([sys.executable, "-u", SCRIPT, kind, json.dumps(cfg)], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "): return json.loads(line[7:])
    raise RuntimeError(f"{kind} {cfg} failed:\n" + r.stdout[-3000:])


def step_parallel(mode):
    data = make_timing_data(mode)
    quick = mode == "quick"
    cores = min(16, cpu_quota())
    W = [w for w in [1, 2, 4, 8, 16] if w <= cores]
    if quick: W = [w for w in W if w <= 2]
    configs = sorted({(w, 1) for w in W} | {(w, max(1, cores // w)) for w in W})
    reps = 1 if quick else 5
    path = "parallel_runs.csv"
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["model"], int(r["workers"]), int(r["threads"]), int(r["repeat"])) for r in rows}
    for rep in range(1, reps + 1):
        for model in ["XGBoost", "Random Forest", "CatBoost"]:
            order = list(configs); np.random.RandomState(rep).shuffle(order)
            for w, t in order:
                if (model, w, t, rep) in done: continue
                env = {k: str(t) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]}
                env["CUDA_VISIBLE_DEVICES"] = "-1"
                res = run_child("_parallel", dict(workers=w, threads=t, model=model, data=data, quick=quick), env)
                rows.append(dict(model=model, workers=w, threads=t, repeat=rep, cores_available=cores, **res))
                save_csv(pd.DataFrame(rows), path)
                say(f"   repeat {rep}  {model:<14} {w:>2} workers x {t:>2} threads   {res['seconds']:8.1f} s   AUC {res['roc_auc']:.4f}   ({time.strftime('%H:%M')})")
    D = pd.DataFrame(rows)
    out = []
    for model, g in D.groupby("model"):
        base = g[(g.workers == 1) & (g.threads == 1)].seconds.mean()
        for (w, t), h in g.groupby(["workers", "threads"]):
            s = h.seconds
            out.append(dict(model=model, workers=w, threads_per_worker=t, cores_used=w * t, repeats=len(h),
                            time_mean_s=s.mean(), time_sd_s=s.std(), speedup_vs_sequential=base / s.mean(),
                            efficiency_pct=100 * base / s.mean() / (w * t), peak_ram_mb_mean=h.peak_ram_mb.mean(),
                            peak_ram_mb_sd=h.peak_ram_mb.std(), roc_auc=h.roc_auc.mean()))
    save_csv(pd.DataFrame(out), "parallel_summary.csv")


class PeakGPU:
    """Peak GPU memory (MB) as reported by nvidia-smi; stays empty if the driver does not report it."""
    def __enter__(self):
        self.peak = None; self.stop = False
        self.th = threading.Thread(target=self.loop, daemon=True); self.th.start(); return self

    def loop(self):
        while not self.stop:
            try:
                out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
                                              universal_newlines=True, stderr=subprocess.DEVNULL)
                v = [float(x) for x in out.split() if x.replace(".", "", 1).isdigit()]
                if v: self.peak = max(self.peak or 0, sum(v))
            except Exception: pass
            time.sleep(0.2)

    def __exit__(self, *a):
        self.stop = True; self.th.join()


def gpu_one(cfg):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    X, y, cat = pd.read_pickle(cfg["data"])
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
    prep = FoldPrep(tuple(cat)).fit(X.iloc[tr])
    Xa, Xb = prep.transform(X.iloc[tr]).astype("float32"), prep.transform(X.iloc[te]).astype("float32")
    ya, yb = y[tr], y[te]
    model, gpu, q, cores = cfg["model"], cfg["device"] == "GPU", cfg["quick"], cfg["cores"]
    tf_peak = None
    if model == "CNN":
        sys.path.insert(0, HERE)
        import tensorflow as tf
        for d in tf.config.list_physical_devices("GPU"):
            try: tf.config.experimental.set_memory_growth(d, True)
            except Exception: pass
        if gpu and not tf.config.list_physical_devices("GPU"): raise RuntimeError("TensorFlow does not see a GPU")
        import benchmark_v2 as b
        make = lambda warm=False: b.CNNClf(epochs=1 if (warm or q) else 10, patience=999)
    elif model == "XGBoost":
        from xgboost import XGBClassifier
        make = lambda warm=False: XGBClassifier(n_estimators=5 if warm else (40 if q else 300), max_depth=4, tree_method="hist",
                                                device="cuda" if gpu else "cpu", n_jobs=cores, random_state=42)
    else:
        from catboost import CatBoostClassifier
        extra = dict(task_type="GPU", devices="0") if gpu else dict(task_type="CPU")
        make = lambda warm=False: CatBoostClassifier(iterations=5 if warm else (40 if q else 300), depth=6, border_count=128, verbose=0,
                                                     thread_count=cores, allow_writing_files=False, random_seed=42, **extra)
    make(warm=True).fit(Xa[:2000], ya[:2000])
    if model == "CNN" and gpu:
        try: tf.config.experimental.reset_memory_stats("GPU:0")
        except Exception: pass
    with PeakRAM() as ram, PeakGPU() as vram:
        t0 = time.perf_counter(); est = make().fit(Xa, ya); fit_s = time.perf_counter() - t0
    t0 = time.perf_counter(); p = est.predict_proba(Xb)[:, 1]; pred_s = time.perf_counter() - t0
    if model == "CNN" and gpu:
        try: tf_peak = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2**20
        except Exception: pass
    peak_gpu = tf_peak if tf_peak is not None else (vram.peak if gpu else None)
    print("RESULT " + json.dumps(dict(fit_s=fit_s, predict_s=pred_s, roc_auc=float(roc_auc_score(yb, p)),
                                      peak_ram_mb=ram.peak, peak_gpu_mb=peak_gpu)), flush=True)


def step_gpu(mode):
    data = make_timing_data(mode)
    quick = mode == "quick"
    reps = 1 if quick else 5
    cores = min(16, cpu_quota())
    path = "cpu_gpu_runs.csv"
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["model"], r["device"], int(r["repeat"])) for r in rows}
    errors = []
    for rep in range(1, reps + 1):
        for model in ["XGBoost", "CatBoost", "CNN"]:
            for device in ["CPU", "GPU"]:
                if (model, device, rep) in done: continue
                env = {} if device == "GPU" else {"CUDA_VISIBLE_DEVICES": "-1"}
                try:
                    res = run_child("_gpu", dict(model=model, device=device, data=data, quick=quick, cores=cores), env)
                except Exception as e:
                    errors.append(str(e)); say(f"   {model} {device} FAILED:\n{e}"); continue
                rows.append(dict(model=model, device=device, repeat=rep, **res))
                save_csv(pd.DataFrame(rows), path)
                say(f"   repeat {rep}  {model:<9} {device}   fit {res['fit_s']:7.2f} s   AUC {res['roc_auc']:.4f}   ({time.strftime('%H:%M')})")
    D = pd.DataFrame(rows)
    if len(D):
        S = D.groupby(["model", "device"]).agg(repeats=("fit_s", "count"), fit_mean_s=("fit_s", "mean"), fit_sd_s=("fit_s", "std"),
              predict_mean_s=("predict_s", "mean"), roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
              peak_ram_mb=("peak_ram_mb", "mean"), peak_gpu_mb=("peak_gpu_mb", "mean")).reset_index()
        cpu = S[S.device == "CPU"].set_index("model").fit_mean_s
        S["speedup_vs_cpu"] = S.model.map(cpu) / S.fit_mean_s
        save_csv(S, "cpu_gpu_summary.csv")
    if errors: raise RuntimeError(f"{len(errors)} CPU/GPU runs failed (messages above); the others were saved")


# ------------------------------------------------------------------ orchestration
def package(mode, workdir):
    zpath = os.path.join(HERE, f"ccpe_{'quick' if mode == 'quick' else 'results'}.zip")
    with zipfile.ZipFile(zpath + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(workdir):
            for f in files:
                if f.endswith(".tmp") or f == "timing_data.pkl": continue
                full = os.path.join(root, f); z.write(full, os.path.relpath(full, workdir))
    os.replace(zpath + ".tmp", zpath)
    return zpath


def main():
    if len(sys.argv) < 2: sys.exit("Use: python -u ccpe_experiments.py quick   or   full")
    cmd = sys.argv[1]
    if cmd == "_parallel": return parallel_one(json.loads(sys.argv[2]))
    if cmd == "_gpu": return gpu_one(json.loads(sys.argv[2]))
    if cmd == "_step":
        step, mode = sys.argv[2], sys.argv[3]
        return globals()["step_" + step](mode)
    if cmd not in ("quick", "full"): sys.exit("Use: quick or full")
    workdir = os.path.join(HERE, "ccpe_quick" if cmd == "quick" else "ccpe_run")
    os.makedirs(workdir, exist_ok=True)
    for f in ["benchmark_v2.py", "leakage_and_scaling.py", "revision_experiments.py"]:
        if not os.path.exists(os.path.join(HERE, f)): sys.exit(f"{f} must be in the same folder as this script ({HERE})")
    status = {}
    for i, step in enumerate(STEPS, 1):
        marker = os.path.join(workdir, f".done_{step}")
        if os.path.exists(marker):
            status[step] = "OK"; say(f"[{i}/{len(STEPS)}] {step}: already done"); continue
        say(f"\n======== [{i}/{len(STEPS)}] {step}   started {time.strftime('%d %b %H:%M')} ========")
        t0 = time.time()
        rc = subprocess.call([sys.executable, "-u", SCRIPT, "_step", step, cmd], cwd=workdir)
        if rc == 0:
            open(marker, "w").close(); status[step] = "OK"
        else:
            status[step] = "FAILED"
        say(f"-------- {step}: {status[step]}   ({(time.time() - t0) / 60:.1f} min)")
        package(cmd, workdir)
    zpath = package(cmd, workdir)
    say("\n======== SUMMARY ========")
    for s, v in status.items(): say(f"   {s:<12} {v}")
    say(f"Results: {zpath}")
    say("ALL DONE" if all(v == "OK" for v in status.values()) else "FINISHED WITH ERRORS")


if __name__ == "__main__":
    main()
