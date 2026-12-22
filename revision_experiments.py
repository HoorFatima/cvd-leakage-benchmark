# =====================================================================
# revision_experiments.py
# Additional experiments for the revised manuscript.
# Put it in the same folder as benchmark_v2.py, leakage_and_scaling.py and results_v2/.
#
#   python -u revision_experiments.py quick     smoke test of every part (small budgets)
#   python -u revision_experiments.py main      parts 1-5
#   python -u revision_experiments.py tuning    part 6 (the slow one)
#   python -u revision_experiments.py external  or any single part by name
#
#   1 external   all 6 hospital pairs: calibration, recalibration, paired bootstrap, net benefit
#   2 splines    logistic regression with restricted cubic splines, same outer folds as main benchmark
#   3 subgroups  sex / age / race performance from the saved out-of-fold predictions (no retraining)
#   4 noise      negative control repeated with 100 independent noise datasets
#   5 leakage    clean vs. combined-leakage AUC over 10 seeds (uncertainty for Figure 3)
#   6 tuning     6 vs. 30 search iterations, 3 seeds, on Kaggle / Framingham / Cleveland
#
# Results go to results_revision/ (quick: results_revision_quick/). Nothing in results_v2/ or
# results_leakage_scaling/ is modified. Finished work is saved as it goes: run the same
# command again after an interruption and it continues where it stopped.
# =====================================================================
import os, sys, pickle, tarfile, traceback, itertools
import numpy as np, pandas as pd
import benchmark_v2 as b
import leakage_and_scaling as L
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from scipy.stats import loguniform, t as t_dist

MODE = sys.argv[1] if len(sys.argv) > 1 else "main"
QUICK = MODE == "quick"
OUT = "results_revision_quick" if QUICK else "results_revision"
V2 = os.environ.get("CVD_V2_RESULTS", "results_v2")
os.makedirs(OUT, exist_ok=True)

N_BOOT = 100 if QUICK else 2000
N_BOOT_SUB = 50 if QUICK else 500
N_NOISE = 2 if QUICK else 100
LEAK_SEEDS = [42] if QUICK else list(range(42, 52))
TUNE_SEEDS = [42] if QUICK else [42, 43, 44]
BUDGETS = [2, 3] if QUICK else [6, 30]
if QUICK:
    b.N_ITER = 2
    L.CAP_BIG = 2000


def say(msg): print(msg, flush=True)


def save(df, name):
    """Write via a temporary file so an interruption never leaves a half-written result."""
    path = f"{OUT}/{name}"
    df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)


_cache = {}
def load(loader):
    if loader.__name__ not in _cache:
        res = loader(); log = res[3]
        ref = pd.read_csv(f"{V2}/preprocessing_summary.csv").set_index("dataset").loc[log["dataset"]]
        if int(ref.final_rows) != log["final_rows"] or int(ref.n_features) != log["n_features"] \
                or abs(float(ref.prevalence) - log["prevalence"]) > 1e-3:
            raise RuntimeError(f"{log['dataset']}: loaded {log['final_rows']} rows / {log['n_features']} features, but your "
                               f"paper used {int(ref.final_rows)} / {int(ref.n_features)}. Wrong data file picked up?")
        _cache[loader.__name__] = res
    return _cache[loader.__name__]


# ------------------------------ helpers -------------------------------
def logit(p):
    q = np.clip(p, 1e-6, 1 - 1e-6); return np.log(q / (1 - q))


def sigmoid(z): return 1 / (1 + np.exp(-z))


def cal_in_the_large(y, p):
    """Intercept of a logistic model with the logit of p as offset (slope fixed at 1)."""
    lp = logit(p); a = 0.0
    for _ in range(100):
        q = sigmoid(lp + a)
        step = float(np.clip((y - q).sum() / max((q * (1 - q)).sum(), 1e-9), -1, 1)); a += step
        if abs(step) < 1e-9: break
    return a


def cal_slope(y, p):
    return b.cal_slope_int(y, p)[0]


def boot_indices(y, n, seed=42):
    rng = np.random.RandomState(seed); out = []
    while len(out) < n:
        i = rng.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): out.append(i)
    return out


def sens_spec(y, p, thr):
    yh = p >= thr
    return float(yh[y == 1].mean()), float((~yh[y == 0]).mean())


def corrected(d, n_train, n_test):
    """Mean difference with Nadeau-Bengio corrected 90% and 95% intervals."""
    d = np.asarray(d); k = len(d); m = d.mean()
    se = np.sqrt((1 / k + n_test / n_train) * d.var(ddof=1))
    t90, t95 = t_dist.ppf(0.95, k - 1), t_dist.ppf(0.975, k - 1)
    return dict(mean_diff=m, ci90_low=m - t90 * se, ci90_high=m + t90 * se,
                ci95_low=m - t95 * se, ci95_high=m + t95 * se, p=b.nadeau_bengio(d, n_train, n_test))


# --------------------- 1. external validation -------------------------
def recalibrated(y, p, method, repeats):
    """Recalibrate on 4/5 of the target hospital, predict the held-out 1/5."""
    res = []
    for r in range(repeats):
        out = np.zeros(len(y))
        for a, c in StratifiedKFold(5, shuffle=True, random_state=42 + r).split(p.reshape(-1, 1), y):
            if method == "intercept":
                out[c] = sigmoid(logit(p[c]) + cal_in_the_large(y[a], p[a]))
            else:
                m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p[a]).reshape(-1, 1), y[a])
                out[c] = m.predict_proba(logit(p[c]).reshape(-1, 1))[:, 1]
        res.append((brier_score_loss(y, out), cal_in_the_large(y, out), cal_slope(y, out)))
    return np.mean(res, 0)


def part_external():
    sites = [b.load_cleveland, b.load_hungarian, b.load_va]
    pairs = list(itertools.permutations(sites, 2))
    if QUICK: pairs = pairs[:1]
    for la, lb in pairs:
        (Xa, ya, ca, ga), (Xb, yb, _, gb) = load(la), load(lb)
        src, dst = ga["dataset"], gb["dataset"]
        tag = f"external_{b.safe(src)}__to__{b.safe(dst)}"
        if os.path.exists(f"{OUT}/{tag}.csv"): say(f"   {src} -> {dst}: already done"); continue
        say(f"   {src} -> {dst}")
        cols = [c for c in Xa.columns if c in Xb.columns]; cat = [c for c in ca if c in cols]
        Xs, Xt = Xa[cols], Xb[cols]
        prep = b.make_prep(pd.concat([Xs, Xt]), cat).fit(Xs)
        F = b.fit_all(prep.transform(Xs).astype("float32"), ya, Xs, cat)
        P, _ = b.predict_all(F, prep.transform(Xt).astype("float32"))
        P = {m: np.asarray(p, dtype="float64") for m, p in P.items()}
        idx = boot_indices(yb, N_BOOT)
        boots = {m: np.array([roc_auc_score(yb[i], P[m][i]) for i in idx]) for m in b.MODELS}
        rows, nb = [], []
        for m in b.MODELS:
            p = P[m]; se, sp = sens_spec(yb, p, F.thr[m])
            lo, hi = np.percentile(boots[m], [2.5, 97.5])
            row = dict(train_on=src, test_on=dst, model=m, n_test=len(yb), events=int(yb.sum()),
                       n_shared_features=len(cols), auc=roc_auc_score(yb, p), auc_low=lo, auc_high=hi,
                       pr_auc=average_precision_score(yb, p), brier=brier_score_loss(yb, p),
                       cal_slope=cal_slope(yb, p), cal_in_the_large=cal_in_the_large(yb, p),
                       observed_expected=yb.mean() / p.mean(), source_threshold=F.thr[m],
                       sensitivity=se, specificity=sp)
            if m != "Logistic Regression":
                dif = boots[m] - boots["Logistic Regression"]
                row.update(auc_diff_vs_lr=row["auc"] - roc_auc_score(yb, P["Logistic Regression"]),
                           diff_low=np.percentile(dif, 2.5), diff_high=np.percentile(dif, 97.5))
            for method in ["intercept", "slope_intercept"]:
                br, citl, sl = recalibrated(yb, p, method, 2 if QUICK else 20)
                row.update({f"{method}_brier": br, f"{method}_cal_in_the_large": citl, f"{method}_cal_slope": sl})
            rows.append(row)
            for thr in [0.10, 0.20, 0.30, 0.40, 0.50]:
                nb.append(dict(train_on=src, test_on=dst, model=m, threshold=thr,
                               net_benefit=float(b.net_benefit(yb, p, [thr])[0]),
                               treat_all=float(yb.mean() - (1 - yb.mean()) * thr / (1 - thr))))
        save(pd.DataFrame(nb), tag.replace("external_", "external_netbenefit_") + ".csv")
        save(pd.DataFrame(dict(y=yb, **P)), tag.replace("external_", "external_predictions_") + ".csv")
        save(pd.DataFrame(rows), f"{tag}.csv")      # written last: marks this pair as finished


# ------------- 2. logistic regression with cubic splines --------------
class RestrictedCubicSpline(BaseEstimator, TransformerMixin):
    """Harrell's restricted cubic spline basis. Knots are learned in fit(), i.e. on training data.
    Columns with 10 or fewer distinct values stay linear."""
    def fit(self, X, y=None):
        X = np.asarray(X, float); self.knots_ = []
        for j in range(X.shape[1]):
            v = X[:, j]; k = None
            if len(np.unique(v)) > 10:
                k = np.unique(np.quantile(v, [0.05, 0.35, 0.65, 0.95]))
                if len(k) < 3: k = None
            self.knots_.append(k)
        return self

    def transform(self, X):
        X = np.asarray(X, float); out = []
        for j, k in enumerate(self.knots_):
            v = X[:, j]; out.append(v)
            if k is None: continue
            cube = lambda u: np.maximum(u, 0) ** 3
            scale = (k[-1] - k[0]) ** 2
            for i in range(len(k) - 2):
                term = (cube(v - k[i]) - cube(v - k[-2]) * (k[-1] - k[i]) / (k[-1] - k[-2])
                        + cube(v - k[-1]) * (k[-2] - k[i]) / (k[-1] - k[-2]))
                out.append(term / scale)
        return np.column_stack(out)


def spline_pipe(X, cat):
    num = [c for c in X.columns if c not in cat]; t = []
    if num:
        t.append(("n", Pipeline([("i", SimpleImputer(strategy="median")), ("r", RestrictedCubicSpline()),
                                 ("s", StandardScaler())]), num))
    if cat:
        lv = [np.array(sorted(X[c].dropna().unique())) for c in cat]
        t.append(("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                                 ("o", OneHotEncoder(categories=lv, handle_unknown="ignore", sparse_output=False))]), cat))
    return Pipeline([("p", ColumnTransformer(t)), ("lr", LogisticRegression(max_iter=5000))])


def part_splines():
    ref = pd.read_csv(f"{V2}/cv_all_folds.csv")
    loaders = [ld for ld in b.LOADERS if ld is not b.load_statlog]
    if QUICK: loaders = [b.load_cleveland]
    for ld in loaders:
        X, y, cat, log = load(ld); name = log["dataset"]
        tag = f"splines_{b.safe(name)}.csv"
        if os.path.exists(f"{OUT}/{tag}"): say(f"   {name}: already done"); continue
        say(f"   {name}")
        big = len(y) > 5000
        cv = StratifiedKFold(b.N_FOLDS_BIG, shuffle=True, random_state=b.SEED) if big else \
             RepeatedStratifiedKFold(n_splits=5, n_repeats=b.REPEATS_SMALL, random_state=b.SEED)
        rows = []; osum = np.zeros(len(y)); ocnt = np.zeros(len(y))
        for f, (a, c) in enumerate(cv.split(X, y), 1):
            Xa, ya = X.iloc[a], y[a]; it = b.strat_idx(ya, b.TUNE_MAX_ROWS)
            est = spline_pipe(X, cat)
            rs = RandomizedSearchCV(est, {"lr__C": loguniform(1e-3, 1e2)}, n_iter=b.N_ITER, scoring="roc_auc",
                                    cv=StratifiedKFold(b.INNER_CV, shuffle=True, random_state=b.SEED),
                                    random_state=b.SEED, refit=False).fit(Xa.iloc[it], ya[it])
            fitted = clone(est).set_params(**rs.best_params_).fit(Xa, ya)
            p = fitted.predict_proba(X.iloc[c])[:, 1]; osum[c] += p; ocnt[c] += 1
            r = ref[(ref.dataset == name) & (ref.fold == f)].set_index("model")
            if int(r.loc["Logistic Regression", "n_test"]) != len(c):
                raise RuntimeError(f"{name} fold {f}: folds do not match results_v2, so results cannot be paired")
            rows.append(dict(dataset=name, fold=f, n_train=len(a), n_test=len(c), auc_spline_lr=roc_auc_score(y[c], p),
                             auc_lr=r.loc["Logistic Regression", "roc_auc"], auc_hybrid=r.loc["Hybrid Ensemble", "roc_auc"]))
            say(f"      fold {f}  spline LR AUC={rows[-1]['auc_spline_lr']:.3f}")
        pred = osum / ocnt
        df = pd.DataFrame(rows)
        df["oof_cal_slope"] = cal_slope(y, pred); df["oof_brier"] = brier_score_loss(y, pred)
        save(df, tag)
    out = []
    for ld in loaders:
        name = load(ld)[3]["dataset"]; df = pd.read_csv(f"{OUT}/splines_{b.safe(name)}.csv")
        ntr, nte = int(df.n_train.iloc[0]), int(df.n_test.iloc[0])
        for label, d in [("Spline LR minus LR", df.auc_spline_lr - df.auc_lr),
                         ("Hybrid minus spline LR", df.auc_hybrid - df.auc_spline_lr)]:
            out.append(dict(dataset=name, comparison=label, auc_spline_lr=df.auc_spline_lr.mean(),
                            oof_cal_slope=df.oof_cal_slope.iloc[0], oof_brier=df.oof_brier.iloc[0], **corrected(d, ntr, nte)))
    save(pd.DataFrame(out), "splines_summary.csv")


# -------------------------- 3. subgroups ------------------------------
def groups_for(name, X):
    def age_years(v): return np.where(v < 50, "<50", np.where(v < 65, "50-64", "65+"))
    g = {}
    if name == "Kaggle Cardio":
        g["sex"] = np.where(X.gender.values == 2, "Male", "Female"); g["age"] = age_years(X.age_years.values)
    elif name == "Framingham":
        g["sex"] = np.where(X.male.values == 1, "Male", "Female"); g["age"] = age_years(X.age.values)
    elif name == "BRFSS 2015":      # Age is coded 1 (18-24) to 13 (80+); 7 = 50-54, 10 = 65-69
        g["sex"] = np.where(X.Sex.values == 1, "Male", "Female")
        g["age"] = np.where(X.Age.values < 7, "<50", np.where(X.Age.values < 10, "50-64", "65+"))
    elif name == "BRFSS 2020":      # AgeCategory is coded 0 (18-24) to 12 (80+)
        g["sex"] = np.where(X.Sex.values == 1, "Male", "Female")
        g["age"] = np.where(X.AgeCategory.values < 6, "<50", np.where(X.AgeCategory.values < 9, "50-64", "65+"))
        races = np.array(["American Indian/Alaskan Native", "Asian", "Black", "Hispanic", "Other", "White"])
        g["race"] = races[X.Race.values.astype(int)]
    return g


def part_subgroups():
    ref = pd.read_csv(f"{V2}/cv_all_folds.csv")
    loaders = [b.load_cardio, b.load_brfss2015, b.load_brfss2020, b.load_framingham]
    if QUICK: loaders = [b.load_framingham]
    for ld in loaders:
        X, y, cat, log = load(ld); name = log["dataset"]
        tag = f"subgroups_{b.safe(name)}.csv"
        if os.path.exists(f"{OUT}/{tag}"): say(f"   {name}: already done"); continue
        say(f"   {name}")
        with open(f"{V2}/ckpt_{b.safe(name)}.pkl", "rb") as fh: ck = pickle.load(fh)
        if len(ck["y"]) != len(y) or not np.array_equal(ck["y"], y):
            raise RuntimeError(f"{name}: reloaded outcome does not match the saved checkpoint")
        rows = []
        for var, lab in groups_for(name, X).items():
            for level in sorted(np.unique(lab)):
                k = lab == level; yy = y[k]; ev = int(yy.sum()); ok = min(ev, len(yy) - ev) >= 30
                idx = boot_indices(yy, N_BOOT_SUB) if ok else []
                for m in ["Logistic Regression", "XGBoost", "CatBoost", "Hybrid Ensemble"]:
                    row = dict(dataset=name, variable=var, group=level, model=m, n=int(k.sum()), events=ev)
                    if ok:
                        p = np.asarray(ck["oof"][m], dtype="float64")[k]
                        a = [roc_auc_score(yy[i], p[i]) for i in idx]
                        thr = ref[(ref.dataset == name) & (ref.model == m)].threshold.mean()
                        se, sp = sens_spec(yy, p, thr)
                        row.update(auc=roc_auc_score(yy, p), auc_low=np.percentile(a, 2.5), auc_high=np.percentile(a, 97.5),
                                   cal_slope=cal_slope(yy, p), observed_expected=yy.mean() / p.mean(),
                                   threshold=thr, sensitivity=se, specificity=sp)
                    else:
                        row["note"] = "not evaluated: fewer than 30 events or non-events"
                    rows.append(row)
        save(pd.DataFrame(rows), tag)


# ------------------- 4. repeated negative control ---------------------
def part_noise():
    loaders = [b.load_cleveland, b.load_hungarian, b.load_va, b.load_statlog]
    if QUICK: loaders = [b.load_cleveland]
    path = f"{OUT}/noise_replicates.csv"
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["dataset"], int(r["replicate"])) for r in rows}
    seed0 = L.SEED
    try:
        for ld in loaders:
            _, y, _, log = load(ld); name = log["dataset"]
            for rep in range(N_NOISE):
                if (name, rep) in done: continue
                rng = np.random.RandomState(1000 + rep); L.SEED = 1000 + rep
                Xn = pd.DataFrame(rng.randn(len(y), 300), columns=[f"noise{i}" for i in range(300)])
                yp = rng.permutation(y)
                for model in ["Logistic Regression", "Random Forest"]:
                    for proto in ["clean", "leak_prep_select"]:
                        d = L.run_protocol(Xn, yp, [], model, proto, k=20)
                        rows.append(dict(dataset=name, replicate=rep, model=model, protocol=proto, auc=d.auc.mean()))
                save(pd.DataFrame(rows), "noise_replicates.csv")
                say(f"   {name}: replicate {rep + 1}/{N_NOISE}")
    finally:
        L.SEED = seed0
    s = pd.DataFrame(rows).groupby(["dataset", "model", "protocol"]).auc.agg(
        replicates="count", mean="mean", sd="std", p2_5=lambda v: v.quantile(.025), median="median",
        p97_5=lambda v: v.quantile(.975), min="min", max="max").reset_index()
    save(s, "noise_summary.csv")


# -------------- 5. leakage effect with uncertainty --------------------
def part_leakage():
    loaders = [ld for ld in b.LOADERS if ld is not b.load_statlog]
    if QUICK: loaders = [b.load_cleveland]
    path = f"{OUT}/leakage_seeds.csv"
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["dataset"], r["model"], int(r["seed"])) for r in rows}
    seed0 = L.SEED
    try:
        for ld in loaders:
            X, y, cat, log = load(ld); name = log["dataset"]
            if len(y) > 5000 and len(y) > L.CAP_BIG: X, y = b._cap(X, y, L.CAP_BIG)
            for seed in LEAK_SEEDS:
                for model in L.FAST:
                    if (name, model, seed) in done: continue
                    L.SEED = seed
                    clean = L.run_protocol(X, y, cat, model, "clean").auc.mean()
                    leaky = L.run_protocol(X, y, cat, model, "leak_all_combined").auc.mean()
                    rows.append(dict(dataset=name, model=model, seed=seed, auc_clean=clean, auc_leaky=leaky, inflation=leaky - clean))
                    save(pd.DataFrame(rows), "leakage_seeds.csv")
                say(f"   {name}: seed {seed} done")
    finally:
        L.SEED = seed0
    g = pd.DataFrame(rows).groupby(["dataset", "model"])
    s = g[["auc_clean", "auc_leaky", "inflation"]].agg(["mean", "std", "min", "max"])
    s.columns = ["_".join(c) for c in s.columns]
    save(s.reset_index(), "leakage_summary.csv")


# ----------------- 6. tuning-budget and seed sensitivity --------------
def part_tuning():
    loaders = [b.load_cardio, b.load_framingham, b.load_cleveland]
    if QUICK: loaders = [b.load_cleveland]
    path = f"{OUT}/tuning_folds.csv"
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["dataset"], int(r["seed"]), int(r["fold"]), int(r["n_iter"])) for r in rows}
    seed0, iter0, spaces0 = b.SEED, b.N_ITER, b.spaces
    try:
        for ld in loaders:
            X, y, cat, log = load(ld); name = log["dataset"]
            for seed in TUNE_SEEDS:
                b.SEED = seed
                def seeded_spaces(seed=seed):
                    sp = spaces0(); sp["CNN"][0].set_params(seed=seed); return sp
                b.spaces = seeded_spaces
                splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
                if QUICK: splits = splits[:1]
                for f, (a, c) in enumerate(splits, 1):
                    for budget in BUDGETS:
                        if (name, seed, f, budget) in done: continue
                        say(f"   {name}  seed {seed}  fold {f}/5  {budget} iterations")
                        b.N_ITER = budget
                        prep = b.make_prep(X, cat).fit(X.iloc[a])
                        F = b.fit_all(prep.transform(X.iloc[a]).astype("float32"), y[a], X.iloc[a], cat)
                        P, _ = b.predict_all(F, prep.transform(X.iloc[c]).astype("float32"))
                        rows.extend(dict(dataset=name, seed=seed, fold=f, n_iter=budget, model=m,
                                         n_train=len(a), n_test=len(c), auc=roc_auc_score(y[c], P[m])) for m in b.MODELS)
                        save(pd.DataFrame(rows), "tuning_folds.csv")
    finally:
        b.SEED, b.N_ITER, b.spaces = seed0, iter0, spaces0
    df = pd.DataFrame(rows)
    per_seed = df.groupby(["dataset", "n_iter", "model", "seed"]).auc.mean()
    s = per_seed.groupby(["dataset", "n_iter", "model"]).agg(["mean", "std", "min", "max"]).reset_index()
    save(s, "tuning_summary.csv")
    w = df.pivot_table(index=["dataset", "n_iter", "seed", "fold", "n_train", "n_test"], columns="model", values="auc").reset_index()
    out = []
    for (name, budget, seed), g in w.groupby(["dataset", "n_iter", "seed"]):
        d = g["Hybrid Ensemble"] - g["Logistic Regression"]
        row = dict(dataset=name, n_iter=budget, seed=seed, folds=len(g))
        if len(g) > 1: row.update(corrected(d, int(g.n_train.iloc[0]), int(g.n_test.iloc[0])))
        else: row["mean_diff"] = d.mean()
        out.append(row)
    save(pd.DataFrame(out), "tuning_hybrid_vs_lr.csv")


# -------------------------------- MAIN --------------------------------
PARTS = {"external": part_external, "splines": part_splines, "subgroups": part_subgroups,
         "noise": part_noise, "leakage": part_leakage, "tuning": part_tuning}

if __name__ == "__main__":
    if MODE == "quick": todo = list(PARTS)
    elif MODE == "main": todo = ["external", "splines", "subgroups", "noise", "leakage"]
    elif MODE in PARTS: todo = [MODE]
    else: sys.exit(f"Unknown option '{MODE}'. Use: quick, main, {', '.join(PARTS)}")
    status = {}
    for part in todo:
        say(f"\n======== {part} ========")
        try:
            PARTS[part](); status[part] = "OK"
        except Exception:
            traceback.print_exc(); sys.stderr.flush(); status[part] = "FAILED (see the error above)"
    with tarfile.open(f"{OUT}.tar.gz", "w:gz") as tar: tar.add(OUT)
    say("\n======== SUMMARY ========")
    for part, st in status.items(): say(f"   {part:<10} {st}")
    say(f"Results are in {OUT}/ and packaged as {OUT}.tar.gz")
    say("FINISHED" if all(v == "OK" for v in status.values()) else "FINISHED WITH ERRORS")
