# =====================================================================
# benchmark_v2.py  -  leakage-free multi-dataset CVD benchmark (v2)
#
# New vs v1:
#  * 2 modern, large, independent datasets (BRFSS 2015, BRFSS 2020) + Framingham
#  * Statlog (overlaps Cleveland) kept but EXCLUDED from headline statistics
#  * NESTED tuning: every model gets the same random-search budget (N_ITER x INNER_CV)
#  * imbalance-aware: thresholds learned on TRAIN-ONLY out-of-fold predictions,
#    metrics = AUC, PR-AUC, balanced accuracy (+ majority-class baseline accuracy)
#  * calibration (Brier, ECE, slope/intercept) + decision-curve analysis
#  * clinical baselines: in-fold "classic risk factor" logistic regression for every
#    dataset, and the D'Agostino-2008 Framingham score for the Framingham data
#  * Friedman + Nemenyi critical difference over headline datasets
#  * cost columns (tuning time, final fit time, inference time)
#  * checkpointing: finished datasets are cached in OUT/ckpt_*.pkl (safe to re-run)
#
# Colab:  !pip -q install -U xgboost catboost shap kagglehub
# Run:    !python benchmark_v2.py          (set QUICK=True first as a smoke test)
# =====================================================================
import os, json, time, glob, random, warnings, itertools, pickle, platform, types
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, friedmanchisquare, rankdata, spearmanr, loguniform, t as t_dist
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import (StratifiedKFold, RepeatedStratifiedKFold, train_test_split,
                                     RandomizedSearchCV, cross_val_predict)
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (precision_score, f1_score, roc_auc_score, average_precision_score,
                             brier_score_loss, confusion_matrix, roc_curve)
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import tensorflow as tf
from tensorflow.keras import layers, callbacks
import shap

warnings.filterwarnings("ignore"); tf.get_logger().setLevel("ERROR")

# ------------------------------ CONFIG -------------------------------
SEED = 42
QUICK = False               # smoke test: tiny budgets, finishes in minutes
N_FOLDS_BIG = 5             # outer folds for datasets with > 5000 rows (raise to 10 if time allows)
REPEATS_SMALL = 2           # small datasets: 5-fold x 2 repeats = 10 outer folds
N_ITER = 6                  # random-search iterations per model (SAME for every model)
INNER_CV = 3
TUNE_MAX_ROWS = 4000        # tuning uses at most this many rows of the training fold
THR_MAX_ROWS = 15000        # rows used for out-of-fold threshold selection
MAX_ROWS_BIG = 40000        # stratified cap for BRFSS (full data is 250k-320k rows)
USE_CLASS_WEIGHT = False    # True = class-weighted training. Default False because weights distort
                            # probabilities (hurts calibration/decision curves); imbalance is handled by
                            # train-only threshold selection + AUC/PR-AUC/balanced accuracy instead.
SHAP_FOLDS = 3
OUT = os.environ.get("CVD_OUT", "results_v2")   # set CVD_OUT=/persistent/path/results_v2 to survive restarts
HEADLINE_EXCLUDE = ["UCI Statlog"]      # overlaps Cleveland -> not independent
KAGGLE_CARDIO = "cardio_train.csv"
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/"
UCI_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
            "oldpeak", "slope", "ca", "thal", "num"]
UCI_CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
MISSING_DROP = 0.60
if QUICK:
    N_FOLDS_BIG, REPEATS_SMALL, N_ITER, TUNE_MAX_ROWS, THR_MAX_ROWS, MAX_ROWS_BIG, SHAP_FOLDS = 3, 1, 2, 800, 3000, 6000, 2

os.makedirs(OUT, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "MLP", "XGBoost",
          "CatBoost", "CNN", "Hybrid Ensemble"]
ALLM = MODELS + ["Clinical LR"]


def safe(s): return s.replace(" ", "_").replace("'", "")


def strat_idx(y, n):
    if len(y) <= n: return np.arange(len(y))
    _, idx = train_test_split(np.arange(len(y)), test_size=n, stratify=y, random_state=SEED)
    return np.sort(idx)


# ------------------------ 1. DATASET LOADERS --------------------------
def _find(pat, slug):
    loc = glob.glob(pat)                                   # a local copy in the working dir wins
    if loc: return loc[0]
    import kagglehub
    p = kagglehub.dataset_download(slug)
    return glob.glob(os.path.join(p, "**", pat), recursive=True)[0]


def _finish(name, X, y, cat, log, dedup=True):
    d = X.copy(); d["__y"] = y
    if dedup:      # NOT used for survey data: identical answers there are different people
        n0 = len(d); d = d.drop_duplicates().reset_index(drop=True); log["duplicates_removed"] = n0 - len(d)
    y = d.pop("__y").values.astype(int); X = d
    miss = X.isna().mean(); drop = list(miss[miss > MISSING_DROP].index)
    X = X.drop(columns=drop); cat = [c for c in cat if c in X.columns]
    log.update(dataset=name, columns_dropped_for_missingness=drop, final_rows=len(X), n_features=X.shape[1],
               missing_pct_overall=round(100 * X.isna().mean().mean(), 2), prevalence=round(float(y.mean()), 4))
    return X, y, cat, log


def _cap(X, y, n):
    s = strat_idx(y, n); return X.iloc[s].reset_index(drop=True), y[s]


def load_cardio():
    path = KAGGLE_CARDIO if os.path.exists(KAGGLE_CARDIO) else _find("*.csv", "sulianova/cardiovascular-disease-dataset")
    df = pd.read_csv(path, sep=";").drop(columns=["id"], errors="ignore"); log = {"raw_rows": len(df)}
    df = df.drop_duplicates()
    ok = (df.ap_hi.between(70, 250) & df.ap_lo.between(40, 150) & (df.ap_hi > df.ap_lo)
          & df.height.between(120, 220) & df.weight.between(30, 200))
    log["implausible_removed"] = int((~ok).sum()); df = df[ok].reset_index(drop=True)
    if QUICK: df = df.sample(8000, random_state=SEED).reset_index(drop=True)
    d = df.copy(); d["age_years"] = d.age / 365.25; d = d.drop(columns="age")
    d["bmi"] = d.weight / (d.height / 100) ** 2; d["map"] = (d.ap_hi + 2 * d.ap_lo) / 3
    d["pulse_pressure"] = d.ap_hi - d.ap_lo; d["bp_ratio"] = d.ap_hi / d.ap_lo
    d["metabolic_risk"] = d.cholesterol + d.gluc; d["lifestyle_risk"] = d.smoke + d.alco + (1 - d.active)
    y = d.pop("cardio").values
    return _finish("Kaggle Cardio", d, y, ["gender", "cholesterol", "gluc", "smoke", "alco", "active"], log)


def _uci_site(site, label):
    df = pd.read_csv(f"{UCI}heart-disease/processed.{site}.data", header=None, names=UCI_COLS, na_values="?")
    log = {"raw_rows": len(df), "zero_coded_missing": int(((df.chol == 0) | (df.trestbps == 0)).sum())}
    df.loc[df.chol == 0, "chol"] = np.nan; df.loc[df.trestbps == 0, "trestbps"] = np.nan
    y = (df.pop("num") > 0).astype(int).values
    return _finish(label, df, y, UCI_CAT, log)


def load_cleveland(): return _uci_site("cleveland", "UCI Cleveland")
def load_hungarian(): return _uci_site("hungarian", "UCI Hungarian")
def load_va():        return _uci_site("va", "UCI VA Long Beach")


def load_statlog():    # overlaps Cleveland: reported, but excluded from headline statistics
    df = pd.read_csv(f"{UCI}statlog/heart/heart.dat", sep=r"\s+", header=None, names=UCI_COLS)
    log = {"raw_rows": len(df)}; y = (df.pop("num") == 2).astype(int).values
    return _finish("UCI Statlog", df, y, UCI_CAT, log)


def load_framingham():
    df = pd.read_csv(_find("*.csv", "aasheesh200/framingham-heart-study-dataset")); log = {"raw_rows": len(df)}
    y = df.pop("TenYearCHD").values
    cat = ["male", "education", "currentSmoker", "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes"]
    return _finish("Framingham", df, y, cat, log)


def load_brfss2015():   # CDC BRFSS 2015, ~253k adults; target = self-reported CHD or MI
    df = pd.read_csv(_find("*BRFSS2015*.csv", "alexteboul/heart-disease-health-indicators-dataset"))
    log = {"raw_rows": len(df)}; y = df.pop("HeartDiseaseorAttack").values
    cat = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "Diabetes", "PhysActivity", "Fruits", "Veggies",
           "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"]
    X, y = _cap(df, y, MAX_ROWS_BIG); log["capped_to"] = len(y)
    return _finish("BRFSS 2015", X, y, cat, log, dedup=False)


def load_brfss2020():   # CDC BRFSS 2020 (Kaggle 'personal key indicators'), ~319k adults
    df = pd.read_csv(_find("*2020*.csv", "kamilpytlak/personal-key-indicators-of-heart-disease"))
    log = {"raw_rows": len(df)}; y = (df.pop("HeartDisease") == "Yes").astype(int).values
    for c in df.columns:
        if df[c].dtype == object and set(df[c].dropna().unique()) <= {"Yes", "No"}: df[c] = (df[c] == "Yes").astype(int)
    df["Sex"] = (df["Sex"] == "Male").astype(int)
    df["AgeCategory"] = df["AgeCategory"].astype("category").cat.codes      # lexicographic order == age order
    df["GenHealth"] = df["GenHealth"].map({"Poor": 0, "Fair": 1, "Good": 2, "Very good": 3, "Excellent": 4})
    for c in ["Race", "Diabetic"]: df[c] = df[c].astype("category").cat.codes
    cat = [c for c in ["Smoking", "AlcoholDrinking", "Stroke", "DiffWalking", "Sex", "PhysicalActivity", "Asthma",
                       "KidneyDisease", "SkinCancer", "Race", "Diabetic"] if c in df.columns]
    X, y = _cap(df, y, MAX_ROWS_BIG); log["capped_to"] = len(y)
    return _finish("BRFSS 2020", X, y, cat, log, dedup=False)


LOADERS = [load_cardio, load_brfss2015, load_brfss2020, load_framingham,
           load_cleveland, load_hungarian, load_va, load_statlog]
# classic risk-factor subset used by the in-fold "Clinical LR" baseline of every dataset
CLIN = {"Kaggle Cardio": ["age_years", "gender", "ap_hi", "cholesterol", "gluc", "smoke"],
        "Framingham": ["age", "male", "sysBP", "totChol", "currentSmoker", "diabetes", "BPMeds"],
        "BRFSS 2015": ["Age", "Sex", "HighBP", "HighChol", "Smoker", "Diabetes", "BMI"],
        "BRFSS 2020": ["AgeCategory", "Sex", "Smoking", "Diabetic", "BMI"]}
for _n in ["UCI Cleveland", "UCI Hungarian", "UCI VA Long Beach", "UCI Statlog"]:
    CLIN[_n] = ["age", "sex", "trestbps", "chol", "fbs"]


def dagostino_2008(X):
    """D'Agostino 2008 Framingham general-CVD 10-year risk. HDL is NOT in this dataset, so it is set to a
    sex-typical value (45 men / 55 women mg/dL): an APPROXIMATION. Endpoint (general CVD) also differs
    from the label (10-yr CHD). Verify coefficients against the paper before publishing."""
    d = X.copy()
    for c in ["age", "male", "sysBP", "totChol", "currentSmoker", "diabetes", "BPMeds"]: d[c] = d[c].fillna(d[c].median())
    ln = np.log; man = d.male.values == 1; hdl = np.where(man, 45.0, 55.0); tr = d.BPMeds.values == 1
    sbp_c_m = np.where(tr, 1.99881, 1.93303); sbp_c_w = np.where(tr, 2.82263, 2.76157)
    sm = (3.06117 * ln(d.age) + 1.12370 * ln(d.totChol) - 0.93263 * ln(hdl) + sbp_c_m * ln(d.sysBP)
          + 0.65451 * d.currentSmoker + 0.57367 * d.diabetes)
    sw = (2.32888 * ln(d.age) + 1.20904 * ln(d.totChol) - 0.70833 * ln(hdl) + sbp_c_w * ln(d.sysBP)
          + 0.52873 * d.currentSmoker + 0.69154 * d.diabetes)
    return np.where(man, 1 - 0.88936 ** np.exp(sm - 23.9802), 1 - 0.95012 ** np.exp(sw - 26.1931))


# ------------------------- 2. PREPROCESSING ---------------------------
def make_prep(X, cat):
    """Imputer + scaler + one-hot, FITTED INSIDE EACH TRAINING FOLD. One-hot levels come from unlabeled
    feature values only (keeps columns aligned across folds)."""
    num = [c for c in X.columns if c not in cat]; t = []
    if num: t.append(("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num))
    if cat:
        lv = [np.array(sorted(X[c].dropna().unique())) for c in cat]
        t.append(("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                                 ("o", OneHotEncoder(categories=lv, handle_unknown="ignore", sparse_output=False))]), cat))
    return ColumnTransformer(t)


def names_of(prep): return [n.split("__", 1)[1] for n in prep.get_feature_names_out()]


# ----------------------------- 3. MODELS ------------------------------
class CNNClf(ClassifierMixin, BaseEstimator):
    """sklearn-compatible 1-D CNN so it gets the SAME random-search budget as every other model."""
    def __init__(self, filters=32, dense=64, dropout=0.3, lr=1e-3, epochs=40, batch=0, patience=5,
                 balanced=False, seed=SEED):
        self.filters, self.dense, self.dropout, self.lr = filters, dense, dropout, lr
        self.epochs, self.batch, self.patience, self.balanced, self.seed = epochs, batch, patience, balanced, seed

    def fit(self, X, y):
        X = np.asarray(X, "float32"); y = np.asarray(y).astype(int)
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(self.seed)
        ep = 4 if QUICK else self.epochs
        Xa, Xv, ya, yv = train_test_split(X, y, test_size=0.15, stratify=y, random_state=self.seed)
        m = tf.keras.Sequential([layers.Input((X.shape[1], 1)),
            layers.Conv1D(self.filters, 3, padding="same", activation="relu"), layers.BatchNormalization(),
            layers.Conv1D(self.filters * 2, 3, padding="same", activation="relu"), layers.GlobalMaxPooling1D(),
            layers.Dense(self.dense, activation="relu"), layers.Dropout(self.dropout), layers.Dense(1, activation="sigmoid")])
        m.compile(optimizer=tf.keras.optimizers.Adam(self.lr), loss="binary_crossentropy", jit_compile=False)
        cw = None
        if self.balanced: cw = {0: len(y) / (2 * max((y == 0).sum(), 1)), 1: len(y) / (2 * max((y == 1).sum(), 1))}
        m.fit(Xa[..., None], ya, validation_data=(Xv[..., None], yv), epochs=ep, class_weight=cw,
              batch_size=self.batch or (32 if len(y) < 2000 else 256), verbose=0,
              callbacks=[callbacks.EarlyStopping(patience=self.patience, restore_best_weights=True)])
        self.model_, self.classes_ = m, np.array([0, 1]); return self

    def predict_proba(self, X):
        p = self.model_.predict(np.asarray(X, "float32")[..., None], verbose=0, batch_size=4096).ravel()
        return np.c_[1 - p, p]

    def predict(self, X): return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def spaces():
    cw = "balanced" if USE_CLASS_WEIGHT else None
    return {
        "Logistic Regression": (LogisticRegression(max_iter=3000, class_weight=cw), {"C": loguniform(1e-3, 1e2)}),
        "Decision Tree": (DecisionTreeClassifier(class_weight=cw, random_state=SEED),
                          {"max_depth": [3, 4, 6, 8, 12], "min_samples_leaf": [5, 10, 20, 50]}),
        "Random Forest": (RandomForestClassifier(class_weight=cw, n_jobs=-1, random_state=SEED),
                          {"n_estimators": [200, 400], "max_depth": [4, 6, 8, 12, None],
                           "min_samples_leaf": [2, 5, 10, 20], "max_features": ["sqrt", 0.5]}),
        "MLP": (MLPClassifier(early_stopping=True, validation_fraction=0.15, max_iter=300, random_state=SEED),
                {"hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)], "alpha": loguniform(1e-5, 1e-1),
                 "learning_rate_init": [1e-3, 3e-3]}),
        "XGBoost": (XGBClassifier(eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=SEED),
                    {"n_estimators": [100, 200, 400], "learning_rate": [0.02, 0.05, 0.1], "max_depth": [2, 3, 4, 6],
                     "subsample": [0.7, 0.9, 1.0], "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5, 10]}),
        "CatBoost": (CatBoostClassifier(verbose=0, random_seed=SEED, thread_count=-1, allow_writing_files=False,
                                        auto_class_weights="Balanced" if USE_CLASS_WEIGHT else None),
                     {"iterations": [100, 200, 400], "depth": [3, 4, 6], "learning_rate": [0.03, 0.05, 0.1],
                      "l2_leaf_reg": [1, 3, 10]}),
        "CNN": (CNNClf(balanced=USE_CLASS_WEIGHT),
                {"filters": [16, 32, 64], "dense": [16, 32, 64], "dropout": [0.1, 0.3, 0.5], "lr": [1e-3, 3e-3]})}


def youden_thr(y, p):
    fpr, tpr, th = roc_curve(y, p); return float(th[np.argmax(tpr - fpr)])


def fit_all(Xa, ya, raw, cat):
    """Nested tuning (inner CV on a subsample of the TRAIN fold), final fit on the whole train fold,
    Xa is the preprocessed train fold (used for the final fit only); raw is the same fold before
    preprocessing, so that tuning and thresholds refit preprocessing inside every inner split.
    and a train-only out-of-fold threshold per model. The test fold is never touched."""
    it, ih = strat_idx(ya, TUNE_MAX_ROWS), strat_idx(ya, THR_MAX_ROWS)
    inner = StratifiedKFold(INNER_CV, shuffle=True, random_state=SEED)
    F = types.SimpleNamespace(models={}, fit_s={}, tune_s={}, best={}, thr={}); oof = {}
    for name, (est, space) in spaces().items():
        if USE_CLASS_WEIGHT and name == "XGBoost":
            est.set_params(scale_pos_weight=(ya == 0).sum() / max((ya == 1).sum(), 1))
        pipe = Pipeline([("p", make_prep(raw, cat)),
                         ("f", FunctionTransformer(np.asarray, kw_args={"dtype": "float32"})), ("m", est)])
        t = time.perf_counter()
        rs = RandomizedSearchCV(pipe, {"m__" + k: v for k, v in space.items()}, n_iter=N_ITER, cv=inner,
                                scoring="roc_auc", random_state=SEED, n_jobs=1, refit=False,
                                error_score=np.nan).fit(raw.iloc[it], ya[it])
        best = {k[3:]: v for k, v in rs.best_params_.items()}
        F.tune_s[name] = time.perf_counter() - t; F.best[name] = best
        final = clone(est).set_params(**best)
        t = time.perf_counter(); final.fit(Xa, ya); F.fit_s[name] = time.perf_counter() - t; F.models[name] = final
        oof[name] = cross_val_predict(clone(pipe).set_params(**rs.best_params_), raw.iloc[ih], ya[ih], cv=inner,
                                      method="predict_proba")[:, 1]
    oof["Hybrid Ensemble"] = (oof["XGBoost"] + oof["CatBoost"] + oof["CNN"]) / 3
    for d in (F.fit_s, F.tune_s): d["Hybrid Ensemble"] = d["XGBoost"] + d["CatBoost"] + d["CNN"]
    F.thr = {m: youden_thr(ya[ih], oof[m]) for m in MODELS}
    return F


def predict_all(F, X):
    P, T = {}, {}
    for n, m in F.models.items():
        t = time.perf_counter(); P[n] = m.predict_proba(X)[:, 1]; T[n] = time.perf_counter() - t
    P["Hybrid Ensemble"] = (P["XGBoost"] + P["CatBoost"] + P["CNN"]) / 3
    T["Hybrid Ensemble"] = T["XGBoost"] + T["CatBoost"] + T["CNN"]
    return P, T


def fit_clinical(Xtr, ytr, cols, cat, Xref):
    cols = [c for c in cols if c in Xtr.columns]; cc = [c for c in cat if c in cols]
    pipe = Pipeline([("p", make_prep(Xref[cols], cc)), ("lr", LogisticRegression(max_iter=2000))])
    inner = StratifiedKFold(INNER_CV, shuffle=True, random_state=SEED)
    thr = youden_thr(ytr, cross_val_predict(clone(pipe), Xtr[cols], ytr, cv=inner, method="predict_proba")[:, 1])
    return pipe.fit(Xtr[cols], ytr), thr, cols


# ---------------------------- 4. METRICS ------------------------------
def metrics(y, p, thr):
    yh = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    rec = tp / (tp + fn) if tp + fn else 0.0; spec = tn / (tn + fp) if tn + fp else 0.0
    return dict(threshold=thr, accuracy=(tp + tn) / len(y), balanced_accuracy=(rec + spec) / 2,
                precision=precision_score(y, yh, zero_division=0), recall=rec, specificity=spec,
                f1=f1_score(y, yh, zero_division=0), roc_auc=roc_auc_score(y, p),
                pr_auc=average_precision_score(y, p), brier=brier_score_loss(y, p),
                majority_acc=max(y.mean(), 1 - y.mean()))


def ece(y, p, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((b == k).mean() * abs(y[b == k].mean() - p[b == k].mean()) for k in range(bins) if (b == k).any()))


def cal_slope_int(y, p):
    q = np.clip(p, 1e-6, 1 - 1e-6); z = np.log(q / (1 - q)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y); return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def net_benefit(y, p, pts):
    n = len(y); out = []
    for t in pts:
        yh = p >= t; out.append(((yh & (y == 1)).sum() - (yh & (y == 0)).sum() * t / (1 - t)) / n)
    return np.array(out)


def nadeau_bengio(d, n_train, n_test):
    k = len(d); v = np.var(d, ddof=1)
    return 1.0 if v == 0 else float(2 * t_dist.sf(abs(np.mean(d) / np.sqrt((1 / k + n_test / n_train) * v)), k - 1))


def boot_auc_ci(y, p, n=500):
    rng = np.random.RandomState(SEED); a = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) == 2: a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])


def pm(s): return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}"


# ------------------------------ 5. CV ---------------------------------
def run_cv(name, X, y, cat, clin):
    n = len(y); big = n > 5000
    cv = StratifiedKFold(N_FOLDS_BIG, shuffle=True, random_state=SEED) if big else \
         RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS_SMALL, random_state=SEED)
    osum = {m: np.zeros(n) for m in ALLM}; ocnt = np.zeros(n); rows, shap_vecs, best_log = [], [], []
    for f, (a, b) in enumerate(cv.split(X, y), 1):
        prep = make_prep(X, cat).fit(X.iloc[a])
        Xa, Xb = prep.transform(X.iloc[a]).astype("float32"), prep.transform(X.iloc[b]).astype("float32")
        F = fit_all(Xa, y[a], X.iloc[a], cat); P, T = predict_all(F, Xb)
        pipe, thr_c, ccols = fit_clinical(X.iloc[a], y[a], clin, cat, X)
        P["Clinical LR"] = pipe.predict_proba(X.iloc[b][ccols])[:, 1]; thr = {**F.thr, "Clinical LR": thr_c}
        for m in ALLM:
            osum[m][b] += P[m]
            rows.append(dict(dataset=name, model=m, fold=f, n_train=len(a), n_test=len(b),
                             tune_s=F.tune_s.get(m, np.nan), fit_s=F.fit_s.get(m, np.nan),
                             predict_s=T.get(m, np.nan), **metrics(y[b], P[m], thr[m])))
        ocnt[b] += 1; best_log.append(F.best)
        if len(shap_vecs) < SHAP_FOLDS:
            sv = shap.TreeExplainer(F.models["XGBoost"]).shap_values(Xb[:500]); shap_vecs.append(np.abs(sv).mean(0))
        print(f"   [{name}] fold {f}  Hybrid AUC={rows[-2]['roc_auc']:.3f}  (LR={rows[-9]['roc_auc']:.3f})", flush=True)
    st = [spearmanr(u, v)[0] for u, v in itertools.combinations(shap_vecs, 2)] if len(shap_vecs) > 1 else [np.nan]
    imp = pd.DataFrame({"feature": names_of(prep), "mean_abs_shap": np.mean(shap_vecs, 0),
                        "sd_across_folds": np.std(shap_vecs, 0)}).sort_values("mean_abs_shap", ascending=False)
    return pd.DataFrame(rows), {m: osum[m] / ocnt for m in ALLM}, imp, float(np.nanmean(st)), best_log


# ----------------- 6. CALIBRATION + DECISION CURVES -------------------
def calib_dca(name, y, oof):
    rows = []
    for m, p in oof.items():
        s, i = cal_slope_int(y, p)
        rows.append(dict(dataset=name, model=m, oof_auc=roc_auc_score(y, p), brier=brier_score_loss(y, p),
                         ece=ece(y, p), cal_slope=s, cal_intercept=i))
    show = [m for m in ["Logistic Regression", "XGBoost", "Hybrid Ensemble", "Clinical LR",
                        "D'Agostino 2008 (HDL imputed)"] if m in oof]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for m in show:
        fp, mp = calibration_curve(y, oof[m], n_bins=10, strategy="quantile"); ax[0].plot(mp, fp, marker="o", label=m)
    ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set(xlabel="Mean predicted risk", ylabel="Observed fraction",
                                                 title=f"{name}: calibration (out-of-fold)"); ax[0].legend(fontsize=7)
    prev = y.mean(); pts = np.linspace(0.01, 0.5 if prev > 0.3 else 0.3, 60)
    ax[1].plot(pts, prev - (1 - prev) * pts / (1 - pts), "gray", label="Treat all"); ax[1].axhline(0, color="k", lw=.8, label="Treat none")
    nbrows = []
    for m in show + [x for x in ["Random Forest"] if x in oof]:
        ax[1].plot(pts, net_benefit(y, oof[m], pts), label=m)
        for t in [0.05, 0.10, 0.20, 0.30]:
            if t <= pts[-1]: nbrows.append(dict(dataset=name, model=m, threshold=t, net_benefit=float(net_benefit(y, oof[m], [t])[0])))
    ax[1].set(xlabel="Threshold probability", ylabel="Net benefit", title=f"{name}: decision curve")
    ax[1].set_ylim(-0.02, max(prev, 0.05) * 1.1); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_calib_dca_{safe(name)}.png", dpi=300); plt.close(fig)
    return rows, nbrows


# --------------------- 7. RANKS, FRIEDMAN, NEMENYI --------------------
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def rank_analysis(cv, metric, tag):
    heads = [d for d in cv.dataset.unique() if d not in HEADLINE_EXCLUDE]
    A = cv[cv.dataset.isin(heads)].groupby(["dataset", "model"])[metric].mean().unstack()[ALLM]
    R = pd.DataFrame([rankdata(-r) for r in A.values], index=A.index, columns=ALLM); avg = R.mean().sort_values()
    k, N = len(ALLM), len(A); cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * N))
    info = dict(metric=metric, n_datasets=N, datasets=list(A.index), nemenyi_CD_0_05=float(cd))
    if N >= 3:
        s, p = friedmanchisquare(*[A[m].values for m in ALLM]); info.update(friedman_chi2=float(s), friedman_p=float(p))
    A.to_csv(f"{OUT}/{tag}_matrix.csv"); avg.to_csv(f"{OUT}/{tag}_average_ranks.csv", header=["avg_rank"])
    json.dump(info, open(f"{OUT}/{tag}_friedman_nemenyi.json", "w"), indent=2)
    fig, ax = plt.subplots(figsize=(7, 4)); avg[::-1].plot.barh(ax=ax)
    ax.set(xlabel=f"Average rank on {metric} (lower = better)", title=f"Nemenyi CD = {cd:.2f}  (models closer than CD are not significantly different)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_{tag}_ranks.png", dpi=300); plt.close(fig)
    return avg, info


# ------------------- 8. CROSS-SITE EXTERNAL VALIDATION ----------------
def cross_site(train, test):
    (Xa, ya, ca, _), (Xb, yb, cb, _) = train, test
    cols = [c for c in Xa.columns if c in Xb.columns]; cat = [c for c in ca if c in cols]
    Xa, Xb = Xa[cols], Xb[cols]; prep = make_prep(pd.concat([Xa, Xb]), cat).fit(Xa)
    F = fit_all(prep.transform(Xa).astype("float32"), ya, Xa, cat); P, _ = predict_all(F, prep.transform(Xb).astype("float32"))
    out = []
    for m in MODELS:
        lo, hi = boot_auc_ci(yb, P[m]); out.append(dict(model=m, ext_auc=roc_auc_score(yb, P[m]), ci95=f"[{lo:.3f},{hi:.3f}]",
                                                         ext_pr_auc=average_precision_score(yb, P[m]), n_test=len(yb), n_shared_features=len(cols)))
    return pd.DataFrame(out)


# -------------------------------- MAIN --------------------------------
def main():
    gpus = [d.name for d in tf.config.list_physical_devices("GPU")]
    json.dump(dict(python=platform.python_version(), tensorflow=tf.__version__, shap=shap.__version__,
                   cpu_count=os.cpu_count(), gpus=gpus, seed=SEED, N_ITER=N_ITER, INNER_CV=INNER_CV,
                   outer_big=N_FOLDS_BIG, repeats_small=REPEATS_SMALL, class_weight=USE_CLASS_WEIGHT),
              open(f"{OUT}/environment.json", "w"), indent=2)
    data, plog = {}, []
    for ld in LOADERS:
        try:
            X, y, cat, log = ld(); data[log["dataset"]] = (X, y, cat, log); plog.append(log)
            print(f"loaded {log['dataset']}: {log['final_rows']} rows, {log['n_features']} features, prevalence {log['prevalence']}")
        except Exception as e:
            print(f"SKIPPED {ld.__name__}: {e}")
    pd.DataFrame(plog).to_csv(f"{OUT}/preprocessing_summary.csv", index=False)

    res = {}
    for name, (X, y, cat, _) in data.items():
        ck = f"{OUT}/ckpt_{safe(name)}.pkl"
        if os.path.exists(ck):
            res[name] = pickle.load(open(ck, "rb")); print(f"\n=== {name}: resumed from checkpoint ==="); continue
        print(f"\n=== {name} (n={len(y)}) ===")
        cv, oof, imp, rho, best = run_cv(name, X, y, cat, CLIN[name])
        if name == "Framingham": oof["D'Agostino 2008 (HDL imputed)"] = dagostino_2008(X)
        res[name] = dict(cv=cv, oof=oof, y=y, imp=imp, rho=rho, best=best)
        pickle.dump(res[name], open(ck, "wb"))

    cv = pd.concat([r["cv"] for r in res.values()]); cv.to_csv(f"{OUT}/cv_all_folds.csv", index=False)
    summ = cv.groupby(["dataset", "model"]).apply(lambda g: pd.Series({k: pm(g[k]) for k in
           ["roc_auc", "pr_auc", "balanced_accuracy", "recall", "specificity", "f1", "accuracy", "brier"]})).reset_index()
    summ["majority_acc"] = summ.dataset.map(cv.groupby("dataset").majority_acc.mean().round(3))
    summ["model"] = pd.Categorical(summ.model, ALLM); summ = summ.sort_values(["dataset", "model"])
    summ.to_csv(f"{OUT}/summary_mean_sd.csv", index=False); print("\n", summ.to_string(index=False))

    sig, cal, nb, stab = [], [], [], []
    for name, r in res.items():
        d_ = r["cv"]; h = d_[d_.model == "Hybrid Ensemble"].sort_values("fold")
        for m in ALLM:
            if m == "Hybrid Ensemble": continue
            d = h.roc_auc.values - d_[d_.model == m].sort_values("fold").roc_auc.values
            sig.append(dict(dataset=name, comparison=f"Hybrid vs {m}", mean_dAUC=d.mean(),
                            wilcoxon_p=wilcoxon(d).pvalue if np.any(d != 0) else 1.0,
                            nadeau_bengio_p=nadeau_bengio(d, int(h.n_train.iloc[0]), int(h.n_test.iloc[0]))))
        c, n_ = calib_dca(name, r["y"], r["oof"]); cal += c; nb += n_
        stab.append(dict(dataset=name, shap_rank_spearman_across_folds=r["rho"]))
        r["imp"].to_csv(f"{OUT}/shap_importance_{safe(name)}.csv", index=False)
        top = r["imp"].head(12)[::-1]; fig, ax = plt.subplots(figsize=(5, 4))
        ax.barh(top.feature, top.mean_abs_shap, xerr=top.sd_across_folds); ax.set_title(f"{name}: XGBoost mean |SHAP|")
        fig.tight_layout(); fig.savefig(f"{OUT}/fig_shap_{safe(name)}.png", dpi=300); plt.close(fig)
        json.dump(r["best"], open(f"{OUT}/best_hyperparameters_{safe(name)}.json", "w"), indent=1, default=str)
    pd.DataFrame(sig).to_csv(f"{OUT}/significance_per_dataset.csv", index=False)
    pd.DataFrame(cal).to_csv(f"{OUT}/calibration_metrics.csv", index=False)
    pd.DataFrame(nb).to_csv(f"{OUT}/decision_curve_net_benefit.csv", index=False)
    pd.DataFrame(stab).to_csv(f"{OUT}/shap_stability.csv", index=False)
    cv.groupby(["dataset", "model"])[["tune_s", "fit_s", "predict_s"]].mean().round(3).reset_index() \
      .to_csv(f"{OUT}/computational_cost.csv", index=False)
    for met, tag in [("roc_auc", "auc"), ("balanced_accuracy", "balacc"), ("pr_auc", "prauc")]:
        avg, info = rank_analysis(cv, met, tag); print(f"\n[{met}] {info}\n{avg.round(2)}")

    print("\n=== Cross-site external validation ===")
    ext = []
    for a, b in [("UCI Cleveland", "UCI Hungarian"), ("UCI Cleveland", "UCI VA Long Beach"),
                 ("UCI Hungarian", "UCI Cleveland"), ("UCI VA Long Beach", "UCI Cleveland"),
                 ("BRFSS 2015", "BRFSS 2020")]:
        if a in data and b in data and a != b:
            try:
                r = cross_site(data[a], data[b]); r.insert(0, "train_on", a); r.insert(1, "test_on", b); ext.append(r)
            except Exception as e: print("  skipped", a, "->", b, ":", e)
    if ext:
        ext = pd.concat(ext); ext.to_csv(f"{OUT}/external_cross_site.csv", index=False); print(ext.round(3).to_string(index=False))
    print(f"\nDONE. Everything is in ./{OUT}/")


if __name__ == "__main__":
    main()
