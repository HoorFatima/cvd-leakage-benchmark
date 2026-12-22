# =====================================================================
# leakage_and_scaling.py  (needs benchmark_v2.py in the same folder)
#
#  PART A  Leakage-inflation experiment: same data, same models, same folds, run under
#          CLEAN vs LEAKY protocols -> how much do accuracy/AUC inflate?
#          + label-permutation sanity check (true AUC is 0.5 by construction)
#  PART B  Computational scaling: time vs data size (log-log exponent), speed-up vs threads,
#          CPU vs GPU for the CNN, TreeSHAP vs KernelSHAP cost.
#
# Run:  !python leakage_and_scaling.py          (QUICK is read from benchmark_v2.py)
# =====================================================================
from benchmark_v2 import *
from benchmark_v2 import _cap          # underscore names are not exported by "import *"
from sklearn.feature_selection import SelectKBest, f_classif

OUT2 = os.environ.get("CVD_OUT2", "results_leakage_scaling"); os.makedirs(OUT2, exist_ok=True)
FAST = {"Logistic Regression": lambda **k: LogisticRegression(max_iter=2000, **k),
        "Random Forest": lambda **k: RandomForestClassifier(n_estimators=200, **{"max_depth": 6, **k},
                                                            min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "XGBoost": lambda **k: XGBClassifier(n_estimators=200, learning_rate=0.05, **{"max_depth": 3, **k},
                                             eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=SEED)}
GRID = {"Logistic Regression": [dict(C=c) for c in (0.01, 0.1, 1, 10)],
        "Random Forest": [dict(max_depth=d) for d in (3, 6, 10, None)],
        "XGBoost": [dict(max_depth=d) for d in (2, 3, 5, 7)]}
PROTOCOLS = {  # (preprocess+select on ALL data, tune/threshold on TEST fold, oversample before split)
    "clean": (False, False, False), "leak_prep_select": (True, False, False),
    "leak_tune_on_test": (False, True, False), "leak_oversample_before_split": (False, False, True),
    "leak_all_combined": (True, True, True)}
CAP_BIG = 3000 if QUICK else 15000


def splits_for(y):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED) if len(y) > 5000 else \
         RepeatedStratifiedKFold(n_splits=5, n_repeats=1 if QUICK else 3, random_state=SEED)
    return list(cv.split(np.zeros(len(y)), y))


def oversample(X, y):
    rng = np.random.RandomState(SEED); mi = np.where(y == (1 if y.mean() < .5 else 0))[0]; ma = len(y) - len(mi)
    if len(mi) >= ma: return X, y
    idx = np.r_[np.arange(len(y)), rng.choice(mi, ma - len(mi))]
    return X.iloc[idx].reset_index(drop=True), y[idx]


def run_protocol(X, y, cat, model, protocol, k=None):
    prep_all, tune_test, os_ = PROTOCOLS[protocol]
    if os_: X, y = oversample(X, y)
    sp = splits_for(y); kk = lambda p: k or max(5, p // 2); rows = []
    if prep_all:                                   # LEAK: fitted on every row, test folds included, using labels
        Xp = make_prep(X, cat).fit_transform(X).astype("float32")
        Xp = Xp[:, SelectKBest(f_classif, k=kk(Xp.shape[1])).fit(Xp, y).get_support()]
    for f, (a, b) in enumerate(sp):
        if prep_all: Xa, Xb = Xp[a], Xp[b]
        else:
            pr = make_prep(X, cat).fit(X.iloc[a]); Xa, Xb = pr.transform(X.iloc[a]), pr.transform(X.iloc[b])
            s = SelectKBest(f_classif, k=kk(Xa.shape[1])).fit(Xa, y[a]); Xa, Xb = s.transform(Xa), s.transform(Xb)
        cands = GRID[model] if tune_test else [{}]; best = None
        for kw in cands:
            p = FAST[model](**kw).fit(Xa, y[a]).predict_proba(Xb)[:, 1]; auc = roc_auc_score(y[b], p)
            if best is None or auc > best[0]: best = (auc, p)      # tune_test: choose by TEST-fold AUC (leak)
        auc, p = best
        thrs = np.arange(0.3, 0.71, 0.05) if tune_test else [0.5]                       # leak: best test threshold
        t = max(thrs, key=lambda t: ((p >= t) == y[b]).mean())
        rows.append(dict(fold=f, auc=auc, acc=((p >= t) == y[b]).mean(), f1=f1_score(y[b], (p >= t).astype(int), zero_division=0)))
    return pd.DataFrame(rows)


def part_a(data):
    rows = []
    for name, (X, y, cat, _) in data.items():
        if len(y) > CAP_BIG * 1.0 and len(y) > 5000: X, y = _cap(X, y, CAP_BIG)
        for model in FAST:
            res = {pr: run_protocol(X, y, cat, model, pr) for pr in PROTOCOLS}; base = res["clean"]
            for pr, d in res.items():
                n = min(len(d), len(base)); da = d.auc.values[:n] - base.auc.values[:n]
                rows.append(dict(dataset=name, model=model, protocol=pr, auc=d.auc.mean(), accuracy=d.acc.mean(), f1=d.f1.mean(),
                                 d_auc=d.auc.mean() - base.auc.mean(), d_acc=d.acc.mean() - base.acc.mean(),
                                 wilcoxon_p_auc=wilcoxon(da).pvalue if np.any(da != 0) else 1.0))
            print(f"[leakage] {name} / {model}: " + ", ".join(f"{p}={res[p].auc.mean():.3f}" for p in PROTOCOLS), flush=True)
    df = pd.DataFrame(rows); df.to_csv(f"{OUT2}/leakage_inflation.csv", index=False)
    g = df[df.protocol != "clean"].groupby("protocol")[["d_auc", "d_acc"]].mean()
    g.to_csv(f"{OUT2}/leakage_inflation_mean_over_datasets.csv"); print("\nMean inflation vs clean:\n", g.round(4))
    fig, ax = plt.subplots(figsize=(8, 4)); g.plot.bar(ax=ax); ax.set_ylabel("Inflation vs leak-free protocol")
    ax.axhline(0, color="k", lw=.8); plt.xticks(rotation=25, ha="right"); fig.tight_layout()
    fig.savefig(f"{OUT2}/fig_leakage_inflation.png", dpi=300); plt.close(fig)


def part_a_permutation(data):
    """Pure noise features + PERMUTED labels: any AUC above 0.5 is leakage by construction."""
    rows = []; rng = np.random.RandomState(SEED)
    for name, (X, y, cat, _) in data.items():
        if len(y) > 2000: continue
        Xn = pd.DataFrame(rng.randn(len(y), 300), columns=[f"noise{i}" for i in range(300)]); yp = rng.permutation(y)
        for model in ["Logistic Regression", "Random Forest"]:
            for pr in ["clean", "leak_prep_select"]:
                d = run_protocol(Xn, yp, [], model, pr, k=20)
                rows.append(dict(dataset=f"{name} (n={len(y)}, 300 noise feats, shuffled labels)", model=model,
                                 protocol=pr, auc=d.auc.mean(), accuracy=d.acc.mean()))
    df = pd.DataFrame(rows); df.to_csv(f"{OUT2}/leakage_permutation_demo.csv", index=False); print("\n", df.round(3).to_string(index=False))


# ------------------------------ PART B --------------------------------
def tmed(fn, reps=3):
    ts = []
    for _ in range(reps): t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def part_b(data):
    X, y, cat, _ = data["Kaggle Cardio"]; Xm = make_prep(X, cat).fit_transform(X).astype("float32")
    mk = {"Logistic Regression": lambda: LogisticRegression(max_iter=2000),
          "Decision Tree": lambda: DecisionTreeClassifier(max_depth=8, random_state=SEED),
          "Random Forest": lambda: RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=-1, random_state=SEED),
          "MLP": lambda: MLPClassifier((64, 32), max_iter=60, random_state=SEED),
          "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=4, tree_method="hist", n_jobs=-1, random_state=SEED),
          "CatBoost": lambda: CatBoostClassifier(iterations=300, depth=6, verbose=0, thread_count=-1, allow_writing_files=False, random_seed=SEED),
          "CNN": lambda: CNNClf(epochs=10, patience=999)}
    sizes = [s for s in [1000, 2000, 5000, 10000, 20000, 40000, len(y)] if s <= len(y)]
    if QUICK: sizes = [s for s in sizes if s <= 5000]
    rows = []
    for n in sizes:
        idx = strat_idx(y, n)
        for m, f in mk.items():
            mdl = f(); tf_ = tmed(lambda: f().fit(Xm[idx], y[idx]), 1 if QUICK else 3); mdl.fit(Xm[idx], y[idx])
            tp = tmed(lambda: mdl.predict_proba(Xm[:10000]), 3)
            rows.append(dict(model=m, n_train=n, fit_s=tf_, predict_10k_s=tp)); print(f"[scale] {m} n={n}: fit {tf_:.2f}s", flush=True)
    d = pd.DataFrame(rows); d.to_csv(f"{OUT2}/scaling_data_size.csv", index=False)
    exp = [dict(model=m, empirical_exponent=np.polyfit(np.log(g.n_train), np.log(g.fit_s), 1)[0]) for m, g in d.groupby("model")]
    pd.DataFrame(exp).to_csv(f"{OUT2}/scaling_exponents.csv", index=False); print(pd.DataFrame(exp).round(2))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for m, g in d.groupby("model"): ax.loglog(g.n_train, g.fit_s, marker="o", label=m)
    ax.set(xlabel="Training rows", ylabel="Fit time (s)"); ax.legend(fontsize=7); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(f"{OUT2}/fig_scaling_data_size.png", dpi=300); plt.close(fig)

    # threads (speed-up / efficiency) on the largest size we have
    n = sizes[-1]; idx = strat_idx(y, n); cores = os.cpu_count() or 1
    th = [t for t in [1, 2, 4, 8, 16, 32] if t <= cores] or [1]; rows = []
    mt = {"Random Forest": lambda t: RandomForestClassifier(n_estimators=300, max_depth=12, n_jobs=t, random_state=SEED),
          "XGBoost": lambda t: XGBClassifier(n_estimators=300, max_depth=4, tree_method="hist", n_jobs=t, random_state=SEED),
          "CatBoost": lambda t: CatBoostClassifier(iterations=300, depth=6, verbose=0, thread_count=t, allow_writing_files=False, random_seed=SEED)}
    for m, f in mt.items():
        base = None
        for t in th:
            s = tmed(lambda: f(t).fit(Xm[idx], y[idx]), 2); base = base or s
            rows.append(dict(model=m, threads=t, n_train=n, fit_s=s, speedup=base / s, efficiency=base / s / t)); print(f"[threads] {m} x{t}: {s:.2f}s", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT2}/scaling_threads.csv", index=False)
    d2 = pd.DataFrame(rows); fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for m, g in d2.groupby("model"): ax.plot(g.threads, g.speedup, marker="o", label=m)
    ax.plot(th, th, "k--", label="ideal"); ax.set(xlabel="Threads", ylabel="Speed-up"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT2}/fig_scaling_threads.png", dpi=300); plt.close(fig)

    # CNN on CPU vs GPU
    gpu = tf.config.list_physical_devices("GPU"); rows = []
    for dev in ["/CPU:0"] + (["/GPU:0"] if gpu else []):
        with tf.device(dev): s = tmed(lambda: CNNClf(epochs=10, patience=999).fit(Xm[idx], y[idx]), 2)
        rows.append(dict(device=dev, n_train=n, cnn_fit_s=s))
    pd.DataFrame(rows).to_csv(f"{OUT2}/scaling_cnn_cpu_gpu.csv", index=False); print(pd.DataFrame(rows))

    # explainability cost: TreeSHAP (XGBoost) vs KernelSHAP (hybrid)
    i2 = strat_idx(y, min(20000, len(y))); xgb = mk["XGBoost"]().fit(Xm[i2], y[i2])
    cb = mk["CatBoost"]().fit(Xm[i2], y[i2]); cnn = CNNClf(epochs=10, patience=999).fit(Xm[i2], y[i2])
    hyb = lambda Z: (xgb.predict_proba(Z)[:, 1] + cb.predict_proba(Z)[:, 1] + cnn.predict_proba(Z)[:, 1]) / 3
    Xe = Xm[:100]; t = time.perf_counter(); shap.TreeExplainer(xgb).shap_values(Xe); t_tree = (time.perf_counter() - t) / 100
    ex = shap.KernelExplainer(hyb, shap.kmeans(Xm[i2], 25)); t = time.perf_counter()
    ex.shap_values(Xe[:20], nsamples=200, silent=True); t_ker = (time.perf_counter() - t) / 20
    pd.DataFrame([dict(method="TreeSHAP (XGBoost)", sec_per_explanation=t_tree),
                  dict(method="KernelSHAP (Hybrid)", sec_per_explanation=t_ker, slowdown_x=t_ker / t_tree)]) \
      .to_csv(f"{OUT2}/shap_cost.csv", index=False); print(f"TreeSHAP {t_tree*1e3:.2f} ms/row, KernelSHAP {t_ker:.2f} s/row")


if __name__ == "__main__":
    data = {}
    for ld in LOADERS:
        try: X, y, cat, log = ld(); data[log["dataset"]] = (X, y, cat, log)
        except Exception as e: print("SKIPPED", ld.__name__, e)
    part_a(data); part_a_permutation(data)
    if "Kaggle Cardio" in data: part_b(data)
    print(f"\nDONE. Everything is in ./{OUT2}/")
