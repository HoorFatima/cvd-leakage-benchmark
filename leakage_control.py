# =====================================================================
# leakage_control.py  -  control condition for the leakage experiment
#
#   A  no oversampling                      (already in leakage_matched_seeds.csv, arm "clean")
#   B  oversampling inside training folds only                        <- computed here
#   C  oversampling before data splitting   (arm "leak_oversample_before_split")
#
# B uses the same records, seeds, outer folds, search grid and preprocessing as A, so the
# test folds are identical. It also counts, for C, the test rows whose original record is
# in the training fold as well.
#
# Keep it next to ccpe_experiments.py, benchmark_v2.py and leakage_and_scaling.py.
#   python -u leakage_control.py quick     short test
#   python -u leakage_control.py full      the real run
# Interrupted runs continue when the same command is repeated.
# =====================================================================
import os, sys, time, warnings, zipfile
warnings.filterwarnings("ignore")

mode = sys.argv[1] if len(sys.argv) > 1 else "full"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
import ccpe_experiments as E
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

b = E.setup(mode)
import leakage_and_scaling as L

OUT = os.path.join(HERE, "leakage_control_quick" if mode == "quick" else "leakage_control")
os.makedirs(OUT, exist_ok=True)
if mode == "quick": L.QUICK = True
cap = 2000 if mode == "quick" else 15000
seeds = [42, 43] if mode == "quick" else list(range(42, 52))

# arm "clean" of the published run, Framingham, seed 42
REFERENCE = {"Logistic Regression": 0.713225, "Random Forest": 0.705676, "XGBoost": 0.706100}


def save(rows, name):
    path = os.path.join(OUT, name)
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)


def load_rows(name):
    path = os.path.join(OUT, name)
    return pd.read_csv(path).to_dict("records") if os.path.exists(path) else []


def oversampled_index(y, idx):
    """Positions idx, with minority-class records repeated until the two classes are equal."""
    d, _ = L.oversample(pd.DataFrame({"i": idx}), y[idx])
    return d["i"].to_numpy()


def make_pipe(cat):
    return Pipeline([("p", E.FoldPrep(tuple(cat))), ("s", E.HalfSelect())])


def prepared(X, y, cat, tr, te):
    pipe = make_pipe(cat)
    A = pipe.fit_transform(X.iloc[tr], y[tr])
    return A, y[tr], pipe.transform(X.iloc[te]), y[te]


def auc_of(model, kw, data):
    A, ya, B, yb = data
    return roc_auc_score(yb, L.FAST[model](**kw).fit(A, ya).predict_proba(B)[:, 1])


def run(X, y, cat, model, seed, oversample_training):
    aucs = []
    for tr, te in L.splits_for(y):
        inner = []
        for a, v in StratifiedKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(tr)), y[tr]):
            fit_rows = oversampled_index(y, tr[a]) if oversample_training else tr[a]
            inner.append(prepared(X, y, cat, fit_rows, tr[v]))          # validation rows never oversampled
        scores = [np.mean([auc_of(model, kw, d) for d in inner]) for kw in L.GRID[model]]
        best = L.GRID[model][int(np.argmax(scores))]
        fit_rows = oversampled_index(y, tr) if oversample_training else tr
        assert not np.isin(te, fit_rows).any()                           # no record on both sides
        aucs.append(auc_of(model, best, prepared(X, y, cat, fit_rows, te)))
    return float(np.mean(aucs))


def shared_records(y, seed):
    """Condition C: oversample first, then split."""
    original = oversampled_index(y, np.arange(len(y)))
    yo = y[original]
    minority = 1 if y.mean() < 0.5 else 0
    rows = []
    for fold, (tr, te) in enumerate(L.splits_for(yo), 1):
        shared = np.isin(original[te], original[tr])
        is_min = yo[te] == minority
        rows.append(dict(seed=seed, fold=fold, test_rows=len(te), shared_rows=int(shared.sum()),
                         minority_test_rows=int(is_min.sum()), minority_shared_rows=int(shared[is_min].sum())))
    return rows


loaders = [ld for ld in b.LOADERS if ld is not b.load_statlog]
if mode == "quick": loaders = [b.load_cleveland, b.load_framingham]
else:
    X, y, cat, _ = b.load_framingham()
    L.SEED = 42
    for model, want in REFERENCE.items():
        got = run(X, y, cat, model, 42, False)
        print(f"   check {model}: {got:.4f} (published {want:.4f})", flush=True)
        if abs(got - want) > 0.003:
            raise SystemExit("STOPPED: condition A is not reproduced. Please send this output.")

aucs = load_rows("leakage_infold_oversampling.csv")
shared = load_rows("leakage_shared_records.csv")
done = {(r["dataset"], r["model"], int(r["seed"])) for r in aucs}
done_shared = {(r["dataset"], int(r["seed"])) for r in shared}

for ld in loaders:
    X, y, cat, log = ld(); name = log["dataset"]
    if len(y) > 5000 and len(y) > cap: X, y = b._cap(X, y, cap)
    for seed in seeds:
        L.SEED = seed
        if (name, seed) not in done_shared:
            shared += [dict(dataset=name, **r) for r in shared_records(y, seed)]
            save(shared, "leakage_shared_records.csv")
        for model in L.FAST:
            if (name, model, seed) in done: continue
            aucs.append(dict(dataset=name, model=model, seed=seed, protocol="oversample_in_training_folds",
                             auc=run(X, y, cat, model, seed, True)))
            save(aucs, "leakage_infold_oversampling.csv")
        print(f"   {name}: seed {seed} done  ({time.strftime('%H:%M')})", flush=True)

result = OUT + "_results.zip"
with zipfile.ZipFile(result, "w", zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir(OUT):
        if f.endswith(".csv"): z.write(os.path.join(OUT, f), f)
print("Results:", result)
print("ALL DONE")
