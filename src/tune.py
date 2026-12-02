"""Tune LightGBM or CatBoost on one outer fold, Part B 2019-2023.
Settings and threshold are chosen on an inner validation fold (another NPI fold), never the test fold.
Usage: python src/tune.py <lgbm|catboost> <outer_fold 0-4>"""
import os, sys, time, itertools
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

MODEL, K_OUT = sys.argv[1], int(sys.argv[2])
DATA = os.environ.get("DATA_DIR", "/scratch/sm3664/medicare-fraud")
IN = f"{DATA}/processed/part_b/labeled/part_b_labeled_2019_2023.parquet"
FOLDS = f"{DATA}/results/part_b/xgb_prior_threshold/folds_by_npi.parquet"
OUT = f"{DATA}/results/part_b/tuning"
os.makedirs(OUT, exist_ok=True)
LABEL, NPI, YEAR = "fraud", "Rndrng_NPI", "year"
CATS = ["Rndrng_Prvdr_Type", "Rndrng_Prvdr_Ent_Cd"]
N_JOBS, SEED = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)), 42

df = pd.read_parquet(IN)
y = df[LABEL].astype(int).to_numpy()
years = df[YEAR].to_numpy()
folds = pd.read_parquet(FOLDS).set_index(NPI)["fold"].reindex(df[NPI]).to_numpy()
assert not pd.isna(folds).any(), "some NPIs have no fold"
X = pd.concat([df.drop(columns=[LABEL, NPI, YEAR] + CATS).astype("float32"),
               pd.get_dummies(df[CATS].astype(str), prefix=CATS, dtype="float32")], axis=1).to_numpy()
del df

K_VAL = (K_OUT + 1) % 5
te, va = folds == K_OUT, folds == K_VAL
tr = ~te & ~va
Xtr, ytr, Xva, yva, Xte, yte, yrs_te = X[tr], y[tr], X[va], y[va], X[te], y[te], years[te]
del X
print(f"{MODEL} outer fold {K_OUT}, val fold {K_VAL}: train {len(ytr)}, val {len(yva)}, test {len(yte)}", flush=True)

if MODEL == "lgbm":
    grid = [dict(num_leaves=nl, learning_rate=lr, min_child_samples=mcs)
            for nl, lr, mcs in itertools.product([31, 63, 127], [0.05, 0.1], [20, 200])]
else:
    grid = [dict(depth=d) for d in (4, 6, 8)]


def fit(cfg):
    if MODEL == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=2000, metric="auc", class_weight="balanced",
                               n_jobs=N_JOBS, random_state=SEED, verbose=-1, **cfg)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
        return m, m.best_iteration_
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(iterations=2000, learning_rate=0.05, auto_class_weights="Balanced",
                           eval_metric="AUC", od_type="Iter", od_wait=100, use_best_model=True,
                           thread_count=N_JOBS, random_seed=SEED, verbose=200, **cfg)
    m.fit(Xtr, ytr, eval_set=(Xva, yva))
    return m, m.get_best_iteration()


rows, best = [], None
for cfg in grid:
    t0 = time.time()
    m, it = fit(cfg)
    pv = m.predict_proba(Xva)[:, 1]
    auc_v = roc_auc_score(yva, pv)
    rows.append(dict(model=MODEL, outer_fold=K_OUT, config=str(cfg), val_auc=auc_v, best_iter=it,
                     minutes=round((time.time() - t0) / 60, 1)))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/{MODEL}_fold{K_OUT}_val.csv", index=False)
    if best is None or auc_v > best[0]:
        best = (auc_v, cfg, m, pv)

# threshold = best G-mean on the validation fold, then one evaluation on the test fold
auc_v, cfg, m, pv = best
fpr, tpr_v, thr = roc_curve(yva, pv)
thr_star = thr[np.argmax(np.sqrt(tpr_v * (1 - fpr)))]
p = m.predict_proba(Xte)[:, 1]
pred = (p >= thr_star).astype(int)
tpr, tnr = pred[yte == 1].mean(), 1 - pred[yte == 0].mean()
r = dict(model=MODEL, outer_fold=K_OUT, best_config=str(cfg), val_auc=auc_v, threshold=thr_star,
         auc=roc_auc_score(yte, p), auprc=average_precision_score(yte, p),
         tpr=tpr, tnr=tnr, gmean=np.sqrt(tpr * tnr))
for yr in np.unique(yrs_te):
    mk = (yrs_te == yr) & (yte == 1)
    r[f"recall_{yr}"] = pred[mk].mean() if mk.any() else np.nan
pd.DataFrame([r]).to_csv(f"{OUT}/{MODEL}_fold{K_OUT}_test.csv", index=False)
print("TEST:", r, flush=True)