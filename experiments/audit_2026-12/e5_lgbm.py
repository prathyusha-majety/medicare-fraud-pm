"""E5: why does LightGBM collapse without rebalancing? Same folds and matrix as the model sweep; one fold per task.
Hypothesis: with a 0.047% base rate the default min_sum_hessian_in_leaf (1e-3) lets a leaf with one fraud row take an extreme value.
usage: e5_lgbm.py FOLD"""
import sys, time, lightgbm as lgb
from common import *
k = int(sys.argv[1]); o = RES / "e5"; o.mkdir(parents=True, exist_ok=True)
d = pd.read_parquet(DATA / "processed/part_b/labeled/part_b_labeled_2019_2023.parquet"); y = d.fraud.to_numpy("int8")
fold = d.Rndrng_NPI.map(pd.read_parquet(DATA / "results/part_b/xgb_prior_threshold/folds_by_npi.parquet").set_index("Rndrng_NPI").fold).to_numpy()
num = [c for c in d if c not in ("Rndrng_NPI", "year", "Rndrng_Prvdr_Type", "Rndrng_Prvdr_Ent_Cd", "fraud")]
X = np.hstack([d[num].to_numpy("float32"), pd.get_dummies(d[["Rndrng_Prvdr_Type", "Rndrng_Prvdr_Ent_Cd"]], dtype="float32").to_numpy()]); del d
te = fold == k; tr = ~te & (fold != (k + 1) % 5); rows = []
for name, kw in {"default (min hessian 0.001)": {}, "min hessian 1": dict(min_child_weight=1.0), "min hessian 10": dict(min_child_weight=10.0), "default + max_delta_step 1": dict(max_delta_step=1.0)}.items():
    t = time.time(); c = lgb.LGBMClassifier(n_estimators=100, num_leaves=31, learning_rate=0.05, n_jobs=8, random_state=0, verbose=-1, **kw).fit(X[tr], y[tr]); s = c.predict_proba(X[te], raw_score=True)
    rows.append(dict(setting=name, fold=k, max_leaf=float(np.abs(c.booster_.trees_to_dataframe().query("left_child.isnull()").value).max()), score_min=s.min(), score_max=s.max(), **metrics(y[te], s))); print(rows[-1], f"{time.time()-t:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(o / f"fold{k}.csv", index=False); print("FINISHED OK", k)
