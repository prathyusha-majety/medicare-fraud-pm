"""E12: notebook 19 (place of service) repeated with the same data, folds, settings and seeds, saving what is needed for provider-clustered intervals.
usage: e12_place_of_service.py VARIANT MODEL   VARIANT = baseline | split_rows | added_features   MODEL = xgb lgbm catboost et rf brf lr
Reads the cached tables of notebook 19; writes only to results/audit_2026-12/e12."""
import sys, time
from features import *
VAR, M = sys.argv[1], sys.argv[2]; OLD = dict(baseline="baseline", split_rows="paper_rows", added_features="pos_features")[VAR]; N = 8; SEED = 42; t0 = time.time()
o = RES / "e12"; o.mkdir(parents=True, exist_ok=True); PB = DATA / "processed/part_b"; NPI, YEAR, POS = "Rndrng_NPI", "year", "Place_Of_Srvc"; CATS = ["Rndrng_Prvdr_Type", "Rndrng_Prvdr_Ent_Cd"]
AGG = [f"{c}_{s}" for c in ("Tot_Benes", "Tot_Srvcs", "Tot_Bene_Day_Srvcs", "Avg_Sbmtd_Chrg", "Avg_Mdcr_Pymt_Amt") for s in ("min", "max", "median", "mean", "sum", "std")]
df = pd.read_parquet(PB / "labeled/part_b_labeled_2019_2023.parquet"); df[NPI] = df[NPI].astype(str); df[YEAR] = df[YEAR].astype(int); n = len(df)
f = pd.read_parquet(DATA / "results/part_b/xgb_prior_threshold/folds_by_npi.parquet"); fp = pd.Series(f.fold.to_numpy(), index=f[NPI].astype(str)).reindex(df[NPI]).to_numpy().astype("int8"); yp = df.fraud.to_numpy().astype("int8"); assert yp.sum() == 2652
base = [c for c in df.columns if c not in ["fraud", NPI, YEAR] + CATS]; C = pd.get_dummies(df[CATS].astype(str), prefix=CATS, dtype="float32").to_numpy(); key = df[[NPI, YEAR]].assign(rid=np.arange(n))
if VAR == "split_rows":
    r = pd.concat([pd.read_parquet(PB / f"pos/rows_{y}.parquet") for y in range(2019, 2024)], ignore_index=True).merge(key, on=[NPI, YEAR], how="inner", validate="many_to_one"); rid = r.rid.to_numpy(); assert r.rid.nunique() == n
    X = np.empty((len(r), len(base) + C.shape[1] + 2), "float32")
    for j, c in enumerate(base): X[:, j] = r[c].to_numpy() if c in AGG else df[c].to_numpy()[rid]
    X[:, len(base):-2] = C[rid]; X[:, -2] = (r[POS] == "F").to_numpy(); X[:, -1] = (r[POS] == "O").to_numpy()
else:
    X = [df[base].to_numpy("float32"), C]; rid = np.arange(n)
    if VAR == "added_features":
        a = key.merge(pd.concat([pd.read_parquet(PB / f"pos/features_{y}.parquet") for y in range(2019, 2024)], ignore_index=True), on=[NPI, YEAR], how="left", validate="one_to_one").sort_values("rid"); X.append(a.drop(columns=[NPI, YEAR, "rid"]).to_numpy("float32"))
    X = np.hstack(X)
y, fo = yp[rid], fp[rid]; print(VAR, M, X.shape, "positive rows", int(y.sum()), f"{time.time()-t0:.0f}s", flush=True)
j = pd.read_csv(DATA / f"results/part_b/model_sweep/{M}_folds.csv"); b = j.groupby(["imb", "params"]).agg(v=("vfold_auc", "mean"), k=("fold", "nunique")); imb, ps = b[b.k == 5].v.idxmax(); p = json.loads(ps); w = imb == "weights"
def make(pw):
    cw = "balanced" if w else None
    if M in ("rf", "et"):
        from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
        return (RandomForestClassifier if M == "rf" else ExtraTreesClassifier)(**p, class_weight=cw, n_jobs=N, random_state=SEED)
    if M == "brf":
        from imblearn.ensemble import BalancedRandomForestClassifier
        return BalancedRandomForestClassifier(**p, sampling_strategy="all", replacement=True, bootstrap=False, n_jobs=N, random_state=SEED)
    if M == "xgb": return xgb.XGBClassifier(**p, learning_rate=0.05, tree_method="hist", eval_metric="logloss", scale_pos_weight=pw if w else 1.0, n_jobs=N, random_state=SEED)
    if M == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**p, learning_rate=0.05, class_weight=cw, n_jobs=N, random_state=SEED, verbose=-1)
    if M == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**p, learning_rate=0.05, auto_class_weights="Balanced" if w else None, thread_count=N, random_seed=SEED, verbose=0, allow_writing_files=False)
    from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
    return make_pipeline(StandardScaler(), LogisticRegression(**p, class_weight=cw, max_iter=1000))
S = np.full(n, -np.inf); rows = []; old = pd.read_csv(DATA / "results/part_b/place_of_service/pos_folds.csv").set_index(["variant", "model", "fold"]).auc
for k in range(5):
    tr = np.where((fo != k) & (fo != (k + 1) % 5))[0]; te = np.where(fo == k)[0]
    if ":" in imb:
        g = np.random.default_rng(SEED + k); ps_, ng = tr[y[tr] == 1], tr[y[tr] == 0]; tr = np.sort(np.concatenate([ps_, g.choice(ng, min(len(ng), int(imb.split(":")[1]) * len(ps_)), replace=False)]))
    m = make((y[tr] == 0).sum() / (y[tr] == 1).sum()).fit(X[tr], y[tr]); np.maximum.at(S, rid[te], m.predict_proba(X[te])[:, 1])      # a provider-year takes its highest row score
    a = roc_auc_score(yp[fp == k], S[fp == k]); rows.append(dict(variant=VAR, model=M, fold=k, auc=a, notebook=old[OLD, M, k])); print(k, round(a, 5), "notebook", round(old[OLD, M, k], 5), f"{time.time()-t0:.0f}s", flush=True)
assert np.isfinite(S).all(); R = pd.DataFrame(rows); R.to_csv(o / f"folds_{VAR}_{M}.csv", index=False)
P = placements(yp, S, fp, df[CATS[0]].to_numpy()); P.insert(0, "npi", df[NPI].to_numpy()[yp == 1]); P.insert(1, "year", df[YEAR].to_numpy()[yp == 1]); P.to_parquet(o / f"pos_{VAR}_{M}.parquet", index=False)
print("largest difference from the notebook", (R.auc - R.notebook).abs().max(), "pooled AUC", round(P.pl.mean(), 4)); print(f"FINISHED OK {VAR} {M} {time.time()-t0:.0f}s")
