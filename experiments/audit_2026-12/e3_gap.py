"""E3: which evaluation choice moves AUC on 2013-2019, with the paper's data design (POS rows, XGB default 100 trees)?
usage: e3_gap.py CV DEPTH VARIANT [SMOKE]   CV: npi | row ; VARIANT: ae | a | sbp | ae_year | a_year"""
import sys, time, json, xgboost as xgb
from common import *
CV, DEPTH, VAR = sys.argv[1], int(sys.argv[2]), sys.argv[3]; SMOKE = "SMOKE" in sys.argv
REP = next((int(a[3:]) for a in sys.argv if a.startswith("rep")), None); MODEL = "rf" if "rf" in sys.argv else "xgb"   # rep0..rep5: full replication protocol
o = RES / (("e3_smoke" if SMOKE else "e3") + ("" if REP is None else "_repl")); o.mkdir(parents=True, exist_ok=True); tag = f"{VAR}_{CV}_d{DEPTH}" + ("" if REP is None else f"_{MODEL}_r{REP}"); t0 = time.time()
fl = json.load(open(V2 / "results/feature_lists_1319.json")); A, P = fl["aggregated_numeric"], fl["by_provider_numeric"]
num = {"ae": A + P, "a": A, "sbp": P, "ae_year": A + P + ["year"], "a_year": A + ["year"]}[VAR]
d = pd.read_parquet(V2 / "processed/part_b_1319_enriched_labeled.parquet", columns=list(dict.fromkeys(["Rndrng_NPI", "year", "Rndrng_Prvdr_Type", "Place_Of_Srvc"] + num + ["fraud"])))
# labels matched to the paper (see e0): exclusions dated before 1 Jan 2021, last exclusion year rounded to the nearest year
E = pd.read_parquet(RES / "leie_events.parquet"); E = E[E.date < "2021-01-01"]; last = (E.date.dt.year + E.rule.map(MIN_YEARS) + (E.date.dt.month >= 7)).groupby(E.NPI).max()
d["fraud"] = (d.year < d.Rndrng_NPI.map(last)).astype("int8"); print("fraud rows", int(d.fraud.sum()), "(paper 3,954)")
if SMOKE: d = d[(d.Rndrng_NPI.str[-1] == "3") | d.Rndrng_NPI.isin(set(d.Rndrng_NPI[d.fraud == 1]))].reset_index(drop=True)
y = d.fraud.to_numpy("int8"); cat = pd.get_dummies(d[["Rndrng_Prvdr_Type", "Place_Of_Srvc"]], dtype="float32")
X = np.hstack([d[num].to_numpy("float32"), cat.to_numpy("float32")]); rng = np.random.default_rng(REP or 0)
if CV == "npi":        # same recipe as v2_04, repeat 0
    ever = d.groupby("Rndrng_NPI").fraud.max(); f = pd.Series(0, index=ever.index)
    for m in (ever == 1, ever == 0): i = np.flatnonzero(m.to_numpy()); f.iloc[rng.permutation(i)] = np.arange(len(i)) % 5
    fold = d.Rndrng_NPI.map(f).to_numpy()
else:                  # ordinary stratified row-level k-fold
    fold = np.empty(len(y), int)
    for v in (0, 1): i = np.flatnonzero(y == v); fold[rng.permutation(i)] = np.arange(len(i)) % 5
rows = []
for k in range(5):
    tr, te = fold != k, fold == k
    if MODEL == "rf":
        from sklearn.ensemble import RandomForestClassifier
        c = RandomForestClassifier(max_depth=DEPTH, n_jobs=8, random_state=REP or 0).fit(X[tr], y[tr])
    else: c = xgb.XGBClassifier(max_depth=DEPTH, tree_method="hist", n_jobs=8, random_state=REP or 0).fit(X[tr], y[tr])
    j = np.flatnonzero(tr)[::10]; rows.append(dict(model=MODEL, repeat=REP or 0, variant=VAR, cv=CV, depth=DEPTH, fold=k, train_auc=roc_auc_score(y[j], c.predict_proba(X[j])[:, 1]), **metrics(y[te], c.predict_proba(X[te])[:, 1])))
    s_ = c.predict_proba(X[te])[:, 1]; h = s_ >= y[tr].mean(); rows[-1].update(tpr=h[y[te] == 1].mean(), tnr=1 - h[y[te] == 0].mean())   # threshold = training prior, as in the paper
    print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
R = pd.DataFrame(rows); R.to_csv(o / f"{tag}.csv", index=False); print(tag, R[["auc", "auprc", "train_auc"]].mean().round(4).to_dict()); print("FINISHED OK", tag)
