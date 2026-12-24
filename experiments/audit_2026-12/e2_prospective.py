"""E2: prospective evaluation with equal follow-up windows.
Label for NPI-year (n, s): first fraud-related exclusion dated in (31 Dec s, 31 Dec s+H]. Providers already excluded by 31 Dec s are dropped.
Test year t, decision date 31 Dec t. usage: e2_prospective.py T FEATURESET [H] [SMOKE]
Arms (test rows and test labels are identical in every arm):
  same_year   : train on year t, other folds, same labels. Uses follow-up AFTER t: a retrospective reference, not deployable.
  forward     : train on years t-H-2..t-H, other folds, windows closed by 31 Dec t. Forward in time and provider-disjoint. PRIMARY.
  forward_all : as forward, but training may include the test providers' earlier years.
  known_by_t  : as forward (disjoint), label = any exclusion after s known by 31 Dec t (longer follow-up for older rows)."""
import sys, time, xgboost as xgb
from common import *
T, FS = int(sys.argv[1]), sys.argv[2]; H = int(sys.argv[3]) if len(sys.argv) > 3 else 2; SMOKE = len(sys.argv) > 4
o = RES / f"e2_H{H}{'_smoke' if SMOKE else ''}"; o.mkdir(parents=True, exist_ok=True); tag = f"t{T}_{FS}"
t0 = time.time(); TRAIN = [T - H - 2, T - H - 1, T - H]; assert TRAIN[0] >= 2013
E = pd.read_parquet(RES / "leie_events.parquet"); first = E.groupby("NPI").date.min()
rule = E.sort_values("date").groupby("NPI").rule.first()
use = TRAIN + [T]; prev = sorted({y - 1 for y in use if y > 2013} - set(use)) if "TEMP" in FS else []
D = pd.concat([pd.read_parquet(PANEL / f"panel_{y}.parquet") for y in sorted(set(use + prev))], ignore_index=True)
if SMOKE: D = D[(D.npi.str[-1] == "3") | D.npi.isin(first.index)].reset_index(drop=True)
AGG = [c for c in D if c.rsplit("_", 1)[-1] in ("min", "max", "median", "mean", "sum", "std")]; SBP = [c for c in D if c.startswith("P_")]
MIX = ["n_lines", "fac_line_share", "fac_srvc_share", "fac_pymt_share", "top_line_pymt_share", "hhi_pymt", "chrg_to_alowd", "srvc_per_beneday", "beneday_per_bene", "visit_share", "high_visit_share", "virtual_share", "covid_share", "drug_line_share"]
num = AGG + SBP
if "ZERO" in FS: D[SBP] = D[SBP].fillna(0)        # the project's current imputation; all other sets keep suppressed values missing
if "MIX" in FS: num = num + MIX
KEY = ["P_Tot_Mdcr_Pymt_Amt", "P_Tot_Srvcs", "P_Tot_Benes", "P_Tot_HCPCS_Cds", "P_Bene_Avg_Risk_Scre", "P_Bene_Avg_Age", "chrg_to_alowd", "srvc_per_beneday", "beneday_per_bene", "hhi_pymt", "high_visit_share", "pymt_per_bene", "srvc_per_bene"]
D["pymt_per_bene"] = D.P_Tot_Mdcr_Pymt_Amt / D.P_Tot_Benes; D["srvc_per_bene"] = D.P_Tot_Srvcs / D.P_Tot_Benes
if "PEER" in FS:                                  # percentile inside the same specialty and year (features only, no labels)
    pr = D.groupby(["year", "ptype"])[KEY].rank(pct=True).astype("float32"); pr.columns = ["peer_" + c for c in KEY]; D = pd.concat([D, pr], axis=1); num = num + list(pr.columns)
if "TEMP" in FS:                                  # change from the previous billing year; missing when there is no previous year
    V = ["P_Tot_Mdcr_Pymt_Amt", "P_Tot_Srvcs", "P_Tot_Benes", "P_Tot_HCPCS_Cds", "pymt_per_bene", "srvc_per_bene", "chrg_to_alowd"]
    p = D[["npi", "year"] + V].copy(); p["year"] += 1; q = D[["npi", "year"]].merge(p, on=["npi", "year"], how="left")
    for c in V: D["yoy_" + c] = (np.log1p(D[c].clip(lower=0)).to_numpy() - np.log1p(q[c].clip(lower=0)).to_numpy()).astype("float32")
    D["has_prev"] = q[V[0]].notna().to_numpy().astype("float32"); num = num + ["yoy_" + c for c in V] + ["has_prev"]
D = D[D.year.isin(use)].reset_index(drop=True)
fx = D.npi.map(first); eoy = pd.to_datetime(D.year.astype(str) + "-12-31"); ok = ~(fx <= eoy)
D, fx, eoy = D[ok].reset_index(drop=True), fx[ok].reset_index(drop=True), eoy[ok].reset_index(drop=True)
yH = (fx.notna() & (fx <= eoy + pd.DateOffset(years=H))).to_numpy().astype("int8"); yK = (fx.notna() & (fx <= pd.Timestamp(f"{T}-12-31"))).to_numpy().astype("int8")
if T + H == 2026: raise SystemExit("follow-up not complete")
rng = np.random.default_rng(42); fold = pd.Series(0, index=pd.Index(D.npi.unique())); pos = fold.index.isin(first.index)   # provider folds, stratified by ever-excluded
for m in (pos, ~pos): i = np.flatnonzero(m); fold.iloc[i] = rng.permutation(np.arange(len(i)) % 5)
fold = D.npi.map(fold).to_numpy()
cat = pd.get_dummies(D[["ptype", "ent"]], dtype="float32"); X = np.hstack([D[num].to_numpy("float32"), cat.to_numpy("float32")]); names = num + list(cat.columns)
yr = D.year.to_numpy(); te = yr == T; tr = np.isin(yr, TRAIN); print(tag, X.shape, "train pos", yH[tr].sum(), "known", yK[tr].sum(), "test pos", yH[te].sum(), f"{time.time()-t0:.0f}s", flush=True)
def fit(m, y):
    c = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, tree_method="hist", n_jobs=8, random_state=0, eval_metric="logloss")   # sweep's best setting, fixed in advance
    t1 = time.time(); c.fit(X[m], y[m]); print(f"  fit rows {int(m.sum()):,} pos {int(y[m].sum())} {time.time()-t1:.0f}s", flush=True); return c
S = {a: np.full(len(D), np.nan, "float32") for a in ("same_year", "forward", "forward_all", "known_by_t")}; rows = []; imp = []
for k in range(5):
    q = te & (fold == k)
    for a, m, y in (("same_year", te & (fold != k), yH), ("forward", tr & (fold != k), yH), ("known_by_t", tr & (fold != k), yK)):
        if FS != "BASE" and a in ("same_year",) and FS != "ALL_MIX_PEER_TEMP": continue
        c = fit(m, y); S[a][q] = c.predict_proba(X[q])[:, 1]; rows.append(dict(t=T, fs=FS, H=H, arm=a, fold=k, train_pos=int(y[m].sum()), **metrics(yH[q], S[a][q])))
        if a == "known_by_t": imp.append(pd.Series(c.get_booster().get_score(importance_type="gain")).rename(lambda s: names[int(s[1:])]))
c = fit(tr, yH); S["forward_all"][te] = c.predict_proba(X[te])[:, 1]
# simple baselines: specialty rate learned from the same training rows (smoothed), and total payment
r = pd.DataFrame(dict(t=D.ptype[tr], y=yH[tr])).groupby("t").y.agg(["sum", "size"]); b0 = yH[tr].mean(); rate = (r["sum"] + 1000 * b0) / (r["size"] + 1000)
S["specialty_only"] = D.ptype.map(rate).fillna(b0).to_numpy("float32"); S["payment_only"] = D.P_Tot_Mdcr_Pymt_Amt.fillna(0).to_numpy("float32")
out = D.loc[te, ["npi", "year", "ptype"]].assign(fold=fold[te], y=yH[te], rule=D.npi[te].map(rule).to_numpy(), new=~D.npi[te].isin(set(D.npi[tr])).to_numpy())
for a, s in S.items():
    if np.isnan(s[te]).any(): continue
    out[a] = s[te]; rows.append(dict(t=T, fs=FS, H=H, arm=a, fold=-1, train_pos=np.nan, **metrics(yH[te], s[te])))
out.to_parquet(o / f"scores_{tag}.parquet", index=False); R = pd.DataFrame(rows); R.to_csv(o / f"metrics_{tag}.csv", index=False)
pd.concat(imp, axis=1).fillna(0).mean(axis=1).sort_values(ascending=False).head(40).to_csv(o / f"gain_{tag}.csv")
print(R.groupby("arm")[["auc", "auprc", "p100", "recall1pct"]].mean().round(4).to_string()); print(f"FINISHED OK {tag} {time.time()-t0:.0f}s")
