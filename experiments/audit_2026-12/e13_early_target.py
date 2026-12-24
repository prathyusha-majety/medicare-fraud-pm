"""E13: can exclusions more than 12 months away be predicted? Forward in time, unseen providers, 36-month window, test years 2018-2022.
usage: e13_early_target.py T FEATURESET   FEATURESET = BASE | CHG | PCHG | ALL (base, service mix, peer rank, peer-relative change)
Training arms, scored on the same test rows:
  std      : positive = excluded within 36 months (the target used so far; must reproduce E2/E7 where the feature set matches)
  early    : positive = excluded in months 13-36; training rows excluded within 12 months are dropped
  early_nc : as early, and training rows whose payments fell by more than half are dropped as well
Evaluation (e13_analyze.py) uses only positives in months 13-36, among all providers and among providers whose billing had not collapsed."""
import sys, time
from features import *
T, FS = int(sys.argv[1]), sys.argv[2]; TRAIN = [T - 5, T - 4, T - 3]; assert TRAIN[0] >= 2013 and T + 3 <= 2025; o = RES / "e13"; o.mkdir(parents=True, exist_ok=True); t0 = time.time()
first, rule = events(); D, G = build(TRAIN + [T], first); fo = folds(D, first)
num = G["AGG"] + G["SBP"] + {"BASE": [], "CHG": G["CHG"] + ["has_prev"], "PCHG": G["PCHG"] + ["has_prev"], "ALL": MIX + G["PEER"] + G["PCHG"] + ["has_prev"]}[FS]
X = np.hstack([D[num].to_numpy("float32"), pd.get_dummies(D[["ptype", "ent"]], dtype="float32").to_numpy("float32")]); yr = D.year.to_numpy(); y12, y24, y36 = (within(D, k) for k in (1, 2, 3)); fell = D.fell.to_numpy()
te = yr == T; tr = np.isin(yr, TRAIN); ARM = {"std": (tr, y36), "early": (tr & ~y12, y36), "early_nc": (tr & ~y12 & ~fell, y36)}; print(T, FS, X.shape, {a: int(y[m].sum()) for a, (m, y) in ARM.items()}, "test positives 13-36", int((te & y36 & ~y12).sum()), f"{time.time()-t0:.0f}s", flush=True)
S = {a: np.full(len(D), np.nan, "float32") for a in ARM}
for k in range(5):
    q = te & (fo == k)
    for a, (m, y) in ARM.items(): m = m & (fo != k); S[a][q] = fit(X[m], y[m].astype("int8")).predict_proba(X[q])[:, 1]
    print("fold", k, f"{time.time()-t0:.0f}s", flush=True)
out = D.loc[te, ["npi", "year", "ptype", "fell", "has_prev"]].assign(fold=fo[te], lead=np.select([y12, y24, y36], [1, 2, 3], 0)[te], rule=D.npi[te].map(rule).to_numpy(), **{a: s[te] for a, s in S.items()}); out.to_parquet(o / f"scores_t{T}_{FS}.parquet", index=False)
c = {"BASE": RES / f"e2_H3/scores_t{T}_BASE.parquet", "CHG": RES / f"e2_H3/scores_t{T}_TEMP.parquet", "PCHG": RES / f"e7_H3/scores_t{T}_TEMP_PEER.parquet"}.get(FS)
if c is not None and c.exists(): z = pd.read_parquet(c).set_index("npi").forward.reindex(out.npi).to_numpy(); print("check against saved scores: rows", len(out), "largest difference", float(np.abs(z - out["std"].to_numpy()).max()), "rank correlation", round(pd.Series(z).corr(pd.Series(out["std"].to_numpy()), method="spearman"), 6))
print(f"FINISHED OK {T} {FS} {time.time()-t0:.0f}s")
