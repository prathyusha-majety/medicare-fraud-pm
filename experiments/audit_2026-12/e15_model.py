"""E15b: what each feature group adds in the forward model (24-month window, unseen providers). usage: e15_model.py T PART   PART = drop | alone
drop : full model, and the full model without each group (what the group adds that the others do not hold), plus held-out SHAP contributions of the full model
alone: a model on each group by itself (what the group holds)"""
import sys, time
from features import *
T, PART = int(sys.argv[1]), sys.argv[2]; TRAIN = [T - 4, T - 3, T - 2]; o = RES / "e15"; o.mkdir(parents=True, exist_ok=True); t0 = time.time(); first, rule = events(); D, G = build(TRAIN + [T], first); fo = folds(D, first)
G = {"specialty": list(pd.get_dummies(D[["ptype", "ent"]]).columns), "aggregated": G["AGG"], "summary": G["SBP"], "service mix": MIX, "peer rank": G["PEER"], "change": G["CHG"] + G["PCHG"] + ["has_prev"]}; cat = pd.get_dummies(D[["ptype", "ent"]], dtype="float32"); names = [c for v in G.values() for c in v]; X = np.hstack([cat.to_numpy("float32"), D[names[cat.shape[1]:]].to_numpy("float32")]); where = np.array([g for g, v in G.items() for _ in v]); assert X.shape[1] == len(where)
y = within(D, 2).astype("int8"); yr = D.year.to_numpy(); te = yr == T; tr = np.isin(yr, TRAIN); ARM = {"full": where != ""} | {"without " + g: where != g for g in G} if PART == "drop" else {"only " + g: where == g for g in G}; print(T, PART, X.shape, "train pos", y[tr].sum(), "test pos", y[te].sum(), f"{time.time()-t0:.0f}s", flush=True); P = []; H = []
for a, c in ARM.items():
    s = np.full(len(D), np.nan, "float32"); Xa = X if c.all() else X[:, c]
    for k in range(5):
        q = te & (fo == k); m = fit(Xa[tr & (fo != k)], y[tr & (fo != k)]); s[q] = m.predict_proba(Xa[q])[:, 1]
        if a == "full":
            i = np.flatnonzero(q & (y == 1)); j = np.random.default_rng(k).choice(np.flatnonzero(q & (y == 0)), 20000, replace=False)
            for w, ii in (("positive", i), ("negative", j)): z = m.get_booster().predict(xgb.DMatrix(X[ii]), pred_contribs=True)[:, :-1]; H.append(pd.DataFrame(dict(t=T, fold=k, who=w, n=len(ii), feature=names, group=where, abs_sum=np.abs(z).sum(0), sum=z.sum(0))))
    q = placements(y[te], s[te], fo[te], D.ptype[te].to_numpy()); P.append(pd.concat([D.loc[te & (y == 1), ["npi", "year"]].reset_index(drop=True), q], axis=1).assign(arm=a)); print(a, int(c.sum()), "AUC", round(q.pl.mean(), 4), "recall", round(q.top1.mean(), 3), f"{time.time()-t0:.0f}s", flush=True)
pd.concat(P).to_parquet(o / f"groups_{PART}_{T}.parquet", index=False)
if H: pd.concat(H).to_csv(o / f"shap_{T}.csv", index=False)
print(f"FINISHED OK {T} {PART} {time.time()-t0:.0f}s")
