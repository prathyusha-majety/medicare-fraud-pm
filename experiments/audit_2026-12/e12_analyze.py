"""E12, part 2: paired, provider-clustered differences from the current data (one row per provider and year). No fitting. Holm correction over the 14 AUC comparisons."""
from features import *
o = RES / "e12"; MS = ["xgb", "lgbm", "catboost", "et", "rf", "brf", "lr"]; VS = ["split_rows", "added_features"]; pd.set_option("display.width", 220)
F = pd.concat([pd.read_csv(f) for f in o.glob("folds_*.csv")]); print("fits", len(F), "largest AUC difference from notebook 19:", (F.auc - F.notebook).abs().max())
L = lambda v, m: pd.read_parquet(o / f"pos_{v}_{m}.parquet").set_index(["npi", "year"]).sort_index(); base = {m: L("baseline", m) for m in MS}; ix = base["xgb"].index; b = Boot(ix.get_level_values(0).to_numpy(), 5000)
e = pd.read_parquet(RES / "e1/xgb__none__0_pos.parquet"); print("check against E1, XGBoost AUC", round(e.pl.mean(), 5), round(base["xgb"].pl.mean(), 5), "recall", round(e.top1.mean(), 4), round(base["xgb"].top1.mean(), 4)); rows = []
for m in MS:
    for v in ["baseline"] + VS:
        q = L(v, m); assert (q.index == ix).all(); r = dict(model=m, variant=v)
        for c in ("pl", "pl_type", "top1"):
            x = b(q[c]); r.update({c: x["est"], c + "_lo": x["lo"], c + "_hi": x["hi"]})
            if v != "baseline": x = b(q[c] - base[m][c]); r.update({"d_" + c: x["est"], f"d_{c}_lo": x["lo"], f"d_{c}_hi": x["hi"], f"d_{c}_p": x["p"]})
        rows.append(r)
R = pd.DataFrame(rows); k = R.variant != "baseline"; R.loc[k, "d_pl_holm"] = holm(R.d_pl_p[k]); R.to_csv(o / "summary.csv", index=False); print(R[["model", "variant", "pl", "d_pl", "d_pl_lo", "d_pl_hi", "d_pl_holm", "d_pl_type", "d_pl_type_lo", "d_pl_type_hi", "top1", "d_top1", "d_top1_lo", "d_top1_hi"]].round(4).to_string(index=False)); print("FINISHED OK")
