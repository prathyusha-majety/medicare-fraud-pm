"""E15b, part 2: what each feature group holds by itself and adds to the rest, with paired provider-clustered intervals, and held-out SHAP totals. No fitting."""
from features import *
o = RES / "e15"; Q = pd.concat([pd.read_parquet(f) for f in sorted(o.glob("groups_*_20*.parquet"))]); W = {c: Q.pivot_table(index=["npi", "year"], columns="arm", values=c) for c in ("pl", "pl_type", "top1")}; b = Boot(W["pl"].index.get_level_values(0).to_numpy(), 5000); rows = []; pd.set_option("display.width", 220, "display.max_rows", 200)
for a in W["pl"]:
    r = dict(arm=a)
    for c in W:
        x = b(W[c][a].to_numpy()); r.update({c: x["est"], c + "_lo": x["lo"], c + "_hi": x["hi"]})
        if a.startswith("without"): x = b((W[c]["full"] - W[c][a]).to_numpy()); r.update({"adds_" + c: x["est"], f"adds_{c}_lo": x["lo"], f"adds_{c}_hi": x["hi"], f"adds_{c}_p": x["p"]})
    rows.append(r)
R = pd.DataFrame(rows); k = R.arm.str.startswith("without"); R.loc[k, "adds_pl_holm"] = holm(R.adds_pl_p[k]); R.to_csv(o / "group_summary.csv", index=False); print("positives", len(W["pl"]), "arms", len(R)); print(R.round(4).to_string(index=False))
H = pd.concat([pd.read_csv(f) for f in sorted(o.glob("shap_*.csv"))]); n = H.drop_duplicates(["t", "fold", "who"]).groupby("who").n.sum(); G = H.groupby(["who", "group", "feature"])[["abs_sum", "sum"]].sum().reset_index(); G["mean_abs"] = G.abs_sum / G.who.map(n); G["mean"] = G["sum"] / G.who.map(n)
T = G.pivot(index=["group", "feature"], columns="who", values=["mean_abs", "mean"]); T.columns = [f"{a}_{b_}" for a, b_ in T.columns]; T = T.sort_values("mean_abs_positive", ascending=False).reset_index(); T.to_csv(o / "shap_features.csv", index=False); g = T.groupby("group")[["mean_abs_positive", "mean_abs_negative"]].sum(); g["share_positive"] = g.mean_abs_positive / g.mean_abs_positive.sum(); g["share_negative"] = g.mean_abs_negative / g.mean_abs_negative.sum(); g.to_csv(o / "shap_groups.csv"); print(n.to_dict()); print(g.round(3).to_string()); print(T.head(30).round(4).to_string(index=False)); print("FINISHED OK")
