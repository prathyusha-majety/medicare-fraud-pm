"""E15a, part 3: exclusion rate by value band for each feature, relative to the average provider of the same year. Bands use the true share of other providers in each band, so ties are handled. No fitting."""
from features import *
o = RES / "e15"; Y = range(2014, 2024); P = pd.concat([pd.read_parquet(o / f"pos_{y}.parquet", columns=["npi", "year", "group", "feature", "pl", "rule"]) for y in Y], ignore_index=True); N = pd.concat([pd.read_csv(o / f"neg_{y}.csv") for y in Y], ignore_index=True); BIN = [f"b{i}" for i in range(20)]; rows = []
for (g, f), p in P.groupby(["group", "feature"], sort=False):
    n = N[(N.feature == f) & (N.group == g)]; q = np.append(n[BIN].sum().to_numpy().reshape(10, 2).sum(1), n.miss_neg.sum()).astype(float); q /= q.sum(); pl = p.pl.to_numpy(); k = np.where(np.isfinite(pl), np.minimum((np.nan_to_num(pl) * 10).astype(int), 9), 10); b = Boot(p.npi.to_numpy())
    # join bands that are empty because of ties to the next one that holds providers
    for i in range(11):
        if q[i] > 0: x = b((k == i).astype(float)); rows.append(dict(group=g, feature=f, band="missing" if i == 10 else str(i + 1), share_others=q[i], positives=int((k == i).sum()), ratio=x["est"] / q[i], lo=x["lo"] / q[i], hi=x["hi"] / q[i]))
R = pd.DataFrame(rows); R.to_csv(o / "shapes.csv", index=False); pd.set_option("display.width", 200, "display.max_rows", 400)
print(R.pivot(index="feature", columns="band", values="ratio").reindex(columns=[str(i) for i in range(1, 11)] + ["missing"]).round(2).to_string()); print("check: weighted mean of ratios is 1:", (R.ratio * R.share_others).groupby(R.feature).sum().round(6).agg(["min", "max"]).tolist()); print("FINISHED OK")
