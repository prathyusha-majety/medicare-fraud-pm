"""E1: provider-clustered bootstrap on the saved test scores (no refitting). usage: e1_saved_scores.py MODEL_FILE_PREFIX GROUP"""
import sys
from common import *
pre, grp = sys.argv[1], sys.argv[2]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
o = RES / "e1"; o.mkdir(parents=True, exist_ok=True)
P = DATA / "processed/part_b/labeled"
d = pd.read_parquet(P / "part_b_labeled_2019_2023.parquet", columns=["Rndrng_NPI", "year", "Rndrng_Prvdr_Type", "fraud"])
fd = pd.read_parquet(DATA / "results/part_b/xgb_prior_threshold/folds_by_npi.parquet").set_index("Rndrng_NPI").fold
d["fold"] = d.Rndrng_NPI.map(fd).to_numpy(); s = np.full(len(d), np.nan)
for k in range(5): s[(d.fold == k).to_numpy()] = np.load(DATA / f"results/part_b/{grp}/scores/{pre}__fold{k}.npy")
assert not np.isnan(s).any()
# put folds on one scale (rank within fold), so that pooling five models does not mix score scales
d["s"] = pd.Series(s).groupby(d.fold.to_numpy()).rank(pct=True).to_numpy()
y, r = d.fraud.to_numpy(), d.s.to_numpy()
# AUC as the mean over fraud rows of the share of non-fraud rows ranked lower: a cluster bootstrap over fraud providers (the dominant variance term)
def placement(y, r):
    neg = np.sort(r[y == 0]); v = r[y == 1]
    return (np.searchsorted(neg, v, "left") + np.searchsorted(neg, v, "right")) / 2 / len(neg)
f = d[y == 1].copy(); f["pl"] = placement(y, r)
f["pl_year"] = np.nan; f["pl_type"] = np.nan; f["pl_yt"] = np.nan
for c, g in (("pl_year", ["year"]), ("pl_type", ["Rndrng_Prvdr_Type"]), ("pl_yt", ["year", "Rndrng_Prvdr_Type"])):
    for _, i in d.groupby(g, observed=True).indices.items():
        yy = y[i]
        if yy.any() and not yy.all(): f.loc[d.index[i][yy == 1], c] = placement(yy, r[i])
f["top1"] = f.s >= 1 - 0.01
k1 = np.sort(r)[-int(np.ceil(.01 * len(r)))]; f["top1"] = (f.s >= k1).astype(float)
rng = np.random.default_rng(0); u, inv = np.unique(f.Rndrng_NPI, return_inverse=True); W = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=B)[:, inv].astype(float)
rows = []
def add(name, v, mask=None):
    v = np.asarray(v, float); m = np.isfinite(v) if mask is None else np.isfinite(v) & np.asarray(mask)
    bs = (W[:, m] * v[m]).sum(1) / W[:, m].sum(1); rows.append(dict(model=pre, measure=name, n_pos=int(m.sum()), n_npi=f[m].Rndrng_NPI.nunique(), est=v[m].mean(), lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5)))
add("AUC pooled", f.pl); add("AUC within year", f.pl_year); add("AUC within specialty", f.pl_type); add("AUC within year x specialty", f.pl_yt); add("Recall top 1%", f.top1)
l = pd.read_parquet(P / "leie_cumulative_2019_2023.parquet").set_index("NPI"); f["rule"] = f.Rndrng_NPI.map(l.EXCLTYPE.str.strip()); f["lead"] = f.Rndrng_NPI.map(l.EXCLDATE.dt.year) - f.year
for a in sorted(f.rule.unique()): add(f"AUC rule {a}", f.pl, f.rule == a)
for a in range(0, 8): add(f"AUC lead {a}y", f.pl_year, f.lead == a)
for a in range(2019, 2024): add(f"AUC year {a}", f.pl_year, f.year == a)
rows = pd.DataFrame(rows); rows.to_csv(o / f"{pre}.csv", index=False); print(rows.round(4).to_string(index=False))
f[["Rndrng_NPI", "year", "rule", "lead", "pl", "pl_year", "pl_type", "pl_yt", "top1"]].to_parquet(o / f"{pre}_pos.parquet", index=False)
