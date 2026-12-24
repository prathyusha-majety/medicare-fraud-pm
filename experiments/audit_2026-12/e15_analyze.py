"""E15a, part 2: one table per feature from the yearly files. Descriptive. Billing years 2014-2023 (chronic conditions 2019-2023), 24-month window.
auc       : chance that a later-excluded provider has a higher value than another provider of the same year (0.5 = no relation)
rank_corr : 2*auc-1, a correlation from -1 to 1 that does not shrink when positives are rare
auc_type  : the same comparison inside the provider's own specialty and year
auc_shape : out-of-sample AUC of the exclusion rate by 20 value bands plus a 'missing' band, so U-shapes and missingness count (provider-grouped 5 folds)
Intervals: provider bootstrap. p: provider-clustered z test; q: Benjamini-Hochberg over all features."""
from features import *
from scipy.stats import norm
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
o = RES / "e15"; Y = range(2014, 2024); P = pd.concat([pd.read_parquet(o / f"pos_{y}.parquet") for y in Y], ignore_index=True); N = pd.concat([pd.read_csv(o / f"neg_{y}.csv") for y in Y], ignore_index=True); pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 40)
u = np.sort(P.npi.unique()); fold = pd.Series(np.random.default_rng(1).permutation(np.arange(len(u)) % 5), index=u); one = P[P.feature == PAY]; print("positive provider-years", len(one), "providers", len(u), one.year.value_counts().sort_index().to_dict())
def cl(v, g):                                       # clustered standard error of a mean
    k = np.isfinite(v); v, g = v[k], g[k]; return np.sqrt((pd.Series(v - v.mean()).groupby(g).sum() ** 2).sum()) / len(v)
rows = []; BIN = [f"b{i}" for i in range(20)]
for (g, f), p in P.groupby(["group", "feature"], sort=False):
    n = N[(N.feature == f) & (N.group == g)]; p = p.reset_index(drop=True); npi = p.npi.to_numpy(); b = Boot(npi); pl, pt = p.pl.to_numpy(), p.pl_type.to_numpy(); a, t = b(pl), b(pt); ok = np.isfinite(pl); w = n.n_pos / n.n_pos.sum()
    r = dict(group=g, feature=f, n_pos=len(p), auc=a["est"], auc_lo=a["lo"], auc_hi=a["hi"], rank_corr=2 * a["est"] - 1, auc_type=t["est"], auc_type_lo=t["lo"], auc_type_hi=t["hi"], p=2 * norm.sf(abs(a["est"] - .5) / cl(pl, npi)), p_type=2 * norm.sf(abs(t["est"] - .5) / cl(pt, npi)),
             pearson=(n.r_raw * w).sum(), pearson_log=(n.r_log * w).sum(), spearman=(n.r_rank * w).sum(), miss_pos=n.miss_pos.sum() / n.n_pos.sum(), miss_neg=n.miss_neg.sum() / n.n_neg.sum(), median_pos=p.value.median(), median_neg=(n.p50 * n.n_neg).sum() / n.n_neg.sum())
    # shape: rate by band learned on four folds of providers, scored on the fifth
    q = np.append(n[BIN].sum().to_numpy(), n.miss_neg.sum()).astype(float); q /= q.sum(); k = np.where(ok, np.minimum((np.nan_to_num(pl) * 20).astype(int), 19), 20); fo = fold.reindex(npi).to_numpy(); s = np.empty(len(p))
    for j in range(5):
        c = np.bincount(k[fo != j], minlength=21); l = (c + 20 * q) / (c.sum() + 20) / np.maximum(q, 1e-9); z = l[k[fo == j]]; s[fo == j] = [(q[l < x].sum() + .5 * q[l == x].sum()) for x in z]
    h = b(s); r.update(auc_shape=h["est"], auc_shape_lo=h["lo"], auc_shape_hi=h["hi"])
    r.update({f"lift_d{i+1}": 10 * np.mean(np.minimum((pl[ok] * 10).astype(int), 9) == i) for i in range(10)})
    m, y = p.months.to_numpy(), p.year.to_numpy(); rl = p.rule.to_numpy()
    for nm, z in (("1to12m", m <= 12), ("13to24m", m > 12), ("a1", rl == "1128a1"), ("b4", rl == "1128b4"), ("2014_19", y <= 2019), ("2020_21", (y >= 2020) & (y <= 2021)), ("2022_23", y >= 2022), ("2020_23", y >= 2020)):
        x = b(pl, z); r.update({f"auc_{nm}": x["est"], f"auc_{nm}_lo": x["lo"], f"auc_{nm}_hi": x["hi"]}); r[f"type_{nm}"] = b(pt, z)["est"]
    if (y <= 2019).any():                           # strength (distance from 0.5 in the overall direction) after 2019 minus before 2020; same draws, so providers in both periods are handled
        sg = np.sign(a["est"] - .5); mean = lambda v, z: (b.W[:, z] * v[z]).sum(1) / b.W[:, z].sum(1); e, l = (y <= 2019) & ok, (y >= 2020) & ok; d = sg * (mean(pl, l) - mean(pl, e)); r.update(change=sg * (pl[l].mean() - pl[e].mean()), change_lo=np.percentile(d, 2.5), change_hi=np.percentile(d, 97.5), p_change=2 * norm.sf(abs(pl[l].mean() - pl[e].mean()) / d.std()))
        e, l = (y <= 2019) & np.isfinite(pt), (y >= 2020) & np.isfinite(pt); sg = np.sign(t["est"] - .5); d = sg * (mean(pt, l) - mean(pt, e)); r.update(change_type=sg * (pt[l].mean() - pt[e].mean()), change_type_lo=np.percentile(d, 2.5), change_type_hi=np.percentile(d, 97.5))
    rows.append(r)
R = pd.DataFrame(rows)
def bh(p):
    p = p.to_numpy(float); k = np.isfinite(p); q = np.full(len(p), np.nan); x = p[k]; i = np.argsort(x); z = np.minimum.accumulate((x[i] * len(x) / np.arange(1, len(x) + 1))[::-1])[::-1]; v = np.empty(len(x)); v[i] = np.minimum(z, 1); q[k] = v; return q
R["q"], R["q_type"], R["q_change"] = bh(R.p), bh(R.p_type), bh(R.p_change)
# redundancy: Spearman correlation among other providers, average-linkage groups at |rho| >= 0.8 (labels are not used)
S = pd.concat([pd.read_parquet(o / f"sample_{y}.parquet") for y in Y], ignore_index=True).drop(columns="year"); C = S.rank().corr(min_periods=2000).fillna(0); C = C.loc[R.feature, R.feature]; M = 1 - C.abs().to_numpy(); np.fill_diagonal(M, 0); M = (M + M.T) / 2; R["cluster"] = fcluster(linkage(squareform(M, checks=False), "average"), .2, "distance"); R["cluster_size"] = R.groupby("cluster").feature.transform("size"); C.round(4).to_csv(o / "feature_correlation.csv")
R["strength"] = (R.auc - .5).abs(); R["strength_type"] = (R.auc_type - .5).abs(); R = R.sort_values("strength", ascending=False); R.to_csv(o / "feature_table.csv", index=False)
print("features", len(R), "distinct groups at |rho|>=0.8:", R.cluster.nunique(), "| q<.05 overall", int((R.q < .05).sum()), "| q<.05 inside specialty", int((R.q_type < .05).sum()), "| changed after 2019 q<.05", int((R.q_change < .05).sum()))
c = ["group", "feature", "rank_corr", "auc", "auc_lo", "auc_hi", "auc_type", "auc_type_lo", "auc_type_hi", "auc_shape", "pearson", "spearman", "q", "q_type", "miss_pos", "miss_neg", "median_pos", "median_neg", "auc_1to12m", "auc_13to24m", "auc_2014_19", "auc_2020_23", "change", "q_change", "cluster", "cluster_size"]; print(R[c].round(4).to_string(index=False))
# specialty and provider type
G = pd.concat([pd.read_csv(o / f"neg_groups_{y}.csv") for y in Y]); s = pd.DataFrame(dict(n=G.groupby("ptype").n.sum(), pos=one.groupby("ptype").size(), npi=one.groupby("ptype").npi.nunique())).fillna(0); s["n"] += s.pos; s["per_10000"] = 1e4 * s.pos / s.n; s["ratio"] = s.per_10000 / (1e4 * s.pos.sum() / s.n.sum()); b = Boot(one.npi.to_numpy())
ci = {t: b((one.ptype == t).to_numpy().astype(float)) for t in s.index[s.pos >= 10]}; s["lo"] = pd.Series({t: 1e4 * v["lo"] * s.pos.sum() / s.n[t] for t, v in ci.items()}); s["hi"] = pd.Series({t: 1e4 * v["hi"] * s.pos.sum() / s.n[t] for t, v in ci.items()}); s = s.sort_values("pos", ascending=False); s.to_csv(o / "specialty_rates.csv"); print(s.head(30).round(3).to_string()); print("overall per 10,000", round(1e4 * s.pos.sum() / s.n.sum(), 3)); e = pd.DataFrame(dict(n=G.groupby("ent").n.sum(), pos=one.groupby("ent").size())); e["per_10000"] = 1e4 * e.pos / (e.n + e.pos); e.to_csv(o / "entity_rates.csv"); print(e.to_string()); print("FINISHED OK e15a analysis")
