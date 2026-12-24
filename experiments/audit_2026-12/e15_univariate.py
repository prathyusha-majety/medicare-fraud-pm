"""E15a: every feature against later exclusion, one billing year per run. Descriptive; no model is fitted and nothing here selects features for a test.
Positive = first exclusion within 24 months of 31 December. Every year 2014-2023 has a full window. usage: e15_univariate.py YEAR
Saves, per positive provider-year and feature, the value and its placement among negatives (all, and same specialty), plus summaries of the negatives."""
import sys, time, duckdb
from scipy.stats import rankdata
from features import *
T = int(sys.argv[1]); o = RES / "e15"; o.mkdir(parents=True, exist_ok=True); t0 = time.time(); first, rule = events(); D, G = build([T], first)
if T >= 2019:                                     # 25 chronic-condition shares; blanked values stay missing
    n = f"Medicare_Physician_Other_Practitioners_by_Provider_{T}"; f = DATA / "raw/part_b" / n / (n + ".csv"); h = [c for c in pd.read_csv(f, nrows=0).columns if c.startswith("Bene_CC_")]
    c = duckdb.connect(); c.execute("SET threads=8"); c = c.execute(f"SELECT lpad(trim(Rndrng_NPI),10,'0') npi, {', '.join(f'TRY_CAST({x} AS DOUBLE) {x}' for x in h)} FROM read_csv('{f}', header=true, all_varchar=true)").df().drop_duplicates("npi").set_index("npi"); D = pd.concat([D, c.reindex(D.npi).reset_index(drop=True).astype("float32")], axis=1); G["CC"] = h
G["CHG"] = G["CHG"] + ["has_prev"]; y = within(D, 2).astype(int); neg, pos = y == 0, y == 1; mo = ((D.fx - D.eoy).dt.days / 30.44).to_numpy(); groups = [v for v in D.groupby("ptype").indices.values() if pos[v].any()]; print(T, len(D), "positives", pos.sum(), {k: len(v) for k, v in G.items()}, f"{time.time()-t0:.0f}s", flush=True)
key = D.loc[pos, ["npi", "year", "ptype", "ent"]].assign(months=mo[pos], rule=D.npi[pos].map(rule).to_numpy()).reset_index(drop=True); P = []; N = []
for g, fs in G.items():
    for c in fs:
        x = D[c].to_numpy("float64"); x[~np.isfinite(x)] = np.nan; ok = ~np.isnan(x); a, b = x[neg & ok], x[pos & ok]
        pl = np.full(len(D), np.nan); sa = np.sort(a); pl[pos & ok] = (np.searchsorted(sa, b, "left") + np.searchsorted(sa, b, "right")) / 2 / len(sa); pt = np.full(len(D), np.nan)
        for v in groups:
            v = v[ok[v]]; vn, vp = np.sort(x[v[neg[v]]]), v[pos[v]]
            if len(vn) and len(vp): pt[vp] = (np.searchsorted(vn, x[vp], "left") + np.searchsorted(vn, x[vp], "right")) / 2 / len(vn)
        P.append(key.assign(group=g, feature=c, value=x[pos], pl=pl[pos], pl_type=pt[pos])); cnt = np.bincount(np.minimum((((rankdata(sa) - .5) / len(sa)) * 20).astype(int), 19), minlength=20); lx = lambda z: np.sign(z) * np.log1p(np.abs(z)); r = dict(year=T, group=g, feature=c, n_neg=int(neg.sum()), miss_neg=int((neg & ~ok).sum()), n_pos=int(pos.sum()), miss_pos=int((pos & ~ok).sum()), p25=sa[len(sa) // 4], p50=sa[len(sa) // 2], p75=sa[3 * len(sa) // 4], **{f"b{i}": int(cnt[i]) for i in range(20)})
        for s, z in (("raw", x[ok]), ("log", lx(x[ok])), ("rank", rankdata(x[ok]))): r["r_" + s] = np.corrcoef(z, y[ok])[0, 1] if z.std() > 0 else np.nan
        N.append(r)
pd.concat(P, ignore_index=True).to_parquet(o / f"pos_{T}.parquet", index=False); pd.DataFrame(N).to_csv(o / f"neg_{T}.csv", index=False)
D[neg].groupby(["ptype", "ent"]).size().rename("n").reset_index().assign(year=T).to_csv(o / f"neg_groups_{T}.csv", index=False)
D.loc[np.random.default_rng(T).choice(np.flatnonzero(neg), 20000, replace=False), [c for v in G.values() for c in v]].assign(year=T).to_parquet(o / f"sample_{T}.parquet", index=False); print(f"FINISHED OK {T} {time.time()-t0:.0f}s")
