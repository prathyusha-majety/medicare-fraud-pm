"""E8: is the year-over-year signal early warning or a trace of enforcement already under way? No fitting.
Uses E2 and E7 scores. Months to exclusion are counted from 31 Dec of the scored year."""
from common import *
o = RES / "e8"; o.mkdir(parents=True, exist_ok=True); first = pd.read_parquet(RES / "leie_events.parquet").groupby("NPI").date.min(); pd.set_option("display.width", 200)
# 1. how billing changes before exclusion, against all other providers
R = []
for t in range(2017, 2024):
    a, b = (pd.read_parquet(PANEL / f"panel_{y}.parquet", columns=["npi", "P_Tot_Mdcr_Pymt_Amt", "P_Tot_Srvcs"]).set_index("npi") for y in (t, t - 1))
    fx = pd.Series(a.index, index=a.index).map(first); e = pd.Timestamp(f"{t}-12-31"); a = a[~(fx <= e)]; fx = fx[a.index]
    ch = (a.P_Tot_Mdcr_Pymt_Amt / b.P_Tot_Mdcr_Pymt_Amt.reindex(a.index)); mo = (fx - e).dt.days / 30.44
    R.append(pd.DataFrame(dict(t=t, ratio=ch, g=np.select([mo.isna(), mo <= 12, mo <= 24, mo <= 36], ["not listed", "01-12 months", "13-24 months", "25-36 months"], "later"))))
R = pd.concat(R); g = R.groupby("g").ratio; r = pd.DataFrame(dict(n=R.groupby("g").size(), no_previous_year=g.apply(lambda x: x.isna().mean()), median_ratio=g.median(), fell_over_50pct=g.apply(lambda x: (x.dropna() < .5).mean()), rose_over_50pct=g.apply(lambda x: (x.dropna() > 1.5).mean())))
print(r.round(3).to_string()); r.to_csv(o / "billing_change_by_lead.csv")
# 2. detection by months to exclusion, for every feature set, on the same providers
def place(y, r):
    neg = np.sort(r[y == 0]); v = r[y == 1]; return (np.searchsorted(neg, v, "left") + np.searchsorted(neg, v, "right")) / 2 / len(neg)
for H in (2, 3):
    P = []
    for f in sorted((RES / f"e2_H{H}").glob("scores_*.parquet")) + sorted((RES / f"e7_H{H}").glob("scores_*.parquet")):
        t, fs = f.stem.replace("scores_t", "").split("_", 1); D = pd.read_parquet(f); y = D.y.to_numpy(); q = D.loc[y == 1, ["npi"]].assign(t=int(t)); k = int(np.ceil(.01 * len(y)))
        for a in [c for c in ("forward", "fwd_1y", "fwd_1y_old", "same_year") if c in D]:
            if fs == "BASE" and a == "same_year" and (RES / f"e7_H{H}/scores_t{t}_BASE_SIZE.parquet").exists(): continue
            r = D.groupby("fold")[a].rank(pct=True).to_numpy("float64"); P.append(q.assign(m=f"{fs}|{a}", pl=place(y, r), top1=(r[y == 1] >= np.partition(r, len(r) - k)[len(r) - k]).astype(float)))
    P = pd.concat(P); mo = (P.npi.map(first) - pd.to_datetime(P.t.astype(str) + "-12-31")).dt.days / 30.44; P["lead"] = np.where(mo <= 12, "01-12", np.where(mo <= 24, "13-24", "25-36")); P.to_parquet(o / f"placements_H{H}.parquet", index=False)
    W = {c: P.pivot_table(index=["npi", "t", "lead"], columns="m", values=c) for c in ("pl", "top1")}; ix = W["pl"].index; u, inv = np.unique(ix.get_level_values(0), return_inverse=True); B = np.random.default_rng(0).multinomial(len(u), np.ones(len(u)) / len(u), size=2000)[:, inv].astype(float); ld, t = ix.get_level_values(2).to_numpy(), ix.get_level_values(1).to_numpy()
    def ci(v, m):
        m = m & np.isfinite(v); b = (B[:, m] * v[m]).sum(1) / B[:, m].sum(1); return [int(m.sum()), v[m].mean(), *np.percentile(b, [2.5, 97.5])]
    rows = []; sets = {"all": ld != "", **{x: ld == x for x in np.unique(ld)}, "t>=2019": t >= 2019, "pre 17-19": t <= 2019, "covid 20-21": (t >= 2020) & (t <= 2021), "post 22-23": t >= 2022}
    for c in W:
        for m in W[c]:
            for n, k in sets.items(): rows.append([H, c, m, "", n, *ci(W[c][m].to_numpy(), k)])
        for a, b in (("TEMP|forward", "BASE|forward"), ("TEMP_UP|forward", "BASE|forward"), ("TEMP_LAG|forward", "BASE|forward"), ("TEMP_UP|forward", "TEMP|forward"), ("TEMP_PEER|forward", "TEMP|forward"), ("TEMP_PEER|forward", "BASE|forward"), ("BASE_SIZE|fwd_1y", "BASE_SIZE|same_year"), ("BASE_SIZE|fwd_1y_old", "BASE_SIZE|fwd_1y")):
            if a in W[c] and b in W[c]:
                for n, k in sets.items(): rows.append([H, c, a, "minus " + b, n, *ci((W[c][a] - W[c][b]).to_numpy(), k)])
    Q = pd.DataFrame(rows, columns=["H", "measure", "model", "versus", "subset", "n_pos", "est", "lo", "hi"]); Q.to_csv(o / f"by_lead_H{H}.csv", index=False)
    Q["v"] = [f"{e:.3f} [{l:.3f},{h:.3f}]" for e, l, h in zip(Q.est, Q.lo, Q.hi)]; print(f"\n== H={H}", Q[Q.model.eq("BASE|forward") & Q.measure.eq("pl") & Q.versus.eq("")].set_index("subset").n_pos.to_dict()); print(Q.pivot(index=["measure", "model", "versus"], columns="subset", values="v").to_string())
print("FINISHED OK")
