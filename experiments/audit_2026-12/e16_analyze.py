"""E16, part 2: corrected numbers for peer-relative change alone, in the format of e8 (by_lead) and e9 (period_contrasts). Same bootstrap draws. No fitting.
The saved TEMP_PEER rows (peer rank plus peer-relative change) are recomputed as well and must match e8 and e9."""
from common import *
o = RES / "e16"; first = pd.read_parquet(RES / "leie_events.parquet").groupby("NPI").date.min(); pd.set_option("display.width", 220); OUT = []; PER = []; per = lambda t: np.where(t <= 2019, "pre", np.where(t <= 2021, "covid", "post"))
def place(y, r):
    neg = np.sort(r[y == 0]); v = r[y == 1]; return (np.searchsorted(neg, v, "left") + np.searchsorted(neg, v, "right")) / 2 / len(neg)
for H, yrs in ((2, range(2017, 2024)), (3, range(2018, 2023))):
    P = pd.read_parquet(RES / f"e8/placements_H{H}.parquet"); P = P[P.m.isin(["BASE|forward", "TEMP|forward", "TEMP_PEER|forward"])]; new = []; chk = []
    for t in yrs:
        D = pd.read_parquet(o / f"scores_t{t}_H2_PCHG.parquet") if H == 2 else pd.read_parquet(RES / f"e13/scores_t{t}_PCHG.parquet").rename(columns={"std": "forward"}); y = D.y.to_numpy() if H == 2 else (D.lead > 0).astype(int).to_numpy()
        r = D.groupby("fold").forward.rank(pct=True).to_numpy("float64"); k = int(np.ceil(.01 * len(y))); new.append(D.loc[y == 1, ["npi"]].assign(t=t, m="PCHG|forward", pl=place(y, r), top1=(r[y == 1] >= np.partition(r, len(r) - k)[len(r) - k]).astype(float)))
    new = pd.concat(new); mo = (new.npi.map(first) - pd.to_datetime(new.t.astype(str) + "-12-31")).dt.days / 30.44; new["lead"] = np.where(mo <= 12, "01-12", np.where(mo <= 24, "13-24", "25-36")); P = pd.concat([P, new])
    W = {c: P.pivot_table(index=["npi", "t", "lead"], columns="m", values=c) for c in ("pl", "top1")}; assert not W["pl"].isna().any().any(); ix = W["pl"].index; u, inv = np.unique(ix.get_level_values(0), return_inverse=True); B = np.random.default_rng(0).multinomial(len(u), np.ones(len(u)) / len(u), size=2000)[:, inv].astype(float); ld, t = ix.get_level_values(2).to_numpy(), ix.get_level_values(1).to_numpy()
    def ci(v, m): b = (B[:, m] * v[m]).sum(1) / B[:, m].sum(1); return [int(m.sum()), v[m].mean(), *np.percentile(b, [2.5, 97.5])]
    sets = {"all": ld != "", **{x: ld == x for x in np.unique(ld)}, "t>=2019": t >= 2019, "pre 17-19": t <= 2019, "covid 20-21": (t >= 2020) & (t <= 2021), "post 22-23": t >= 2022}
    for c in W:
        for m in ("PCHG|forward", "TEMP_PEER|forward"):
            for n, k in sets.items():
                OUT.append([H, c, m, "", n, *ci(W[c][m].to_numpy(), k)])
                for b in ("BASE|forward", "TEMP|forward") + (("PCHG|forward",) if m[0] == "T" else ()): OUT.append([H, c, m, "minus " + b, n, *ci((W[c][m] - W[c][b]).to_numpy(), k)])
    P["p"] = per(P.t); w = P[P.m == "BASE|forward"].lead.value_counts(normalize=True)
    for m in ("PCHG|forward", "TEMP_PEER|forward"):
        q = P[P.m == m].sort_values(["t", "npi"]); u, inv = np.unique(q.npi, return_inverse=True); BB = np.vstack([np.ones(len(q)), np.random.default_rng(0).multinomial(len(u), np.ones(len(u)) / len(u), size=2000)[:, inv]]).astype(float); v = q.pl.to_numpy(); mean = lambda k: (BB[:, k] * v[k]).sum(1) / BB[:, k].sum(1)
        raw = {p: mean((q.p == p).to_numpy()) for p in ("pre", "covid", "post")}; std = {p: sum(w[l] * mean(((q.p == p) & (q.lead == l)).to_numpy()) for l in w.index) for p in raw}
        for n, d in (("raw", raw), ("standardised", std)):
            for a, b in (("covid", "pre"), ("post", "pre"), ("post", "covid")): x = d[a] - d[b]; PER.append(dict(H=H, model=m, kind=n, contrast=f"{a} - {b}", diff=x[0], lo=np.nanpercentile(x[1:], 2.5), hi=np.nanpercentile(x[1:], 97.5)))
Q = pd.DataFrame(OUT, columns=["H", "measure", "model", "versus", "subset", "n_pos", "est", "lo", "hi"]); Q.to_csv(o / "by_lead.csv", index=False); R = pd.DataFrame(PER); R.to_csv(o / "period_contrasts.csv", index=False)
old = pd.concat([pd.read_csv(RES / f"e8/by_lead_H{h}.csv", keep_default_na=False) for h in (2, 3)]); K = ["H", "measure", "model", "versus", "subset"]; z = Q[Q.model.eq("TEMP_PEER|forward") & ~Q.versus.eq("minus PCHG|forward")].merge(old, on=K, suffixes=("", "_old")); print("rows compared with e8", len(z), "largest difference", float(np.abs(z[["est", "lo", "hi"]].to_numpy() - z[["est_old", "lo_old", "hi_old"]].astype(float).to_numpy()).max()))
z = R[R.model.eq("TEMP_PEER|forward")].merge(pd.read_csv(RES / "e8/period_contrasts.csv"), on=["H", "model", "kind", "contrast"], suffixes=("", "_old")); print("rows compared with e9", len(z), "largest difference", float(np.abs(z[["diff", "lo", "hi"]].to_numpy() - z[["diff_old", "lo_old", "hi_old"]].to_numpy()).max()))
Q["v"] = [f"{e:.3f} [{l:.3f},{h:.3f}]" for e, l, h in zip(Q.est, Q.lo, Q.hi)]; print(Q.pivot(index=["H", "measure", "model", "versus"], columns="subset", values="v").to_string()); print(R.round(3).to_string(index=False)); print("FINISHED OK")
