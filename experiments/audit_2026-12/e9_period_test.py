"""E9: do test periods differ? Unpaired difference in within-year AUC, raw and standardised to one mix of months-to-exclusion. No fitting."""
from common import *
o = RES / "e8"; rows = []; per = lambda t: np.where(t <= 2019, "pre", np.where(t <= 2021, "covid", "post"))
for H in (2, 3):
    P = pd.read_parquet(o / f"placements_H{H}.parquet"); P["p"] = per(P.t); w = P[P.m == "BASE|forward"].lead.value_counts(normalize=True)
    for m in ("BASE|forward", "TEMP|forward", "TEMP_LAG|forward", "TEMP_UP|forward", "TEMP_PEER|forward"):
        q = P[P.m == m]
        if q.empty: continue
        u, inv = np.unique(q.npi, return_inverse=True); rng = np.random.default_rng(0); B = np.vstack([np.ones(len(q)), rng.multinomial(len(u), np.ones(len(u)) / len(u), size=2000)[:, inv]]).astype(float); v = q.pl.to_numpy()
        mean = lambda k: (B[:, k] * v[k]).sum(1) / B[:, k].sum(1)
        raw = {p: mean((q.p == p).to_numpy()) for p in ("pre", "covid", "post")}; std = {p: sum(w[l] * mean(((q.p == p) & (q.lead == l)).to_numpy()) for l in w.index) for p in raw}
        for n, d in (("raw", raw), ("standardised", std)):
            for a, b in (("covid", "pre"), ("post", "pre"), ("post", "covid")):
                x = d[a] - d[b]; rows.append(dict(H=H, model=m, kind=n, contrast=f"{a} - {b}", diff=x[0], lo=np.nanpercentile(x[1:], 2.5), hi=np.nanpercentile(x[1:], 97.5)))
R = pd.DataFrame(rows); R.to_csv(o / "period_contrasts.csv", index=False); print(R.round(3).to_string(index=False)); print("FINISHED OK")
