"""E4: paired, provider-clustered bootstrap over the prospective scores (E2). No fitting. usage: e4_analyze.py [H]
Each positive provider-year gets its placement: the share of that year's negatives ranked below it. The mean placement is the within-year AUC.
Resampling is over positive providers, so intervals cover test sampling, not training randomness."""
import sys
from common import *
H = int(sys.argv[1]) if len(sys.argv) > 1 else 2; d0 = RES / f"e2_H{H}"; o = RES / "e4"; o.mkdir(parents=True, exist_ok=True)
def place(y, r):
    neg = np.sort(r[y == 0]); v = r[y == 1]; return (np.searchsorted(neg, v, "left") + np.searchsorted(neg, v, "right")) / 2 / len(neg)
A = ["same_year", "forward", "forward_all", "known_by_t", "specialty_only", "payment_only"]; P = []
for f in sorted(d0.glob("scores_*.parquet")):
    t, fs = f.stem.replace("scores_t", "").split("_", 1); D = pd.read_parquet(f); y = D.y.to_numpy(); pos = D[y == 1]
    ty = D.ptype.to_numpy(); G = {k: v for k, v in D.groupby("ptype").indices.items() if y[v].any()}
    for a in A:
        if a not in D: continue
        r = (D[a] if a in ("forward_all", "specialty_only", "payment_only") else D.groupby("fold")[a].rank(pct=True)).to_numpy("float64")
        q = pd.DataFrame(dict(npi=pos.npi.to_numpy(), t=int(t), fs=fs, arm=a, rule=pos.rule.to_numpy(), new=pos.new.to_numpy(), pl=place(y, r)))
        s = pd.Series(np.nan, index=np.arange(len(D)))
        for v in G.values(): s.iloc[v[y[v] == 1]] = place(y[v], r[v])
        q["pl_type"] = s.to_numpy()[y == 1]; k = int(np.ceil(.01 * len(y))); q["top1"] = (r[y == 1] >= np.partition(r, len(r) - k)[len(r) - k]).astype(float); P.append(q)
P = pd.concat(P, ignore_index=True); P["m"] = P.fs + "|" + P.arm; P.to_parquet(o / f"placements_H{H}.parquet", index=False); rng = np.random.default_rng(0)
W3 = {c: P.pivot_table(index=["npi", "t"], columns="m", values=c) for c in ("pl", "pl_type", "top1")}; idx = W3["pl"].index; npi = idx.get_level_values(0); u, inv = np.unique(npi, return_inverse=True)
B = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=2000)[:, inv].astype(float); t = idx.get_level_values(1).to_numpy()
def ci(v, m):
    m = m & np.isfinite(v)
    if not m.any(): return (0, np.nan, np.nan, np.nan)
    b = (B[:, m] * v[m]).sum(1) / B[:, m].sum(1); return (int(m.sum()), v[m].mean(), *np.nanpercentile(b, [2.5, 97.5]))
allt = np.ones(len(t), bool); per = {"all": allt, **{str(k): t == k for k in np.unique(t)}, "pre 2017-19": t <= 2019, "covid 2020-21": (t >= 2020) & (t <= 2021), "post 2022-23": t >= 2022}
R = [dict(measure=c, model=m, period=p, n_pos=x[0], est=x[1], lo=x[2], hi=x[3]) for c in W3 for m in W3[c] for p, k in per.items() for x in [ci(W3[c][m].to_numpy(), k)]]
R = pd.DataFrame(R); R.to_csv(o / f"summary_H{H}.csv", index=False)
C = [("BASE|forward", "BASE|same_year"), ("BASE|forward_all", "BASE|forward"), ("BASE|known_by_t", "BASE|forward"), ("BASE|forward", "BASE|specialty_only"), ("BASE|known_by_t", "BASE|specialty_only")]
C += [(f"{f}|{a}", f"BASE|{a}") for f in ("BASE_ZERO", "MIX", "PEER", "TEMP", "ALL_MIX_PEER_TEMP") for a in ("forward", "known_by_t")]
Q = [dict(measure=c, a=a, b=b, period=p, n_pos=x[0], diff=x[1], lo=x[2], hi=x[3]) for c in W3 for a, b in C if a in W3[c] and b in W3[c] for p, k in per.items() if not p.isdigit() for x in [ci((W3[c][a] - W3[c][b]).to_numpy(), k)]]
Q = pd.DataFrame(Q); Q.to_csv(o / f"paired_H{H}.csv", index=False); pd.set_option("display.width", 220, "display.max_rows", 500)
print("positives", len(idx), "providers", len(u), "by year", pd.Series(t).value_counts().sort_index().to_dict())
print(R[(R.period == "all")].pivot(index="model", columns="measure", values="est").round(3).to_string())
print(R[(R.measure == "pl") & R.model.isin(["BASE|same_year", "BASE|forward", "BASE|known_by_t", "BASE|specialty_only"])].round(3).to_string(index=False)); print(Q[Q.period == "all"].round(4).to_string(index=False))
# same positive rows, project's standard by-NPI cross-validation (E1, XGBoost) against the prospective arms, 2019-2023
f = RES / "e1/xgb__none__0_pos.parquet"
if H == 2 and f.exists():
    e = pd.read_parquet(f); e["npi"] = e.Rndrng_NPI.astype(str).str.zfill(10); s = e.set_index(["npi", "year"]).pl_year.reindex(idx).to_numpy()
    print("standard CV on the same positives", ci(s, allt)); [print(" ", m, "minus standard CV", np.round(ci(W3["pl"][m].to_numpy() - s, allt), 4)) for m in ("BASE|same_year", "BASE|forward", "BASE|known_by_t", "ALL_MIX_PEER_TEMP|known_by_t") if m in W3["pl"]]
print("FINISHED OK")
