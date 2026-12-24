"""E11: forward results by exclusion rule, with provider-clustered intervals. No fitting; reads the E4 placements."""
from common import *
P = pd.read_parquet(RES / "e4/placements_H2.parquet"); rows = []
for c in ("pl", "top1"):
    W = P[P.m.isin(["BASE|forward", "TEMP|forward"])].pivot_table(index=["npi", "t", "rule"], columns="m", values=c); rng = np.random.default_rng(0)
    u, inv = np.unique(W.index.get_level_values(0), return_inverse=True); B = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=2000)[:, inv].astype(float); r = W.index.get_level_values(2).to_numpy()
    W["gain"] = W["TEMP|forward"] - W["BASE|forward"]
    for k in ["all", *np.unique(r)]:
        m = np.ones(len(r), bool) if k == "all" else r == k
        for col in W:
            v = W[col].to_numpy(); b = (B[:, m] * v[m]).sum(1) / B[:, m].sum(1); rows.append(dict(measure=c, rule=k, model=col, n_pos=int(m.sum()), n_npi=len(np.unique(inv[m])), est=v[m].mean(), lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5)))
R = pd.DataFrame(rows); (RES / "e11").mkdir(exist_ok=True); R.to_csv(RES / "e11/forward_by_rule_H2.csv", index=False); print(R.round(3).to_string(index=False))
