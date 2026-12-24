"""E15c, part 2: conditional logistic regression on the matched sets. Odds ratio per 1 SD of the feature's normal score within specialty and year.
alone    : one feature at a time      together : all listed features at once
Standard errors are clustered by excluded provider. Missing values sit at the middle (score 0); the flag for a previous year carries the change features' missingness."""
from features import *
from scipy.stats import norm
o = RES / "e15"; Q = pd.concat([pd.read_parquet(o / f"matched_{y}.parquet") for y in range(2014, 2024)], ignore_index=True); ID = ["has_prev", "fell", "npi", "case", "set", "year", "months", "rule"]; F = [c for c in Q if c not in ID]; CC = [c for c in F if c.startswith("Bene_CC")]; B = [c for c in F if c not in CC + ["P_Tot_Mdcr_Pymt_Amt", "Avg_Sbmtd_Chrg_mean"]]    # total payment is patients times payment per patient, and the submitted charge is the payment times the charge ratio: left out (variance inflation 30 and 9)
Z = Q[F].apply(lambda c: norm.ppf(c.clip(1e-5, 1 - 1e-5))).fillna(0); Z["has_prev"] = Q.has_prev; S, k = pd.factorize(Q["set"]); case = np.flatnonzero(Q.case); assert (S[case] == np.arange(len(case))).all(); CL = pd.factorize(Q.npi.to_numpy()[case])[0]; pd.set_option("display.width", 200, "display.max_rows", 300)
def clogit(X, keep):
    """keep = which matched sets to use"""
    m = keep[S]; X = X[m]; s = pd.factorize(S[m])[0]; n = s.max() + 1; st = np.r_[0, np.flatnonzero(np.diff(s)) + 1]; c = X[st]; b = np.zeros(X.shape[1])
    for it in range(30):
        e = X @ b; e = np.exp(e - np.maximum.reduceat(e, st)[s]); p = e / np.add.reduceat(e, st)[s]; mu = np.add.reduceat(X * p[:, None], st); U = c - mu; H = (X * p[:, None]).T @ X - mu.T @ mu; d = np.linalg.solve(H, U.sum(0)); b += d
        if np.abs(d).max() < 1e-8: break
    else: raise RuntimeError("no convergence")
    cl = pd.factorize(CL[keep])[0]; g = np.zeros((cl.max() + 1, X.shape[1])); np.add.at(g, cl, U); J = np.linalg.inv(H); V = J @ (g.T @ g) @ J; return b, np.sqrt(np.diag(V)), n, cl.max() + 1
mo = Q.months.to_numpy()[case]; yr = Q.year.to_numpy()[case]; fell = Q.fell.to_numpy()[case]; rows = []
P = {"all": np.ones(len(case), bool), "1-12 months": mo <= 12, "13-24 months": mo > 12, "2014-2019": yr <= 2019, "2020-2023": yr >= 2020, "license loss": (Q.rule.to_numpy()[case] == "1128b4"), "crime": (Q.rule.to_numpy()[case] == "1128a1")}
def run(name, cols, keep, sub):
    X = Z[cols].to_numpy(); b, se, n, u = clogit(X, keep)
    for j, f in enumerate(cols):
        b1, s1, _, _ = clogit(X[:, [j]], keep); rows.append(dict(model=name, subset=sub, feature=f, sets=n, providers=u, or_alone=np.exp(b1[0]), alone_lo=np.exp(b1[0] - 1.96 * s1[0]), alone_hi=np.exp(b1[0] + 1.96 * s1[0]), p_alone=2 * norm.sf(abs(b1[0] / s1[0])), or_together=np.exp(b[j]), lo=np.exp(b[j] - 1.96 * se[j]), hi=np.exp(b[j] + 1.96 * se[j]), p=2 * norm.sf(abs(b[j] / se[j]))))
ctl = ~Q.case.to_numpy(); vif = pd.Series(np.diag(np.linalg.inv(np.corrcoef(Z.loc[ctl, B].T))), B); print("largest variance inflation:\n", vif.sort_values(ascending=False).head(6).round(2).to_string())
for sub, z in P.items(): run("main", B + ["has_prev"], z, sub)
run("with conditions", B + CC + ["has_prev"], yr >= 2019, "2019-2023")
# stable billing only: cases and controls that billed in the previous year and had not lost more than half of their payments
stable = (~Q.fell & (Q.has_prev > 0)).to_numpy(); ks = stable[case]; m0 = stable & ks[S]; z0, s0, c0 = Z, S, CL
Z = z0[m0].reset_index(drop=True); S = pd.factorize(s0[m0])[0]; CL = c0[ks]; run("main", B, np.ones(ks.sum(), bool), "billing had not collapsed"); Z, S, CL = z0, s0, c0
R = pd.DataFrame(rows); R["holm"] = np.nan
for (m, s), i in R.groupby(["model", "subset"]).groups.items(): R.loc[i, "holm"] = holm(R.p[i])
R = R.merge(vif.rename("vif"), left_on="feature", right_index=True, how="left"); R.to_csv(o / "adjusted.csv", index=False)
f = lambda a, l, h: [f"{x:.2f} ({y:.2f}-{z:.2f})" for x, y, z in zip(R[a], R[l], R[h])]; R["alone"] = f("or_alone", "alone_lo", "alone_hi"); R["together"] = f("or_together", "lo", "hi"); R["star"] = np.where(R.holm < .05, "*", "")
for m in ("main", "with conditions"): r = R[R.model == m]; print(r.groupby("subset", sort=False)[["sets", "providers"]].first().to_string()); a = r[r.subset.isin(["all", "2019-2023"])]; print(a[["feature", "alone", "together", "star", "p", "holm", "vif"]].round(5).to_string(index=False)); 
r = R[R.model == "main"]; r = r.assign(v=r.together + r.star); print(r.pivot(index="feature", columns="subset", values="v")[["1-12 months", "13-24 months", "billing had not collapsed", "2014-2019", "2020-2023"]].reindex(B + ["has_prev"]).to_string()); print(r.pivot(index="feature", columns="subset", values="v")[["crime", "license loss"]].loc[B + ["has_prev"]].to_string())
# year-by-year direction of every single-feature result
A = pd.concat([pd.read_parquet(o / f"pos_{y}.parquet", columns=["group", "feature", "year", "pl", "pl_type"]) for y in range(2014, 2024)]); A = A.groupby(["group", "feature", "year"])[["pl", "pl_type"]].mean().reset_index(); A.to_csv(o / "feature_by_year.csv", index=False); print("FINISHED OK e15 adjusted")
