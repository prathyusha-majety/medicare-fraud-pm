"""Feature builder and paired scoring shared by E13 to E15. Definitions are those of e2_prospective.py and e7_change_check.py."""
import xgboost as xgb
from common import *
MIX = ["n_lines", "fac_line_share", "fac_srvc_share", "fac_pymt_share", "top_line_pymt_share", "hhi_pymt", "chrg_to_alowd", "srvc_per_beneday", "beneday_per_bene", "visit_share", "high_visit_share", "virtual_share", "covid_share", "drug_line_share"]
KEY = ["P_Tot_Mdcr_Pymt_Amt", "P_Tot_Srvcs", "P_Tot_Benes", "P_Tot_HCPCS_Cds", "P_Bene_Avg_Risk_Scre", "P_Bene_Avg_Age", "chrg_to_alowd", "srvc_per_beneday", "beneday_per_bene", "hhi_pymt", "high_visit_share", "pymt_per_bene", "srvc_per_bene"]
V = ["P_Tot_Mdcr_Pymt_Amt", "P_Tot_Srvcs", "P_Tot_Benes", "P_Tot_HCPCS_Cds", "pymt_per_bene", "srvc_per_bene", "chrg_to_alowd"]
PAY = "P_Tot_Mdcr_Pymt_Amt"

def events():
    E = pd.read_parquet(RES / "leie_events.parquet")
    return E.groupby("NPI").date.min(), E.sort_values("date").groupby("NPI").rule.first()

def build(use, first):
    """All feature groups for the years in `use`. Providers already excluded by 31 December of the row's year are dropped. No labels are used."""
    D = pd.concat([pd.read_parquet(PANEL / f"panel_{y}.parquet") for y in sorted(set(use) | {y - 1 for y in use if y > 2013})], ignore_index=True)
    G = dict(AGG=[c for c in D if c.rsplit("_", 1)[-1] in ("min", "max", "median", "mean", "sum", "std")], SBP=[c for c in D if c.startswith("P_")], MIX=MIX)
    D["pymt_per_bene"] = D.P_Tot_Mdcr_Pymt_Amt / D.P_Tot_Benes; D["srvc_per_bene"] = D.P_Tot_Srvcs / D.P_Tot_Benes
    pr = D.groupby(["year", "ptype"])[KEY].rank(pct=True).astype("float32"); pr.columns = G["PEER"] = ["peer_" + c for c in KEY]; D = pd.concat([D, pr], axis=1)
    p = D[["npi", "year"] + V].copy(); p["year"] += 1; q = D[["npi", "year"]].merge(p, on=["npi", "year"], how="left"); G["CHG"] = ["yoy_" + c for c in V]; G["PCHG"] = ["pyoy_" + c for c in V]
    for c in V: D["yoy_" + c] = (np.log1p(D[c].clip(lower=0)).to_numpy() - np.log1p(q[c].clip(lower=0)).to_numpy()).astype("float32")
    D[G["PCHG"]] = (D[G["CHG"]] - D.groupby(["year", "ptype"])[G["CHG"]].transform("median")).astype("float32").to_numpy()
    D["has_prev"] = q[V[0]].notna().to_numpy().astype("float32"); D["fell"] = (D[PAY].to_numpy() / q[PAY].to_numpy() < .5)      # payments fell by more than half; False when there is no previous year
    D = D[D.year.isin(use)].reset_index(drop=True); D["fx"] = D.npi.map(first).to_numpy(); D["eoy"] = pd.to_datetime(D.year.astype(str) + "-12-31")
    return D[~(D.fx <= D.eoy)].reset_index(drop=True), G

def within(D, years): return (D.fx.notna() & (D.fx <= D.eoy + pd.DateOffset(years=years))).to_numpy()

def folds(D, first):
    """Provider folds, stratified by ever excluded. Same rule and seed as E2."""
    rng = np.random.default_rng(42); f = pd.Series(0, index=pd.Index(D.npi.unique())); pos = f.index.isin(first.index)
    for m in (pos, ~pos): i = np.flatnonzero(m); f.iloc[i] = rng.permutation(np.arange(len(i)) % 5)
    return D.npi.map(f).to_numpy()

def fit(X, y):
    return xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, tree_method="hist", n_jobs=8, random_state=0, eval_metric="logloss").fit(X, y)   # fixed setting used in E2

def place(y, r):
    neg = np.sort(r[y == 0]); v = r[y == 1]; return (np.searchsorted(neg, v, "left") + np.searchsorted(neg, v, "right")) / 2 / len(neg)

def placements(y, s, fold, ptype):
    """For each positive row: share of negatives ranked lower (overall, and inside its own specialty) and whether it is in the top 1%. Scores are ranked within fold first."""
    y = np.asarray(y).astype(int); r = pd.Series(np.asarray(s)).groupby(np.asarray(fold)).rank(pct=True).to_numpy(); t = np.full(len(y), np.nan)
    for v in pd.Series(y).groupby(np.asarray(ptype)).indices.values():
        if y[v].any() and not y[v].all(): t[v[y[v] == 1]] = place(y[v], r[v])
    k = int(np.ceil(.01 * len(y))); return pd.DataFrame(dict(pl=place(y, r), pl_type=t[y == 1], top1=(r[y == 1] >= np.partition(r, len(r) - k)[len(r) - k]).astype(float)))

class Boot:
    """Bootstrap over providers. The same draws are used for every model, so differences are paired."""
    def __init__(s, npi, n=2000):
        u, inv = np.unique(npi, return_inverse=True); s.inv = inv; s.W = np.random.default_rng(0).multinomial(len(u), np.ones(len(u)) / len(u), size=n)[:, inv].astype(float)
    def __call__(s, v, m=None):
        v = np.asarray(v, float); m = np.isfinite(v) if m is None else np.isfinite(v) & np.asarray(m)
        if not m.any(): return dict(n_pos=0, n_npi=0, est=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
        b = (s.W[:, m] * v[m]).sum(1) / np.maximum(s.W[:, m].sum(1), 1e-9); return dict(n_pos=int(m.sum()), n_npi=len(np.unique(s.inv[m])), est=v[m].mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), p=max(2 * min((b <= 0).mean(), (b >= 0).mean()), 2 / len(b)))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(np.maximum.accumulate(p[o] * np.arange(len(p), 0, -1)), 1); return q
