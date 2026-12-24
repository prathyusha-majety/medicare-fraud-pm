"""Shared paths, LEIE events and metrics for the December 2026 audit experiments.
Reads existing project data; writes only under processed/panel_1323 and results/audit_2026-12."""
from pathlib import Path
import json, re
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

DATA = Path("/scratch/sm3664/medicare-fraud")
V2 = DATA / "v2_paper_era"
PANEL = DATA / "processed/panel_1323"
RES = DATA / "results/audit_2026-12"
RULES = {"1128a1", "1128a2", "1128a3", "1128b4", "1128b7", "1128c3gi", "1128c3gii"}
MIN_YEARS = {"1128a1": 5, "1128a2": 5, "1128a3": 5, "1128b4": 0, "1128b7": 0, "1128c3gi": 10, "1128c3gii": 99}

def leie_files():
    L = DATA / "raw/leie"
    return (sorted((L / "wayback").glob("*.csv")) + sorted((V2 / "raw/leie_wayback").glob("LEIE_20??_??.csv"))
            + sorted((L / "supplements").glob("*_EXCL.csv")) + sorted(L.glob("UPDATED*.csv")))

def leie_events():
    """One row per NPI x exclusion date x rule over every archived list on disk (7 fraud-related rules)."""
    parts = []
    for f in leie_files():
        d = pd.read_csv(f, dtype=str, encoding="latin-1", usecols=lambda c: c in ("NPI", "EXCLTYPE", "EXCLDATE"))
        if {"NPI", "EXCLTYPE", "EXCLDATE"} <= set(d.columns):
            parts.append(d)
    L = pd.concat(parts, ignore_index=True)
    L["rule"] = L.EXCLTYPE.fillna("").str.strip().str.lower().str.replace(r"[^0-9a-z]", "", regex=True)
    L["NPI"] = L.NPI.fillna("").str.strip().str.zfill(10)
    L["date"] = pd.to_datetime(L.EXCLDATE.str.strip(), format="%Y%m%d", errors="coerce")
    L = L[L.rule.isin(RULES) & L.NPI.str.fullmatch(r"\d{10}") & (L.NPI != "0000000000") & L.date.notna()]
    return L[["NPI", "rule", "date"]].drop_duplicates().sort_values(["NPI", "date"]).reset_index(drop=True)

def topk(y, s, k):
    """Expected hits in the top k, tied scores at the cut-off counted at their average."""
    k = int(min(k, len(s))); cut = np.partition(s, len(s) - k)[len(s) - k]
    above, tie = s > cut, s == cut
    return y[above].sum() + (k - above.sum()) * y[tie].mean()

def metrics(y, s):
    y, s = np.asarray(y), np.asarray(s)
    n, p = len(y), int(y.sum())
    if p == 0: return dict(n=n, pos=0)
    k1 = int(np.ceil(0.01 * n)); h = topk(y, s, k1)
    return dict(n=n, pos=p, auc=roc_auc_score(y, s), auprc=average_precision_score(y, s), base=p / n,
                p100=topk(y, s, 100) / 100, p1000=topk(y, s, 1000) / 1000, recall1pct=h / p, lift1pct=(h / k1) / (p / n))
