"""E0: which exclusion-list cut-off date gives the paper's counts (5,046 listed NPIs; 3,954 Part B 2013-2019 rows)?"""
from common import *
RES.mkdir(parents=True, exist_ok=True)
E = leie_events(); print("events", len(E), "NPIs", E.NPI.nunique(), "latest", E.date.max().date()); E.to_parquet(RES / "leie_events.parquet", index=False)
d = pd.read_parquet(V2 / "processed/part_b_1319_enriched_labeled.parquet", columns=["Rndrng_NPI", "year"]).rename(columns={"Rndrng_NPI": "NPI"})
d = d[d.NPI.isin(set(E.NPI))]; E["ey"] = E.date.dt.year; E["last"] = E.ey + E.rule.map(MIN_YEARS); E["last_round"] = E["last"] + (E.date.dt.month >= 7)
r = []
for cut in pd.date_range("2018-01-01", "2024-01-01", freq="6MS").append(pd.DatetimeIndex(["2026-11-01"])):
    g = E[E.date < cut].groupby("NPI").agg(last=("last", "max"), lr=("last_round", "max"), first=("ey", "min"))
    m = d.merge(g, left_on="NPI", right_index=True)
    r.append(dict(cutoff=cut.date(), listed=len(g), rows_rule=int((m.year < m["last"]).sum()), rows_rounded=int((m.year < m.lr).sum()), rows_any=len(m), npis=m[m.year < m["last"]].NPI.nunique()))
r = pd.DataFrame(r); print(r.to_string(index=False)); r.to_csv(RES / "e0_list_cutoff.csv", index=False); print("paper: listed 5,046 | rows 3,954")
