"""One row per NPI-year, 2013-2023, from the raw CMS files. Suppressed values stay NULL (never 0).
usage: build_panel.py YEAR"""
import sys, json, time, duckdb
from common import *
y = int(sys.argv[1]); PANEL.mkdir(parents=True, exist_ok=True); out = PANEL / f"panel_{y}.parquet"
if out.exists(): print("exists", out); sys.exit()
t0 = time.time()
b = DATA / "raw/part_b"; ps = f"Medicare_Physician_Other_Practitioners_by_Provider_and_Service_{y}"; pr = f"Medicare_Physician_Other_Practitioners_by_Provider_{y}"
con = duckdb.connect(); con.execute("SET threads=8; SET memory_limit='48GB'")
NUM = ["Tot_Benes", "Tot_Srvcs", "Tot_Bene_Day_Srvcs", "Avg_Sbmtd_Chrg", "Avg_Mdcr_Pymt_Amt"]
con.execute(f"""CREATE TABLE s AS SELECT lpad(trim(Rndrng_NPI),10,'0') npi, trim(Rndrng_Prvdr_Type) ptype, trim(Rndrng_Prvdr_Ent_Cd) ent, trim(Rndrng_Prvdr_State_Abrvtn) state,
 trim(HCPCS_Cd) h, HCPCS_Drug_Ind='Y' drug, trim(Place_Of_Srvc)='F' fac, {', '.join(f'TRY_CAST({c} AS DOUBLE) {c}' for c in NUM + ['Avg_Mdcr_Alowd_Amt'])}
 FROM read_csv('{b/ps/(ps+".csv")}', header=true, all_varchar=true)""")
n = con.execute("SELECT count(*), count(DISTINCT npi) FROM s").fetchone()
st = ", ".join(f"min({c}) {c}_min, max({c}) {c}_max, median({c}) {c}_median, avg({c}) {c}_mean, sum({c}) {c}_sum, coalesce(stddev_samp({c}),0) {c}_std" for c in NUM)
# code groups: office/outpatient visits; high-level visits; virtual care that is identifiable from the code alone; COVID testing/vaccination
VISIT = "h BETWEEN '99202' AND '99215' AND length(h)=5"
HIGH = "h IN ('99204','99205','99214','99215')"
VIRT = "h IN ('99441','99442','99443','99421','99422','99423','G2010','G2012','G2061','G2062','G2063','G2250','G2251','G2252','Q3014','G0425','G0426','G0427','G0406','G0407','G0408')"
COVID = "(h IN ('U0001','U0002','U0003','U0004','U0005','87635','86328','86769','87426','87428','87636','87637','87811','G2023','G2024','C9803','M0201') OR regexp_matches(h,'^0[0-9]{2}[0-9]A$') OR regexp_matches(h,'^M02[0-9]{2}$') OR regexp_matches(h,'^913[0-9]{2}$'))"
con.execute(f"""CREATE TABLE a AS SELECT npi, any_value(ptype) ptype, any_value(ent) ent, any_value(state) state, count(*) n_lines, count(DISTINCT h) n_hcpcs, {st},
 avg(fac::INT) fac_line_share, sum(Tot_Srvcs*fac::INT)/nullif(sum(Tot_Srvcs),0) fac_srvc_share, sum(Tot_Srvcs*Avg_Mdcr_Pymt_Amt) pymt_lines,
 sum(Tot_Srvcs*Avg_Mdcr_Pymt_Amt*fac::INT)/nullif(sum(Tot_Srvcs*Avg_Mdcr_Pymt_Amt),0) fac_pymt_share,
 max(Tot_Srvcs*Avg_Mdcr_Pymt_Amt)/nullif(sum(Tot_Srvcs*Avg_Mdcr_Pymt_Amt),0) top_line_pymt_share,
 sum(power(Tot_Srvcs*Avg_Mdcr_Pymt_Amt,2))/nullif(power(sum(Tot_Srvcs*Avg_Mdcr_Pymt_Amt),2),0) hhi_pymt,
 sum(Tot_Srvcs*Avg_Sbmtd_Chrg)/nullif(sum(Tot_Srvcs*Avg_Mdcr_Alowd_Amt),0) chrg_to_alowd,
 sum(Tot_Srvcs)/nullif(sum(Tot_Bene_Day_Srvcs),0) srvc_per_beneday, sum(Tot_Bene_Day_Srvcs)/nullif(sum(Tot_Benes),0) beneday_per_bene,
 sum(CASE WHEN {VISIT} THEN Tot_Srvcs ELSE 0 END)/nullif(sum(Tot_Srvcs),0) visit_share,
 sum(CASE WHEN {HIGH} THEN Tot_Srvcs ELSE 0 END)/nullif(sum(CASE WHEN {VISIT} THEN Tot_Srvcs ELSE 0 END),0) high_visit_share,
 sum(CASE WHEN {VIRT} THEN Tot_Srvcs ELSE 0 END)/nullif(sum(Tot_Srvcs),0) virtual_share,
 sum(CASE WHEN {COVID} THEN Tot_Srvcs ELSE 0 END)/nullif(sum(Tot_Srvcs),0) covid_share,
 avg(drug::INT) drug_line_share FROM s GROUP BY npi""")
sbp = json.load(open(V2 / "results/feature_lists_1319.json"))["by_provider_numeric"]
cols = ", ".join(f"TRY_CAST(replace(replace({c},'$',''),',','') AS DOUBLE) AS \"P_{c}\"" for c in sbp)
con.execute(f"""CREATE TABLE p AS SELECT lpad(trim(Rndrng_NPI),10,'0') npi, {cols} FROM read_csv('{b/pr/(pr+".csv")}', header=true, all_varchar=true) WHERE Rndrng_NPI IS NOT NULL""")
d = con.execute("SELECT a.*, p.* EXCLUDE npi FROM a INNER JOIN p USING (npi) ORDER BY npi").df()
ren = json.load(open(V2 / "results/provider_type_renames_1319.json")); ren = ren.get("renames", ren) if isinstance(ren, dict) else ren
d["ptype"] = d.ptype.replace({k: v for k, v in ren.items() if isinstance(v, str)})
d.insert(1, "year", y)
assert not d.npi.duplicated().any() and d.npi.str.fullmatch(r"\d{10}").all()
f = d.select_dtypes("number").columns.drop("year"); d[f] = d[f].astype("float32")
d.to_parquet(out, index=False)
print(f"{y}: lines {n[0]:,} NPIs {n[1]:,} -> panel {d.shape} lost in join {n[1]-len(d)} types {d.ptype.nunique()} | {time.time()-t0:.0f}s")
print("share missing:", d.isna().mean().loc[lambda s: s > 0].round(3).to_dict())
print("mean virtual/covid share:", d[["virtual_share", "covid_share"]].mean().round(4).to_dict())
