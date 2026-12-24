"""Plain names for the 128 features, used in tables and figures."""
M = {"Tot_Benes": "patients", "Tot_Srvcs": "services", "Tot_Bene_Day_Srvcs": "patient-days", "Avg_Sbmtd_Chrg": "average charge", "Avg_Mdcr_Pymt_Amt": "average payment"}
S = {"min": "minimum", "max": "maximum", "median": "median", "mean": "mean", "sum": "sum", "std": "standard deviation"}
P = {"P_Tot_HCPCS_Cds": "Billing codes used", "P_Tot_Benes": "Patients", "P_Tot_Srvcs": "Services", "P_Tot_Sbmtd_Chrg": "Total submitted charges", "P_Tot_Mdcr_Alowd_Amt": "Total allowed amount", "P_Tot_Mdcr_Pymt_Amt": "Total payments", "P_Tot_Mdcr_Stdzd_Amt": "Total standardized payments",
     "P_Bene_Avg_Age": "Average patient age", "P_Bene_Age_LT_65_Cnt": "Patients under 65", "P_Bene_Age_65_74_Cnt": "Patients aged 65–74", "P_Bene_Age_75_84_Cnt": "Patients aged 75–84", "P_Bene_Age_GT_84_Cnt": "Patients over 84", "P_Bene_Feml_Cnt": "Female patients", "P_Bene_Male_Cnt": "Male patients",
     "P_Bene_Dual_Cnt": "Patients also on Medicaid", "P_Bene_Ndual_Cnt": "Patients not on Medicaid", "P_Bene_Avg_Risk_Scre": "Average patient risk score", "pymt_per_bene": "Payment per patient", "srvc_per_bene": "Services per patient"}
for a, b in (("Drug", "Drug"), ("Med", "Medical")):
    for k, v in (("Tot_HCPCS_Cds", "billing codes"), ("Tot_Benes", "patients"), ("Tot_Srvcs", "services"), ("Sbmtd_Chrg", "submitted charges"), ("Mdcr_Alowd_Amt", "allowed amount"), ("Mdcr_Pymt_Amt", "payments"), ("Mdcr_Stdzd_Amt", "standardized payments")): P[f"P_{a}_{k}"] = f"{b} {v}"
X = {"n_lines": "Service lines", "fac_line_share": "Facility share of lines", "fac_srvc_share": "Facility share of services", "fac_pymt_share": "Facility share of payments", "top_line_pymt_share": "Share of payments from top service", "hhi_pymt": "Payment concentration", "chrg_to_alowd": "Charges relative to allowed amount",
     "srvc_per_beneday": "Services per patient-day", "beneday_per_bene": "Patient-days per patient", "visit_share": "Visit share of services", "high_visit_share": "High-level visit share", "virtual_share": "Virtual-care share", "covid_share": "COVID-related share", "drug_line_share": "Drug share of lines", "has_prev": "Billed in previous year"}
C = {"PH_Afib": "atrial fibrillation", "BH_ADHD_OthCD": "ADHD", "BH_Alcohol_Drug": "alcohol or drug use", "BH_Alz_NonAlzdem": "dementia", "BH_Anxiety": "anxiety", "BH_Bipolar": "bipolar disorder", "BH_Mood": "mood disorder", "BH_Depress": "depression", "BH_PD": "personality disorder", "BH_PTSD": "PTSD", "BH_Schizo_OthPsy": "schizophrenia",
     "BH_Tobacco": "tobacco use", "PH_Arthritis": "arthritis", "PH_Asthma": "asthma", "PH_CKD": "kidney disease", "PH_COPD": "COPD", "PH_Cancer6": "cancer", "PH_Diabetes": "diabetes", "PH_HF_NonIHD": "heart failure", "PH_Hyperlipidemia": "high cholesterol", "PH_Hypertension": "high blood pressure", "PH_IschemicHeart": "ischemic heart disease",
     "PH_Osteoporosis": "osteoporosis", "PH_Parkinson": "Parkinson’s disease", "PH_Stroke_TIA": "stroke"}
GROUP = {"AGG": "Aggregated", "SBP": "Provider summary", "MIX": "Service mix", "PEER": "Peer rank", "CHG": "Yearly change", "PCHG": "Peer-relative change", "CC": "Patient conditions"}

def name(f):
    low = lambda s: s[0].lower() + s[1:]
    if f.startswith("Bene_CC_"): return "Patients with " + C[f[8:].rsplit("_V", 1)[0]]
    if f in P: return P[f]
    if f in X: return X[f]
    for a, b in (("pyoy_", "Peer-relative change in "), ("yoy_", "Change in "), ("peer_", "Peer rank: ")):
        if f.startswith(a): return b + low(name(f[len(a):]))
    a, b = f.rsplit("_", 1); return f"Per line, {S[b]} of {M[a]}"

if __name__ == "__main__":
    import csv, pathlib
    r = [x["feature"] for x in csv.DictReader(open(pathlib.Path(__file__).parent / "results/e15/feature_table.csv"))]; n = [name(f) for f in r]; assert len(set(n)) == len(n) == 128, len(set(n)); print("\n".join(f"{a} = {b}" for a, b in zip(r, n)))
