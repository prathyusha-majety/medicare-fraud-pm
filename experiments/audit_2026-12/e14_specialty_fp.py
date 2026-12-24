"""E14: where the forward model works, and what its false positives look like. No fitting; reads the E2 scores (24-month window, test years 2017-2023).
Models: BASE|forward and ALL_MIX_PEER_TEMP|forward (full feature set). The list is the top 1% of each year. Output holds counts and averages only, no provider identifiers."""
from features import *
o = RES / "e14"; o.mkdir(parents=True, exist_ok=True); first, rule = events(); YEARS = range(2017, 2024); SETS = {"base": "BASE", "full": "ALL_MIX_PEER_TEMP"}; pd.set_option("display.width", 230, "display.max_rows", 200, "display.max_columns", 40)
# any exclusion under any rule, to see whether 'wrong' flags were excluded for reasons outside the seven rules
L = []
for f in leie_files():
    d = pd.read_csv(f, dtype=str, encoding="latin-1", usecols=lambda c: c in ("NPI", "EXCLTYPE", "EXCLDATE"))
    if {"NPI", "EXCLTYPE", "EXCLDATE"} <= set(d.columns): L.append(d)
L = pd.concat(L); L["NPI"] = L.NPI.fillna("").str.strip().str.zfill(10); L["date"] = pd.to_datetime(L.EXCLDATE.str.strip(), format="%Y%m%d", errors="coerce"); L["r"] = L.EXCLTYPE.fillna("").str.strip().str.lower().str.replace(r"[^0-9a-z]", "", regex=True)
L = L[L.NPI.str.fullmatch(r"\d{10}") & (L.NPI != "0000000000") & L.date.notna() & ~L.r.isin(RULES)][["NPI", "date"]].drop_duplicates()
A = []; P = []
for t in YEARS:
    c = ["npi", "ptype", "ent", PAY, "P_Tot_Benes", "chrg_to_alowd"]; x = pd.read_parquet(PANEL / f"panel_{t}.parquet", columns=c).set_index("npi"); b = pd.read_parquet(PANEL / f"panel_{t-1}.parquet", columns=["npi", PAY]).set_index("npi")[PAY]
    nx = set(pd.read_parquet(PANEL / f"panel_{t+1}.parquet", columns=["npi"]).npi) if t < 2023 else None; e = pd.Timestamp(f"{t}-12-31"); o2 = L[(L.date > e) & (L.date <= e + pd.DateOffset(years=2))].NPI.unique()
    for m, fs in SETS.items():
        d = pd.read_parquet(RES / f"e2_H2/scores_t{t}_{fs}.parquet"); q = placements(d.y, d.forward, d.fold, d.ptype); q = pd.concat([d.loc[d.y == 1, ["npi", "year", "ptype", "rule", "new"]].reset_index(drop=True), q], axis=1).assign(m=m); r = d.groupby("fold").forward.rank(pct=True).to_numpy(); k = int(np.ceil(.01 * len(d)))
        d["flag"] = r >= np.partition(r, len(r) - k)[len(r) - k]; d["ent"] = x.ent.reindex(d.npi).to_numpy(); d["pay"] = x[PAY].reindex(d.npi).to_numpy(); d["benes"] = x.P_Tot_Benes.reindex(d.npi).to_numpy(); d["ratio"] = d.pay / b.reindex(d.npi).to_numpy(); d["noprev"] = ~d.npi.isin(b.index); fx = d.npi.map(first)
        d["later"] = ((d.y == 0) & fx.notna()).to_numpy(); d["other"] = d.npi.isin(o2).to_numpy(); d["gone"] = (~d.npi.isin(nx)).to_numpy() if nx is not None else np.nan; d["r"] = r; d["m"] = m; d["t"] = t; q["noprev"] = d.noprev.to_numpy()[d.y == 1]; q["ent"] = d.ent.to_numpy()[d.y == 1]
        A.append(d[["npi", "t", "m", "ptype", "ent", "y", "flag", "forward", "r", "pay", "benes", "ratio", "noprev", "later", "other", "gone"]]); P.append(q)
A = pd.concat(A, ignore_index=True); P = pd.concat(P, ignore_index=True)
# 1. by specialty and other subgroups
W = {c: P.pivot_table(index=["npi", "year", "ptype", "ent", "noprev"], columns="m", values=c) for c in ("pl", "pl_type", "top1")}; ix = W["pl"].index.to_frame(index=False); B = Boot(ix.npi.to_numpy()); F = A[A.m == "full"]; Fb = A[A.m == "base"]; n = len(F); big = ix.ptype.value_counts(); rows = []
S = {("all", "all"): np.ones(len(ix), bool), **{("specialty", s): (ix.ptype == s).to_numpy() for s in big[big >= 15].index}, ("specialty", "All other specialties"): (~ix.ptype.isin(big[big >= 15].index)).to_numpy(), ("billing history", "No billing in the previous year"): ix.noprev.to_numpy(), ("billing history", "Billed in the previous year"): (~ix.noprev).to_numpy(), ("provider type", "Individual"): (ix.ent == "I").to_numpy(), ("provider type", "Organization"): (ix.ent == "O").to_numpy()}
for (g, s), k in S.items():
    f, fb = [z if g == "all" else z[z.ptype == s] if g == "specialty" and s in big.index else z[~z.ptype.isin(big[big >= 15].index)] if g == "specialty" else z[z.noprev == s.startswith("No ")] if g == "billing history" else z[z.ent == s[0]] for z in (F, Fb)]
    d = dict(group=g, name=s, provider_years=len(f), positives=int(k.sum()), per_10000=1e4 * k.sum() / len(f), share_of_list=f.flag.sum() / F.flag.sum(), flagged=int(f.flag.sum()), hits=int(f[f.flag].y.sum()), base_flagged=int(fb.flag.sum()), base_hits=int(fb[fb.flag].y.sum()))
    # AUC inside the group: positives of the group against negatives of the same group and year
    for m, z in (("base", fb), ("full", f)):
        v = pd.Series(np.nan, index=pd.MultiIndex.from_frame(ix[["npi", "year"]]))
        for t, h in z.groupby("t"):
            yy = h.y.to_numpy()
            if yy.any(): v.loc[list(zip(h.npi[yy == 1], [t] * int(yy.sum())))] = place(yy, h.r.to_numpy())
        v = v.to_numpy(); c = B(v, k); d.update({f"auc_{m}": c["est"], f"auc_{m}_lo": c["lo"], f"auc_{m}_hi": c["hi"]}); c = B(W["top1"][m].to_numpy(), k); d.update({f"recall_{m}": c["est"], f"recall_{m}_lo": c["lo"], f"recall_{m}_hi": c["hi"]}); d["_" + m] = v
    c = B(d.pop("_full") - d.pop("_base"), k); d.update(gain=c["est"], gain_lo=c["lo"], gain_hi=c["hi"], n_npi=c["n_npi"]); rows.append(d)
R = pd.DataFrame(rows); R.to_csv(o / "by_subgroup.csv", index=False); print(R.round(3).to_string(index=False))
# 2. who is on the list: true hits, false positives and everyone else
rows = []
for m in SETS:
    z = A[A.m == m]; g = np.where(z.flag & (z.y == 1), "flagged, excluded within 24 months", np.where(z.flag, "flagged, not excluded within 24 months", np.where(z.y == 1, "not flagged, excluded within 24 months", "not flagged, not excluded within 24 months")))
    for s, h in z.groupby(g):
        w = h.t <= 2022; rows.append(dict(model=m, group=s, n=len(h), median_payment=h.pay.median(), median_patients=h.benes.median(), individual=(h.ent == "I").mean(), no_previous_year=h.noprev.mean(), fell_over_half=(h.ratio.dropna() < .5).mean(), median_ratio=h.ratio.median(), no_billing_next_year=h.gone[w].astype(float).mean(), excluded_after_24m=h.later.mean(), excluded_other_rule_24m=h.other.mean()))
Q = pd.DataFrame(rows); Q.to_csv(o / "list_profile.csv", index=False); print(Q.round(4).to_string(index=False))
# 3. why flagged: false positives of the full model split by the billing fall, against providers of the same specialty and year who were not flagged
z = F[F.y == 0].copy(); z["fell"] = z.ratio < .5; f = z[z.flag]; g = z[~z.flag].groupby(["t", "ptype"]).agg(gone=("gone", "mean"), later=("later", "mean"), other=("other", "mean"), n=("y", "size")); j = f.join(g, on=["t", "ptype"], rsuffix="_ref"); w = j.t <= 2022; rows = []
for s, k in {"all false positives": np.ones(len(j), bool), "payments fell by more than half": j.fell.to_numpy(), "no such fall": (~j.fell & ~j.noprev).to_numpy(), "no billing in the previous year": j.noprev.to_numpy()}.items(): h = j[k]; hw = j[k & w.to_numpy()]; rows.append(dict(group=s, n=len(h), share=len(h) / len(j), no_billing_next_year=hw.gone.astype(float).mean(), same_specialty_ref=hw.gone_ref.astype(float).mean(), excluded_after_24m=h.later.mean(), ref_later=h.later_ref.mean(), other_rule=h.other.mean(), ref_other=h.other_ref.mean()))
Z = pd.DataFrame(rows); Z.to_csv(o / "false_positive_reasons.csv", index=False); print(Z.round(5).to_string(index=False))
T = pd.DataFrame(dict(list_share=f.ptype.value_counts(normalize=True), all_share=z.ptype.value_counts(normalize=True))).fillna(0); T["times"] = T.list_share / T.all_share; T["fp"] = f.ptype.value_counts(); T.sort_values("list_share", ascending=False).to_csv(o / "false_positive_specialties.csv"); print(T.sort_values("list_share", ascending=False).head(15).round(4).to_string())
# 4. do the predicted probabilities match what happened, and does the list repeat
rows = []; cut = [0, .5, .8, .95, .99, .999, 1.0001]
for m in SETS:
    z = A[A.m == m]; b = pd.cut(z.r, cut, right=False, labels=["lowest 50%", "50-80%", "80-95%", "95-99%", "99-99.9%", "top 0.1%"])
    for s, h in z.groupby(b, observed=True): rows.append(dict(model=m, band=s, n=len(h), predicted_per_10000=1e4 * h.forward.mean(), observed_per_10000=1e4 * h.y.mean(), positives=int(h.y.sum())))
K = pd.DataFrame(rows); K["ratio"] = K.observed_per_10000 / K.predicted_per_10000; K.to_csv(o / "calibration.csv", index=False); print(K.round(3).to_string(index=False))
rep = [dict(t=t, model=m, repeat_next_year=len(a & b) / len(a)) for m in SETS for t in range(2017, 2023) for a, b in [(set(A[(A.m == m) & (A.t == t) & A.flag].npi), set(A[(A.m == m) & (A.t == t + 1) & A.flag].npi))]]; rep = pd.DataFrame(rep); rep.to_csv(o / "list_repeat.csv", index=False); print(rep.groupby("model").repeat_next_year.mean().round(3).to_dict()); print("FINISHED OK e14")
