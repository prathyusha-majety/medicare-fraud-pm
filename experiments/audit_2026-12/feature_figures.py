"""Black-and-white figures for the feature analysis, specialty results and early-target test. Reads summary tables only. usage: feature_figures.py OUT_DIR"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from feature_names import name
H = Path(__file__).parent; R = H / "results"; OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); INK, MID, LIGHT = "0.0", "0.5", "0.85"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "font.size": 10.5, "axes.labelsize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                     "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False, "legend.handletextpad": .4})
T = pd.read_csv(R / "e15/feature_table.csv")
def save(f, n): f.savefig(OUT / f"{n}.png", dpi=300); plt.close(f)

def strength(k=22):
    """The strongest feature of each group of near-duplicates."""
    q = T.sort_values("strength", ascending=False).drop_duplicates("cluster").head(k); q = q.sort_values("auc"); y = np.arange(len(q)); f, ax = plt.subplots(figsize=(6.0, 6.3)); ax.axvline(0, color=INK, lw=.6)
    for c, off, col, mk, fill, lab in (("auc", -.16, INK, "s", True, "All providers of the same year"), ("auc_type", .16, MID, "o", False, "Same specialty and year")):
        v, lo, hi = (2 * q[c + s].to_numpy() - 1 for s in ("", "_lo", "_hi")); ax.errorbar(v, y + off, xerr=[v - lo, hi - v], color=col, ls="none", marker=mk, ms=4.2, mfc=col if fill else "w", mew=.9, elinewidth=.8, capsize=1.8, capthick=.8, label=lab)
    ax.set_yticks(y, [name(a) + ("†" if g == "CC" else "") for a, g in zip(q.feature, q.group)]); ax.invert_yaxis(); ax.set_xlim(-.55, .4); ax.set_xlabel("Rank correlation with later exclusion, 95% interval"); ax.text(-.02, len(q) - .35, "lower values ←", ha="right", va="center", size=9.5); ax.text(.02, -.75, "→ higher values", ha="left", va="center", size=9.5); ax.legend(loc="lower center", bbox_to_anchor=(.35, 1), ncol=2); f.tight_layout(pad=.4); save(f, "feature_strength"); return q.feature.tolist()

def bands():
    s = pd.read_csv(R / "e15/shapes.csv"); s = s[s.band != "missing"]; s["band"] = s.band.astype(int); F = ["yoy_P_Tot_Mdcr_Pymt_Amt", "peer_beneday_per_bene", "peer_pymt_per_bene", "chrg_to_alowd", "P_Bene_Avg_Age", "peer_P_Tot_Mdcr_Pymt_Amt"]; L = ["Change in payments", "Patient-days per patient*", "Payment per patient*", "Charges relative to\nallowed amount", "Average patient age", "Total payments*"]
    f, ax = plt.subplots(2, 3, figsize=(6.0, 3.9), sharex=True, sharey=True)
    for a, c, l in zip(ax.flat, F, L):
        q = s[s.feature == c].sort_values("band"); assert len(q) == 10, c; a.axhline(1, color=MID, lw=.7, ls=":"); a.errorbar(q.band, q.ratio, [q.ratio - q.lo, q.hi - q.ratio], color=INK, marker="s", ms=3.3, lw=1, elinewidth=.7, capsize=1.5, capthick=.7); a.set_title(l, fontsize=10.5, loc="left", pad=3); a.set_ylim(0, 5.8); a.set_xticks([1, 5, 10])
    for a in ax[1]: a.set_xlabel("Tenth of providers\n(1 = lowest values)")
    for a in ax[:, 0]: a.set_ylabel("Exclusion rate,\naverage = 1")
    f.tight_layout(pad=.4, w_pad=1.0, h_pad=1.0); save(f, "feature_bands")

def rules():
    """Crime against license loss: the features whose direction or strength differs most, one per group of near-duplicates."""
    F = ["yoy_P_Tot_Mdcr_Pymt_Amt", "chrg_to_alowd", "fac_srvc_share", "beneday_per_bene", "Bene_CC_BH_Anxiety_V1_Pct", "Bene_CC_PH_Diabetes_V2_Pct", "Bene_CC_PH_Arthritis_V2_Pct", "P_Bene_Dual_Cnt", "P_Tot_Mdcr_Pymt_Amt", "P_Tot_Srvcs", "P_Bene_Avg_Risk_Scre"]
    q = T.set_index("feature").loc[F]; q = q.assign(d=q.auc_a1).sort_values("d"); y = np.arange(len(q)); f, ax = plt.subplots(figsize=(6.0, 3.9)); ax.axvline(0, color=INK, lw=.6)
    for c, off, col, mk, fill, lab in (("a1", -.14, INK, "s", True, "Program-related crime"), ("b4", .14, MID, "o", False, "License loss")):
        v, lo, hi = (2 * q[f"auc_{c}{s}"].to_numpy() - 1 for s in ("", "_lo", "_hi")); ax.errorbar(v, y + off, xerr=[v - lo, hi - v], color=col, ls="none", marker=mk, ms=4.6, mfc=col if fill else "w", mew=.9, elinewidth=.8, capsize=1.8, capthick=.8, label=lab)
    ax.set_yticks(y, [name(a) + ("†" if a.startswith("Bene_CC") else "") for a in q.index]); ax.invert_yaxis(); ax.set_xlabel("Rank correlation with later exclusion, 95% interval"); ax.legend(loc="lower center", bbox_to_anchor=(.35, 1), ncol=2); f.tight_layout(pad=.4); save(f, "feature_by_rule")

def lead():
    F = ["yoy_P_Tot_Mdcr_Pymt_Amt", "yoy_P_Tot_Benes", "yoy_pymt_per_bene", "yoy_P_Tot_HCPCS_Cds", "chrg_to_alowd", "fac_srvc_share", "P_Bene_Avg_Age", "beneday_per_bene", "peer_srvc_per_bene", "peer_pymt_per_bene", "P_Med_Mdcr_Alowd_Amt", "Bene_CC_PH_Diabetes_V2_Pct"]
    q = T.set_index("feature").loc[F].sort_values("auc_13to24m"); y = np.arange(len(q)); f, ax = plt.subplots(figsize=(6.0, 4.1)); ax.axvline(0, color=INK, lw=.6)
    for c, off, col, mk, fill, lab in (("1to12m", -.14, INK, "s", True, "Excluded in months 1–12"), ("13to24m", .14, MID, "o", False, "Excluded in months 13–24")):
        v, lo, hi = (2 * q[f"auc_{c}{s}"].to_numpy() - 1 for s in ("", "_lo", "_hi")); ax.errorbar(v, y + off, xerr=[v - lo, hi - v], color=col, ls="none", marker=mk, ms=4.6, mfc=col if fill else "w", mew=.9, elinewidth=.8, capsize=1.8, capthick=.8, label=lab)
    ax.set_yticks(y, [name(a) + ("†" if a.startswith("Bene_CC") else "") for a in q.index]); ax.invert_yaxis(); ax.set_xlabel("Rank correlation with later exclusion, 95% interval"); ax.legend(loc="lower center", bbox_to_anchor=(.35, 1), ncol=2); f.tight_layout(pad=.4); save(f, "feature_by_lead")

def specialty():
    s = pd.read_csv(R / "e15/specialty_rates.csv"); s = s[s.npi >= 14].sort_values("per_10000", ascending=False); y = np.arange(len(s)); f, ax = plt.subplots(figsize=(6.0, 4.6)); ax.axvline(1.333, color=MID, lw=.8, ls=":"); ax.errorbar(s.per_10000, y, xerr=[s.per_10000 - s.lo, s.hi - s.per_10000], color=INK, ls="none", marker="s", ms=4.5, elinewidth=.8, capsize=1.8, capthick=.8)
    ax.set_xscale("log"); ax.set_xticks([.2, .5, 1, 2, 5, 10, 20], ["0.2", "0.5", "1", "2", "5", "10", "20"]); ax.minorticks_off(); ax.set_yticks(y, [f"{a.replace(' in Private Practice','')} ({int(n)})" for a, n in zip(s.ptype, s.npi)]); ax.invert_yaxis(); ax.text(1.39, len(s) - .55, "All providers: 1.3", size=10, va="center"); ax.set_xlabel("Later excluded per 10,000 provider-years (log scale)"); f.tight_layout(pad=.4); save(f, "specialty_rates")

shown = strength(); bands(); rules(); lead(); specialty(); print("shown", shown)
