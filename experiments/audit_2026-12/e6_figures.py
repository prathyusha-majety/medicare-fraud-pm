"""E6: tables and black-and-white figures from the finished audit results. No fitting. usage: e6_figures.py"""
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
o = RES / "figures"; o.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})

# 1. replication on paper-matched labels
f = sorted((RES / "e3_repl").glob("*.csv"))
if f:
    R = pd.concat([pd.read_csv(x) for x in f]); paper = {("sbp", "xgb"): .8310, ("a", "xgb"): .9392, ("ae", "xgb"): .9536, ("sbp", "rf"): .7943, ("a", "rf"): .8245, ("ae", "rf"): .8717}
    g = R.groupby(["variant", "model"]).agg(runs=("auc", "size"), auc=("auc", "mean"), sd=("auc", "std"), auprc=("auprc", "mean"), tpr=("tpr", "mean"), tnr=("tnr", "mean")).reset_index()
    g["paper_auc"] = [paper[(v, m)] for v, m in zip(g.variant, g.model)]; g["gap"] = g.auc - g.paper_auc; g.to_csv(o / "table_replication.csv", index=False); print(g.round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(6.4, 3.2)); names = {"sbp": "Summary by\nProvider", "a": "Aggregated", "ae": "Aggregated-\nEnriched"}; x = np.arange(3)
    for i, m in enumerate(("xgb", "rf")):
        q = g[g.model == m].set_index("variant").reindex(["sbp", "a", "ae"]); lab = {"xgb": "XGBoost", "rf": "Random Forest"}[m]
        ax.bar(x + (i - .5) * .36, q.auc, .34, color=("0.25", "0.7")[i], label=f"This project, {lab}"); ax.scatter(x + (i - .5) * .36, q.paper_auc, marker=("D", "o")[i], color="k", facecolor="w", zorder=3, label=f"Paper, {lab}")
        for a, b in zip(x + (i - .5) * .36, q.auc): ax.text(a, .515, f"{b:.2f}" if np.isfinite(b) else "", ha="center", color="w" if i == 0 else "k", fontsize=9)
    ax.set_xticks(x, [names[v] for v in ("sbp", "a", "ae")]); ax.set_ylim(.5, 1); ax.set_ylabel("AUC, provider-grouped folds"); ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1)); fig.tight_layout(); fig.savefig(o / "fig1_replication.png"); plt.close(fig)

# 2. fold type x depth
R = pd.concat([pd.read_csv(x) for x in (RES / "e3").glob("ae_[nr]*_d*.csv")]); g = R.groupby(["cv", "depth"]).auc.agg(["mean", "std"]).reset_index()
fig, ax = plt.subplots(figsize=(5.4, 3.2))
for c, ls, mk, lab in (("row", "--", "o", "Ordinary folds (same provider in train and test)"), ("npi", "-", "s", "Provider-grouped folds")):
    q = g[g.cv == c]; ax.errorbar(range(len(q)), q["mean"], q["std"], color="k", ls=ls, marker=mk, mfc="w" if c == "row" else "k", capsize=3, label=lab)
ax.set_xticks(range(5), ["2", "4", "8", "16", "32"]); ax.set_ylim(.62, 1); ax.axhline(.9536, color="0.6", lw=1); ax.text(4.1, .958, "paper, grouped folds, depth 4", ha="right", fontsize=8, color="0.35")
ax.set_xlabel("Maximum tree depth"); ax.set_ylabel("AUC (mean ± SD of 5 folds)"); ax.legend(frameon=False, fontsize=8, loc="lower left"); fig.tight_layout(); fig.savefig(o / "fig2_folds_depth.png"); plt.close(fig)

# 3. prospective AUC by test year
f = RES / "e4/summary_H2.csv"
if f.exists():
    S = pd.read_csv(f); S = S[(S.measure == "pl") & S.period.str.fullmatch(r"\d{4}")]; fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for m, off, c, mk, lab in (("BASE|known_by_t", -.12, "k", "s", "XGBoost, trained only on the past"), ("BASE|specialty_only", .12, "0.55", "o", "Specialty rate only")):
        q = S[S.model == m].sort_values("period"); x = np.arange(len(q)) + off; ax.errorbar(x, q.est, [q.est - q.lo, q.hi - q.est], color=c, ls="none", marker=mk, capsize=3, label=lab)
    n = S[S.model == "BASE|known_by_t"].sort_values("period"); ax.set_xticks(range(len(n)), [f"{p}\n(n={k})" for p, k in zip(n.period, n.n_pos)]); ax.axvspan(2.5, 4.5, color="0.93", zorder=0); ax.text(3.5, .945, "COVID years", ha="center", fontsize=8)
    ax.set_ylim(.5, .97); ax.set_xlabel("Billing year scored (n = providers excluded in the next 24 months)"); ax.set_ylabel("AUC (95% interval)"); ax.legend(frameon=False, fontsize=8, loc="lower left"); fig.tight_layout(); fig.savefig(o / "fig3_prospective_by_year.png"); plt.close(fig)

# 4. billing change and detection by months to exclusion
f, h = RES / "e8/billing_change_by_lead.csv", RES / "e8/by_lead_H3.csv"
if f.exists() and h.exists():
    C = pd.read_csv(f).set_index("g"); k = ["01-12 months", "13-24 months", "25-36 months", "later", "not listed"]; fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    b = ax[0].bar(range(5), 100 * C.fell_over_50pct[k], color=["0.2", "0.4", "0.55", "0.7", "0.88"]); ax[0].bar_label(b, fmt="%.0f%%", fontsize=9); ax[0].set_xticks(range(5), ["1–12", "13–24", "25–36", "over 36", "never\nlisted"]); ax[0].set_xlabel("Months from year end to exclusion"); ax[0].set_ylabel("Payments fell by more than half (%)")
    L = pd.read_csv(h); L = L[(L.measure == "pl") & L.versus.isna() & L.subset.isin(["01-12", "13-24", "25-36"])]
    for m, off, c, mk, lab in (("TEMP|forward", -.1, "k", "s", "With year-over-year change"), ("BASE|forward", .1, "0.55", "o", "Without")):
        q = L[L.model == m].sort_values("subset"); ax[1].errorbar(np.arange(3) + off, q.est, [q.est - q.lo, q.hi - q.est], color=c, ls="none", marker=mk, capsize=3, label=lab)
    ax[1].set_xticks(range(3), ["1–12", "13–24", "25–36"]); ax[1].set_xlabel("Months from year end to exclusion"); ax[1].set_ylabel("AUC (95% interval)"); ax[1].set_ylim(.65, .95); ax[1].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(o / "fig4_change_by_lead.png"); plt.close(fig)
print("FINISHED OK", sorted(x.name for x in o.iterdir()))
