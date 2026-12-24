"""E1b: paired differences against XGBoost on the same excluded providers (saved scores, no refitting)."""
from common import *
SKIP = {"svm_rbf__1to5__1", "linearsvc__1to1__0", "linearsvc__1to50__2"}   # not the settings chosen on validation data in the sweep
o = RES / "e1"; P = {f.name[:-12]: pd.read_parquet(f).set_index(["Rndrng_NPI", "year"]) for f in sorted(o.glob("*_pos.parquet")) if f.name[:-12] not in SKIP}; b = P["xgb__none__0"]
u, inv = np.unique(b.index.get_level_values(0), return_inverse=True); W = np.random.default_rng(0).multinomial(len(u), np.ones(len(u)) / len(u), size=5000)[:, inv].astype(float); rows = []
for m, q in P.items():
    if m == "xgb__none__0": continue
    r = dict(model=m)
    for c in ("pl", "pl_type", "top1"):
        d = (q[c].reindex(b.index) - b[c]).to_numpy(); k = np.isfinite(d); bs = (W[:, k] * d[k]).sum(1) / W[:, k].sum(1); r.update({c: d[k].mean(), c + "_lo": np.percentile(bs, 2.5), c + "_hi": np.percentile(bs, 97.5)})
        r[c + "_p"] = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 2 / 5000)
    rows.append(r)
R = pd.DataFrame(rows).sort_values("pl", ascending=False)
for c in ("pl", "pl_type", "top1"):   # Holm correction over the 16 comparisons
    s = R[c + "_p"].sort_values(); R[c + "_holm"] = (s * np.arange(len(s), 0, -1)).cummax().clip(upper=1)
R.to_csv(o / "paired_vs_xgb.csv", index=False); pd.set_option("display.width", 220); print(R[["model"] + [c + x for c in ("pl", "pl_type", "top1") for x in ("", "_lo", "_hi", "_holm")]].round(3).to_string(index=False)); print("FINISHED OK")
