"""E13, part 2. Positives: exclusions in months 13-36 after the scored year. Providers excluded within 12 months are left out. No fitting.
all        : every other provider
not_fallen : only providers whose payments had not fallen by more than half (known on the decision date)
Main comparison, fixed in advance: early target, peer-relative change minus base features, among providers not fallen. Everything else is secondary."""
from features import *
o = RES / "e13"; FS = ["BASE", "CHG", "PCHG", "ALL"]; ARM = ["std", "early", "early_nc"]; Q = []; N = []; pd.set_option("display.width", 220, "display.max_rows", 200)
for t in range(2018, 2023):
    for f in FS:
        d = pd.read_parquet(o / f"scores_t{t}_{f}.parquet"); d = d[d.lead != 1]
        for pop, z in (("all", d), ("not_fallen", d[~d.fell])):
            y = (z.lead >= 2).astype(int); N.append(dict(t=t, fs=f, pop=pop, n=len(z), pos=int(y.sum())))
            for a in ARM: Q.append(pd.concat([z.loc[y == 1, ["npi", "year", "lead", "rule"]].reset_index(drop=True), placements(y, z[a], z.fold, z.ptype)], axis=1).assign(pop=pop, m=f"{f}|{a}"))
Q = pd.concat(Q); N = pd.DataFrame(N); print(N[N.fs == "BASE"].pivot(index="t", columns="pop", values=["n", "pos"]).to_string()); rows = []
for pop, q in Q.groupby("pop"):
    W = {c: q.pivot_table(index=["npi", "year", "lead"], columns="m", values=c) for c in ("pl", "pl_type", "top1")}; ix = W["pl"].index; b = Boot(ix.get_level_values(0).to_numpy(), 5000); ld = ix.get_level_values(2).to_numpy(); S = {"13-36": ld > 0, "13-24": ld == 2, "25-36": ld == 3}
    C = [(m, None) for m in W["pl"]] + [(f"{f}|{a}", f"BASE|{a}") for f in FS[1:] for a in ARM] + [(f"{f}|{a}", f"{f}|std") for f in FS for a in ARM[1:]]
    for c in W:
        for m, r in C:
            for s, k in S.items(): rows.append(dict(pop=pop, measure=c, model=m, minus=r or "", months=s, **b((W[c][m] - (W[c][r] if r else 0)).to_numpy(), k)))
R = pd.DataFrame(rows); R.to_csv(o / "summary.csv", index=False); R["v"] = [f"{e:.3f} [{l:.3f},{h:.3f}]" for e, l, h in zip(R.est, R.lo, R.hi)]
for c in ("pl", "pl_type", "top1"): print("\n==", c); print(R[R.measure == c].pivot(index=["model", "minus"], columns=["pop", "months"], values="v").to_string())
print("\nMAIN", R[(R["pop"] == "not_fallen") & (R.measure == "pl") & (R.model == "PCHG|early") & (R.minus == "BASE|early") & (R.months == "13-36")].to_string(index=False)); print("FINISHED OK")
