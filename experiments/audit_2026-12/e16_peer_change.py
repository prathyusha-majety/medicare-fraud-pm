"""E16: peer-relative change by itself. Correction to E7/E10: the variant TEMP_PEER in e7_change_check.py also contained the 13 peer-rank features,
because the test `"PEER" in FS` is true for that name. Same rows, folds, labels and settings as E2 and E7, forward arm only.
usage: e16_peer_change.py T H SET    SET = PCHG (base + peer-relative change) | PEER_PCHG (adds peer rank; must equal the saved TEMP_PEER scores)"""
import sys, time
from features import *
T, H, FS = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; TRAIN = [T - H - 2, T - H - 1, T - H]; assert TRAIN[0] >= 2013 and T + H <= 2025; o = RES / "e16"; o.mkdir(parents=True, exist_ok=True); t0 = time.time()
first, rule = events(); D, G = build(TRAIN + [T], first); fo = folds(D, first); num = G["AGG"] + G["SBP"] + (G["PEER"] if FS == "PEER_PCHG" else []) + G["PCHG"] + ["has_prev"]
X = np.hstack([D[num].to_numpy("float32"), pd.get_dummies(D[["ptype", "ent"]], dtype="float32").to_numpy("float32")]); yr = D.year.to_numpy(); y = within(D, H).astype("int8"); te = yr == T; tr = np.isin(yr, TRAIN); s = np.full(len(D), np.nan, "float32"); print(T, H, FS, X.shape, "train pos", int(y[tr].sum()), "test pos", int(y[te].sum()), f"{time.time()-t0:.0f}s", flush=True)
for k in range(5): q = te & (fo == k); m = tr & (fo != k); s[q] = fit(X[m], y[m]).predict_proba(X[q])[:, 1]; print("fold", k, f"{time.time()-t0:.0f}s", flush=True)
out = D.loc[te, ["npi", "year", "ptype"]].assign(fold=fo[te], y=y[te], rule=D.npi[te].map(rule).to_numpy(), months=((D.fx - D.eoy).dt.days / 30.44)[te], forward=s[te]); out.to_parquet(o / f"scores_t{T}_H{H}_{FS}.parquet", index=False)
z = pd.read_parquet(RES / f"e7_H{H}/scores_t{T}_TEMP_PEER.parquet").set_index("npi").forward.reindex(out.npi).to_numpy(); print("against saved TEMP_PEER: largest difference", float(np.abs(z - out.forward.to_numpy()).max())); print(f"FINISHED OK {T} {H} {FS} {time.time()-t0:.0f}s")
