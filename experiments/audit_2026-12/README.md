# Audit experiments, December 2026

Scripts read existing project data and write only to `processed/panel_1323` and `results/audit_2026-12` on Amarel scratch.

| Script | Purpose |
|---|---|
| `common.py` | Paths, exclusion events, metrics |
| `build_panel.py YEAR` | One row per provider-year; suppressed values stay missing |
| `e0_list_cutoff.py` | Label counts by exclusion-list cut-off. Run first: writes `leie_events.parquet` |
| `e1_saved_scores.py`, `e1b_paired.py` | Intervals and paired tests on saved model scores |
| `e2_prospective.py T FEATURES H` | Forward-in-time evaluation on unseen providers |
| `e3_gap.py CV DEPTH DATA [repN MODEL]` | Paper gap tests and full replication |
| `e4_analyze.py H` | Paired intervals for e2 |
| `e5_lgbm.py FOLD` | LightGBM diagnosis |
| `e7_change_check.py T VARIANT H` | Stress tests of the year-over-year features |
| `e8_change_desc.py`, `e9_period_test.py` | Months-to-exclusion and period analyses |
| `e6_figures.py` | Figures and replication table |
| `e11_by_rule.py` | Forward results by exclusion rule |
| `features.py` | Shared builder for e13, e15 and e16: labels, folds, feature sets, bootstrap |
| `e12_place_of_service.py VARIANT MODEL`, `e12_analyze.py` | Place of service: split rows or added features |
| `e13_early_target.py T FEATURES`, `e13_analyze.py` | Target limited to exclusions in months 13–36 |
| `e14_specialty_fp.py` | Results by specialty, false positives, calibration |
| `e15_univariate.py YEAR`, `e15_analyze.py`, `e15_shapes.py` | Each feature against later exclusion |
| `e15_match.py YEAR`, `e15_adjust.py` | Features taken together, matched on specialty and year |
| `e15_model.py T drop/alone`, `e15_model_analyze.py` | What each feature group adds to the model |
| `e16_peer_change.py T H SET`, `e16_analyze.py` | Peer-relative change alone. Corrects `TEMP_PEER` in e7, which also held the peer-rank features |
| `feature_names.py`, `feature_figures.py OUT_DIR` | Plain feature names; figures for the feature analysis |

Order: `e0`, `build_panel`, then `e1`/`e2`/`e3`/`e5`/`e7` in any order, then `e4`, `e8`, `e9`, `e6`.

Run a set: `sbatch -J NAME --array=1-N slurm/array.sbatch slurm/tasks_NAME.txt` (use `--mem=96G` for `e3`).

Results are not in git. Summary tables and per-provider scores stay on Amarel; the main figures are in `paper/figures`.
