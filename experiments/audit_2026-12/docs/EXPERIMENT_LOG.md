# Experiment log

Code: Amarel `~/medicare-fraud-pm/experiments/audit_2026-12` (copy in `audit_2026-12/`). Results: `/scratch/sm3664/medicare-fraud/results/audit_2026-12`. Python env `mfraud` (scikit-learn 1.9.1, XGBoost 3.4.2, LightGBM 4.7.0). Earlier experiments are in the repo's `docs/` and the December thesis progress report.

## December 2026 audit

| ID | Question | Script | SLURM job | Seeds | Status |
|---|---|---|---|---|---|
| E0 | Which list cut-off gives the paper's label counts? | `e0_list_cutoff.py` | interactive | none | Done |
| E1 | How certain are the saved model results? | `e1_saved_scores.py` | 65845894 | bootstrap 0 | Done, 17 models |
| E1b | Which models differ from XGBoost? | `e1b_paired.py` | interactive | bootstrap 0 | Done, 16 paired tests, Holm correction |
| Panel | One row per provider-year, 2013–2023, suppressed values missing | `build_panel.py` | 65845893 + interactive | none | Done, 11 files, no rows lost |
| E2 | How well does the model do forward in time on unseen providers? | `e2_prospective.py` | 65848043 | folds 42, model 0 | Done, 47 tasks |
| E2b | Change features with a 36-month window | `e2_prospective.py`, `e7_change_check.py` | 65849847 | as E2 | Done, 10 tasks |
| E3 | Do fold type, depth or billing year explain the paper gap? | `e3_gap.py` | 65846040 | 0 | Done, 16 tasks |
| E3 repl | Full replication on matched labels, 30 runs each | `e3_gap.py … rep0–5` | XGBoost 65848533, forest 65848534 | repeat = seed | Done, 36 tasks, 30 runs per cell |
| E4 | Paired intervals for E2 | `e4_analyze.py` | interactive | bootstrap 0 | Done |
| E5 | Why does LightGBM collapse without rebalancing? | `e5_lgbm.py` | 65845895 | 0 | Done, 5 folds |
| E6 | Figures and replication table | `e6_figures.py` | interactive | none | Done |
| E7 | Stress tests of the year-over-year gain | `e7_change_check.py` | 65849846 | as E2 | Done, 21 tasks |
| E8 | Is the gain early warning or a trace of enforcement? | `e8_change_desc.py` | interactive | bootstrap 0 | Done |
| E9 | Do test periods differ? | `e9_period_test.py` | interactive | bootstrap 0 | Done |
| E10 | Does peer-relative change remove the COVID drop, or give earlier warning? | `e7_change_check.py` (TEMP_PEER, TEMP_LAG) | 65851419 | as E2 | Done, 17 tasks |
| E11 | Does the gain from yearly change hold for every exclusion rule? | `e11_by_rule.py` | interactive | bootstrap 0 | Done, no refitting. Gain +0.064 to +0.096, all five intervals above zero; three rules have only 30–63 positives |
| E12 | Does place of service change the model comparison? (notebook 19 repeated, saving what intervals need) | `e12_place_of_service.py`, `e12_analyze.py` | 65863586, 65863588 | 42 | Done, 105 fits. Every fold AUC equals notebook 19 |
| E13 | Can exclusions more than 12 months away be predicted? | `e13_early_target.py`, `e13_analyze.py` | 65863587, 65863589 | as E2 | Done, 20 tasks. Base and yearly-change scores equal E2 exactly |
| E14 | Results by specialty; who are the false positives? | `e14_specialty_fp.py` | 65863638 | bootstrap 0 | Done, no refitting |
| E15a | How does each of 128 features relate to exclusion within 24 months? | `e15_univariate.py`, `e15_analyze.py`, `e15_shapes.py` | 65863639, 65863641 | bootstrap 0 | Done, 10 years |
| E15b | What does each feature group add to the model? | `e15_model.py`, `e15_model_analyze.py` | 65863640, 65863642 | as E2 | Done, 14 tasks |
| E15c | Which features keep their link when taken together? | `e15_match.py`, `e15_adjust.py` | 65864740 | matching 0 | Done, 1,417 matched sets |
| E16 | Peer-relative change without the peer-rank features (correction to E10) | `e16_peer_change.py`, `e16_analyze.py` | 65865666 | as E2 | Done, 8 tasks |

### Hypotheses and outcomes

| ID | Expected | Outcome |
|---|---|---|
| E0 | Some later cut-off reaches 3,954 rows | Supported: January 2021 gives 3,953 |
| E3 | Matched labels or provider overlap explains the gap | **Not supported.** Best leaky setup reaches 0.914, not 0.954 |
| E5 | Extreme leaf values cause the collapse | Supported |
| E2 | Forward testing scores lower than cross-validation | Supported: 0.758–0.771 against 0.807 |
| E2 | Peer rank and service mix help | Supported, small gains (+0.020, +0.024) |
| E2 | Keeping suppressed values missing improves accuracy | **Not supported.** No difference |
| E7 | The change-feature gain is genuine early warning | **Mostly not supported.** Largely gone when the latest year is withheld |
| E7 | Older models do worse at equal training size | **Not supported** at this precision |
| E9 | Performance drops during COVID and recovers | **Not supported as stated.** Lower after 2019, with no recovery |
| E10 | Removing the across-the-board 2020 fall removes the COVID-period drop | **Not supported.** A drop stays (corrected in E16: −0.047, not −0.067) |
| E12 | Place of service changes the ranking of models | **Not supported.** Only logistic regression improves (+0.009) and it stays below XGBoost |
| E13 | Peer-relative change helps for exclusions 13–36 months ahead among providers whose billing had not collapsed | Supported, small: +0.021 [0.009, 0.033] |
| E13 | Training only on later exclusions gives better early warning | **Not supported.** AUC changes by −0.005 to −0.013; dropping collapsed billing as well is worse |
| E14 | The model works equally well in every specialty | **Not supported** at the top of the list: 38% recall in internal medicine, 3 of 59 nurse practitioners, 0 of 17 physical therapists |
| E15 | Size of billing is a strong sign | **Not supported.** Total payments: rank correlation +0.05. It is +0.15 for crime and −0.12 for license loss |
| E16 | Change relative to peers beats plain change | **Not supported.** +0.002 [−0.003, 0.007] |

### Design choices fixed before the results

- XGBoost for E2 and E7: 200 trees, depth 4, learning rate 0.05, no rebalancing. This is the best setting from the earlier sweep, which used 2019–2023 folds, so a slight optimism for those test years is possible.
- E2 test years 2017–2023, three training years ending *H* years before the test year, five provider folds. Providers already excluded by the end of the scored year are dropped.
- E7 to E11 were added **after** seeing E2, to test its surprising result. They are follow-ups, not pre-planned tests.
- E13: one main comparison was fixed before the runs (peer-relative change against base, trained on exclusions in months 13–36, among providers whose payments had not fallen by more than half). Everything else in E13 is secondary.
- E14 and E15 describe the data. They cover the same years as the forward tests, so features must not be picked from them and then reported on those years as unseen.
- E15c: total payments and mean submitted charge were left out because of overlap (variance inflation 30 and 9). This was decided before seeing any odds ratio.

### Checks

- Notebook 04 labels rebuilt from the exclusion list: 0 mismatches in 5,626,423 rows.
- Saved scores line up with row order for all models (fold 0 AUC matches the stored value).
- Earlier replication averages recomputed and confirmed. The January 2023 label run has 25 of 30 folds, not 30.
- Year-over-year values recomputed from the raw CMS files for 3,000 providers: largest difference 0.0000006. 18,757 providers in the 2019 summary file have no published service lines, so they count as having no previous year; 1 of 101 positives is affected.
- No single feature separates positives strongly (best AUC 0.67 in 2017, 0.65 in 2021).

### Mistakes and reruns

- I first read E2 as "forward training beats same-year training" (+0.052). That was caused by training size (231–506 positives against 64–114). E7 with equal sizes shows no difference.
- I first judged models tied because their intervals overlapped, which is not a valid test. E1b replaced it.
- The first E1 run used RBF-SVM at 1:5 and LinearSVC at 1:1. The sweep had chosen 1:1 and 1:5. E1b uses the chosen settings; the others are kept on disk.
- **Mislabelled result (E7, E10), found and corrected on 24 December 2026.** The script switched on the 13 peer-rank features whenever a set's name contained "PEER". So the set `TEMP_PEER`, reported as "peer-relative change", also held peer rank. E16 proves the cause: with both sets switched on, it reproduces the old scores exactly (largest difference 0.0).

  | Number | Reported before | Peer-relative change alone |
  |---|---|---|
  | AUC, 24-month window | 0.847 (+0.089) | 0.835 (+0.077 [0.062, 0.093]) |
  | Recall in top 1% | 23.1% | 22.1% |
  | Gain at 25–36 months | +0.033 | +0.027 [0.013, 0.042] |
  | 2020–2021 against 2017–2019 | −0.067 | −0.047 [−0.087, −0.008] |

  The plain yearly change, stress tests and full model were not affected. The old scores and script are kept as they were. The paper and draft pushed on 24 December (commits up to 5e96187) contain the old numbers.
- E15c: the first run started before all matched files were visible. The second did not converge, because the flag for a previous year is constant when only stable providers are kept. The third run is the one reported.
- An early smoke test of all features (AUC 0.87) ran on a sample enriched with excluded providers. It is not a result.
