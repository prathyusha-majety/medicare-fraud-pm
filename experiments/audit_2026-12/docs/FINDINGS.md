# Findings

Last updated: 24 December 2026. Brackets are 95% intervals from resampling excluded providers (2,000 draws; 1,000 for finding 4). They cover test sampling, not training randomness. Experiment codes (E0–E16) are in `EXPERIMENT_LOG.md`.

"Later excluded" means listed on LEIE under one of the seven fraud-related rules. It does not mean proven fraud, and "not listed" does not mean legitimate.

## 1. The paper's label set can be rebuilt almost exactly (E0)

| Exclusion list cut-off | Providers listed | Fraud rows, 2013–2019 (rounded rule) |
|---|---|---|
| January 2019 (used in our replication) | 4,304 | 2,392 |
| January 2020 | 4,673 | 3,138 |
| **January 2021** | **5,090** | **3,953** |
| January 2023 | 5,886 | 6,103 |
| **Paper** | **5,046** | **3,954** |

The paper says it used lists from 2013–2019, but its counts match a list running to about the start of 2021. This is a match on counts, not proof of what the authors did. Cut-offs were tried every six months.

## 2. The replication gap sits in the Aggregated data (E3)

Paper's protocol: provider-grouped folds, 6 × 5 = 30 runs per cell, XGBoost depth 4, Random Forest depth 16, labels matched as above.

| Data | XGBoost: ours | Paper | Gap | Random Forest: ours | Paper | Gap |
|---|---|---|---|---|---|---|
| Summary by Provider | 0.809 | 0.831 | −0.022 | 0.807 | 0.794 | +0.013 |
| Aggregated | 0.762 | 0.939 | **−0.177** | 0.747 | 0.825 | **−0.078** |
| Aggregated-Enriched | 0.805 | 0.954 | **−0.149** | 0.803 | 0.872 | **−0.069** |

- Summary by Provider replicates to within about 0.02 with both learners. Everything containing the Aggregated features does not.
- In the paper XGBoost beats Random Forest by 0.115 on Aggregated data. Here the difference is 0.015.
- Matching the labels does not close the gap: 0.803 with January 2019 labels, 0.805 with matched labels.
- Ordinary folds, where a provider can be in both training and test data, raise AUC to 0.879 at depth 4 and 0.914 at depth 32. Even that leak does not reach 0.954.
- Adding the billing year as a feature raises AUC to 0.837. That does not reach it either.
- An independent preprint using 2019 Part B data and later exclusions reports AUC 0.749–0.778, close to ours ([Hasan, 2026, not peer reviewed](https://www.researchsquare.com/article/rs-11847729/v1)).

**Conclusion:** the paper's Aggregated result is not reproduced from today's public files, and none of the explanations tested accounts for it. We cannot say why. Gender and the older chronic-condition columns are no longer published, so an exact rebuild is not possible.

## 3. LightGBM's collapse was a settings problem (E5)

Without rebalancing, AUC was 0.560. With `min_child_weight=1` it is 0.773, with 10 it is 0.776, and with `max_delta_step=1` it is 0.779. The largest leaf value drops from about 18,000 to 7.7.

## 4. Nine models are tied on AUC, and specialty does much of the work (E1, E1b)

| Model | AUC, all rows | Difference from XGBoost | AUC within the same specialty | Recall in top 1% |
|---|---|---|---|---|
| XGBoost | 0.780 [0.765, 0.796] | | 0.708 | 0.150 |
| LightGBM (1:5) | 0.778 | −0.002 [−0.008, 0.004] | 0.704 | 0.141 |
| Extra Trees | 0.776 | −0.005 [−0.012, 0.003] | 0.691 | 0.118 |
| CatBoost | 0.775 | −0.006 [−0.012, 0.000] | 0.706 | 0.142 |
| FT-Transformer | 0.772 | −0.009 [−0.017, 0.000] | 0.685 | 0.144 |
| Random Forest | 0.763 | −0.017 [−0.027, −0.007] | 0.706 | 0.130 |
| Logistic regression | 0.761 | −0.020 [−0.031, −0.008] | 0.667 | 0.121 |

- Paired tests with Holm correction: LightGBM, Extra Trees, CatBoost, FT-Transformer, Rotation Forest, TabM, Balanced Random Forest and RBF-SVM cannot be separated from XGBoost on AUC. The other eight are lower.
- Only LightGBM, CatBoost and Rotation Forest also cannot be separated from XGBoost within specialty and in the top 1%.
- "Cannot be separated" is not proof of equality. The differences are small, so more model types are unlikely to help.
- Programme-related crime (a1) is easiest to rank (0.832); licence loss (b4) is hardest of the five rules present (0.735).
- Exclusions 1–2 years ahead are ranked best (0.81), falling to 0.73 at 7 years.

## 5. Tested as it would be used, the baseline scores about 0.76, not 0.81 (E2, E4)

Design: score billing year *t* using only exclusions known by 31 December of *t*, on providers not used in training. A positive is a provider excluded in the next 24 months. Test years 2017–2023; 801 positive provider-years, 593 providers.

| Setup, base features | AUC |
|---|---|
| Specialty rate only | 0.695 [0.674, 0.716] |
| XGBoost, closed 24-month labels | 0.758 [0.740, 0.778] |
| XGBoost, every exclusion known by *t* | 0.771 [0.753, 0.790] |

On the same 537 positives from 2019–2023, the project's standard cross-validation gives 0.807. The forward design is lower by 0.039 [0.019, 0.059] with all known labels, and by 0.053 [0.032, 0.073] with closed windows. Part of this is fewer training positives and 25 fewer feature columns, not time alone.

**No measurable ageing.** With equal-sized training sets, a two-year-old model does as well as a same-year model (+0.012 [−0.009, 0.034]), and a four-year-old model does as well as a two-year-old one (−0.008 [−0.029, 0.013]).

## 6. Year-over-year change is the strongest new signal, but mostly a late one (E2, E7, E8, E10)

| Features added to the base set | Change in AUC | Recall in top 1% |
|---|---|---|
| None (base) | 0.758 | 10.6% |
| Service mix, facility share, virtual care | +0.024 [0.013, 0.036] | 11.7% |
| Rank within specialty and year | +0.020 [0.008, 0.031] | 10.4% |
| Year-over-year change | **+0.075 [0.061, 0.091]** | **22.6%** |
| Year-over-year change relative to specialty peers | +0.077 [0.062, 0.093] | 22.1% |
| Peer rank and peer-relative change together | +0.089 [0.073, 0.105] | 23.1% |
| Mix, rank and year-over-year change together | +0.092 [0.076, 0.109] | 23.7% |

PR-AUC and precision, from one model per year that scores every provider (random ranking: about 0.0001):

| Features | Median PR-AUC, 7 years | Precision in top 1,000 |
|---|---|---|
| Base | 0.0007 | 0.20% |
| Year-over-year change | 0.0017 | 0.77% |
| Mix, rank and year-over-year change together | 0.0021 | 0.77% |

Use medians here. In 2021 the base model placed two excluded providers at the very top, which lifted that year's PR-AUC to 0.0177. In 2017 alone, change features account for 23 of their 54 hits in the seven top-1,000 lists.

Why this is not early warning:

| Months from year end to exclusion | Payments fell by more than half | Gain in AUC from change features |
|---|---|---|
| 1–12 | 55% | +0.105 [0.072, 0.138] |
| 13–24 | 33% | +0.063 [0.044, 0.083] |
| 25–36 | 19% | +0.025 [0.011, 0.040] |
| Never listed | 7% | |

- When the latest year's change is withheld, the gain is only +0.012 [0.002, 0.021], and recall in the top 1% does not clearly improve.
- When falls are hidden from the model, about half the AUC gain remains (+0.040), but most of the recall gain goes.
- A smaller signal does remain early. For exclusions 25–36 months ahead, peer-relative change adds +0.027 [0.013, 0.042] AUC and lifts recall in the top 1% from 9.7% to 12.6%.
- Measuring change against specialty peers is no better than plain change: +0.002 [−0.003, 0.007].
- **Correction, 24 December 2026.** Earlier versions gave +0.089 and +0.033 for "peer-relative change". Those runs also contained the 13 peer-rank features by mistake (see `EXPERIMENT_LOG.md`, E16).
- The likely reading is that billing collapses as a case closes in: arrest, payment suspension, or the provider winding down. Exclusion dates alone cannot confirm which.

**How to describe it:** "a sharp fall in billing often precedes exclusion", not "we detect fraud early". See section 10 for the direct test of early warning.

## 7. Performance is lower after 2019, but not clearly because of COVID (E4, E9, E10)

| Contrast with 2017–2019 | Base features | With change features |
|---|---|---|
| 2020–2021, 24-month window | −0.033 [−0.081, 0.015] | −0.060 [−0.101, −0.021] |
| 2022–2023, 24-month window | −0.043 [−0.085, −0.001] | −0.053 [−0.090, −0.017] |
| 2020–2021, 36-month window | −0.016 [−0.051, 0.021] | −0.033 [−0.067, 0.003] |
| 2022, 36-month window | −0.030 [−0.073, 0.014] | −0.046 [−0.087, −0.005] |

- COVID clearly changed billing: the median provider's payments fell 14% in 2020 and rose 13% in 2021, against changes of under 3% in 2014–2019.
- The general fall in billing is not the cause. Measuring change against specialty peers cancels it, yet a 2020–2021 drop remains: −0.047 [−0.087, −0.008] (corrected; earlier −0.067).
- Performance did not recover in 2022–2023, so this looks like a lasting shift, or fewer training positives, rather than a temporary COVID effect.
- Many contrasts were examined. Treat this as exploratory.

## 8. Filling suppressed values with 0 did not hurt accuracy (E2)

Zero-filling against keeping values missing: −0.002 [−0.008, 0.003]. Keep them missing because it is correct, not because it scores better.

## 9. Place of service makes little difference (E12)

Splitting rows by place of service has no measurable effect on any of seven models. Adding features for it helps only logistic regression (0.761 to 0.770), which still ranks below XGBoost without them (0.780).

## 10. A small early signal is real (E13)

Target: exclusions 13–36 months after year end, billing years 2018–2022. Providers excluded within 12 months are left out. The second and third columns keep only providers whose payments had **not** fallen by more than half (702 provider-years, 529 providers).

| Features | AUC, all | AUC, billing not collapsed | Gain over base | Recall in top 1% |
|---|---|---|---|---|
| Base | 0.739 | 0.740 | | 12.0% |
| + yearly change | 0.787 | 0.760 | +0.021 [0.009, 0.033] | 15.4% |
| + peer-relative change (**main comparison, fixed in advance**) | 0.788 | 0.761 | **+0.021 [0.009, 0.033]** | 13.8% |
| + mix, rank and peer-relative change | 0.798 | 0.773 | +0.033 [0.018, 0.048] | 15.8% |

- So an early signal exists, but it is about a third of the gain in section 6.
- For peer-relative change alone, the gain in recall is not clear (+0.019 [−0.006, 0.042]).
- Training only on later exclusions does not help (−0.011 [−0.018, −0.004] for the largest set). Also dropping collapsed billing from training makes it slightly worse (−0.019 [−0.030, −0.009]).

## 11. Results by specialty and false positives (E14)

Full feature set, 24-month window, 2017–2023.

| Specialty | Later-excluded provider-years | AUC | Found in top 1% |
|---|---:|---:|---:|
| Internal medicine | 141 | 0.869 | 53 |
| Family practice | 133 | 0.816 | 35 |
| Nurse practitioner | 59 | 0.807 | 3 |
| Chiropractic | 41 | 0.720 | 7 |
| Psychiatry | 35 | 0.815 | 8 |
| Physical therapy | 17 | 0.783 | 0 |
| No billing in the previous year | 33 | 0.696 | 0 |

The top 1% held 77,207 provider-years. 190 were excluded within 24 months; 77,017 were not. Of those 77,017:

- 55% had payments fall by more than half. Of these, 47% did not bill at all the next year. Retirement or a change of employer leaves the same trace.
- 0.73% were excluded later, about 10 times the rate of their specialty. More than 99% were never excluded in these data.
- Pain management is flagged 7 times as often as its share of providers, general practice 5 times, psychiatry 4 times.
- Scores overstate risk at the very top: 194 predicted against 65 observed per 10,000 in the top 0.1%.

## 12. How each feature relates to exclusion (E15)

Full report: `feature_analysis/FEATURE_ANALYSIS.md`. Rank correlation runs from −1 to 1.

- Falling payments are the strongest sign (−0.47), mostly a late one (−0.59 for months 1–12, −0.40 for months 13–24).
- Steady signs: more days per patient (+0.33), low facility share (−0.27), low charges relative to the allowed amount (−0.26), younger patients (−0.20).
- High payment per patient compared with peers is stronger further ahead (+0.06, then +0.23).
- Size is weak (+0.05), because crime (+0.15) and license loss (−0.12) point in opposite directions.
- 104 of 128 features are related to exclusion after correction, in 56 distinct groups.
- Plain correlations are near zero (largest 0.014) because only 1 provider-year in 7,500 is positive.
- In the model, only the change features are hard to replace. Without them AUC falls by 0.063 [0.051, 0.076] and recall in the top 1% drops from 23.5% to 11.5%. Removing any other group costs 0.007 or less.

## What this means in practice

Among about 1.1 million providers a year, roughly 114 are excluded in the next 24 months. The best feature set puts about 24% of them in the top 1%. That list holds about 11,000 providers and about 27 later-excluded ones, or 1 in 400. This may help prioritise reviews. It cannot support action against a provider.

## Novelty check (limited: five searches, two sources read in part)

A fuller search on 24 December is in `LITERATURE.md`. It found three public projects that already test forward in time with exclusion labels.

| Work | Overlap | What it does not do |
|---|---|---|
| [NIJ report 306161, Simpson et al.](https://www.ojp.gov/pdffiles1/nij/grants/306161.pdf) | Trains on earlier exclusion cohorts, tests on 2019, looks 1–5 years ahead | Uses 472 matched pairs, not the population; no COVID years |
| [Hasan, 2026 preprint](https://www.researchsquare.com/article/rs-11847729/v1) | Labels 2019 billing by later exclusion; finds models tie | One billing year, sampled controls, random folds |
| [Leevy et al., 2020](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-020-00312-x) | Effect of training period on Medicare fraud models (abstract only read) | Part D, DMEPOS and combined data, before COVID |

**Do not claim to be first.** Forward testing with exclusion labels is not new. What can still be claimed is listed in `LITERATURE.md`.
