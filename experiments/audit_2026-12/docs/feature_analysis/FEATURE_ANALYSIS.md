# How each feature relates to later exclusion

Medicare Part B, billing years 2014–2023. Written 24 December 2026.

**Label:** the provider was excluded within 24 months after the billing year, under seven fraud-related rules. **Positives:** 1,417 provider-years from 994 providers, out of 10.6 million. **Features:** 128.

"Excluded" does not mean every claim was fraudulent, and "not excluded" does not mean legitimate. Everything here is an association, not a cause.

## The short version

- **Falling billing is the strongest sign.** Change in payments from the previous year: rank correlation −0.47 (−0.50 to −0.44). The lowest tenth is excluded at 4.89 times the average rate.
- **It is mostly a late sign.** It is −0.59 for exclusions in the next 12 months and −0.40 for months 13–24.
- **Intensity per patient is the best steady sign.** More days per patient (+0.33 (0.29 to 0.36)) and more payment per patient than peers (+0.17 (0.13 to 0.21)). Payment per patient is *stronger* further ahead of exclusion (+0.06 → +0.23).
- **Size alone says little.** Total payments: +0.05 (0.01 to 0.09). This hides two opposite links: +0.15 for program-related crime, −0.12 for license loss.
- **Many features repeat each other.** 104 of 128 are related to exclusion after correction, but the 128 form only 56 distinct groups.
- **Ordinary correlation is the wrong tool here.** The largest Pearson value is 0.014. See the next section before quoting any correlation from these data.

## Why plain correlation looks like zero

Only 1 provider-year in 7,500 is positive. With labels this rare, Pearson and Spearman correlations are close to zero by construction. A *perfect* feature, one that places every excluded provider above everyone else, would reach a Spearman correlation of only 0.02.

| Measure | Largest value found | Feature |
|---|---:|---|
| Pearson | −0.014 | Change in total payments |
| Spearman | −0.010 | Change in total payments |
| Rank correlation (used here) | −0.47 | Change in total payments |

**Rank correlation** = (chance that an excluded provider has a higher value than another provider of the same year) − (chance of a lower value). It runs from −1 to 1, equals 2 × AUC − 1, and does not depend on how rare the label is. Zero means no link. Intervals come from resampling providers.

## Strongest features, one per group of near-duplicates

![Strength of features](figures/feature_strength.png)

† patient-condition shares exist only for 2019–2023.

| Feature | Group | All providers (95% interval) | Same specialty | Near-duplicates |
|---|---|---:|---:|---:|
| Change in total payments | Yearly change | −0.47 (−0.50 to −0.44) | −0.46 | 3 |
| Change in patients | Yearly change | −0.41 (−0.44 to −0.38) | −0.40 | 1 |
| Change in payment per patient | Yearly change | −0.37 (−0.40 to −0.33) | −0.36 | 1 |
| Change in services per patient | Yearly change | −0.33 (−0.37 to −0.30) | −0.32 | 1 |
| Change in billing codes used | Yearly change | −0.33 (−0.36 to −0.30) | −0.32 | 1 |
| Patients with cancer | Patient conditions | −0.33 (−0.39 to −0.25) | −0.27 | 0 |
| Patient-days per patient | Service mix | +0.33 (0.29 to 0.36) | +0.25 | 0 |
| Facility share of payments | Service mix | −0.27 (−0.30 to −0.24) | −0.24 | 2 |
| Charges relative to allowed amount | Service mix | −0.26 (−0.29 to −0.23) | −0.22 | 0 |
| Patients with diabetes | Patient conditions | +0.26 (0.20 to 0.31) | +0.24 | 0 |
| Patients with anxiety | Patient conditions | +0.25 (0.18 to 0.31) | +0.22 | 2 |
| Peer rank: patient-days per patient | Peer rank | +0.25 (0.21 to 0.28) | +0.25 | 0 |
| Peer rank: services per patient | Peer rank | +0.23 (0.19 to 0.27) | +0.23 | 0 |
| Patients not on Medicaid | Provider summary | −0.22 (−0.26 to −0.18) | −0.20 | 9 |
| Peer rank: charges relative to allowed amount | Peer rank | −0.22 (−0.26 to −0.19) | −0.22 | 0 |
| Visit share of services | Service mix | +0.20 (0.17 to 0.24) | +0.09 | 0 |
| Average patient age | Provider summary | −0.20 (−0.24 to −0.15) | −0.17 | 1 |
| Per line, mean of patient-days | Aggregated | +0.18 (0.14 to 0.22) | +0.13 | 3 |
| Per line, mean of average charge | Aggregated | −0.17 (−0.20 to −0.14) | −0.17 | 1 |
| Peer rank: payment per patient | Peer rank | +0.17 (0.13 to 0.21) | +0.17 | 0 |

How to read it: −0.47 for change in payments means that an excluded provider had the *lower* value in about 73 of 100 comparisons.

## Results by feature group

| Group | Features | Related to exclusion | Related within specialty | Strongest feature | Its rank correlation |
|---|---:|---:|---:|---|---:|
| Yearly change | 8 | 8 | 8 | Change in total payments | −0.47 |
| Peer-relative change | 7 | 7 | 7 | Peer-relative change in total payments | −0.46 |
| Patient conditions | 25 | 15 | 15 | Patients with cancer | −0.33 |
| Service mix | 14 | 11 | 10 | Patient-days per patient | +0.33 |
| Peer rank | 13 | 10 | 10 | Peer rank: patient-days per patient | +0.25 |
| Provider summary | 31 | 28 | 20 | Patients not on Medicaid | −0.22 |
| Aggregated | 30 | 25 | 25 | Per line, mean of patient-days | +0.18 |

"Related" means a false discovery rate below 5% (Benjamini–Hochberg).

## Shape: most links are not straight lines

![Exclusion rate by tenth](figures/feature_bands.png)

Providers are cut into tenths by feature value. The table shows the exclusion rate of a tenth divided by the average rate. \* means ranked within specialty and year.

| Feature | Lowest tenth | 2nd | 5th | 6th | 9th | Highest tenth |
|---|---:|---:|---:|---:|---:|---:|
| Change in total payments | 4.89 | 1.38 | 0.64 | 0.48 | 0.48 | 0.52 |
| Peer rank: patient-days per patient | 0.98 | 0.72 | 0.57 | 0.76 | 1.35 | 2.86 |
| Peer rank: payment per patient | 1.28 | 0.66 | 0.68 | 0.81 | 1.17 | 2.47 |
| Peer rank: total payments | 1.52 | 0.98 | 0.83 | 0.66 | 0.87 | 1.82 |
| Average patient age | 2.66 | 1.37 | 0.67 | 0.65 | 0.72 | 1.08 |
| Charges relative to allowed amount | 1.04 | 2.17 | 1.07 | 0.94 | 0.40 | 0.48 |

- Risk sits in the extremes. The middle of most features is below average.
- Rising billing is not a warning sign. Only falling billing is.
- Payments compared with peers are U-shaped: both the lowest and the highest tenth are above average. A single correlation misses this.

## Early signs and late signs

![By time to exclusion](figures/feature_by_lead.png)

| Feature | Excluded in months 1–12 | Months 13–24 | Reading |
|---|---:|---:|---|
| Change in total payments | −0.59 | −0.40 | Late sign |
| Change in patients | −0.53 | −0.34 | Late sign |
| Change in billing codes used | −0.45 | −0.27 | Late sign |
| Patient-days per patient | +0.30 | +0.34 | Steady |
| Peer rank: payment per patient | +0.06 | +0.23 | Early sign |
| Facility share of services | −0.28 | −0.26 | Steady |
| Charges relative to allowed amount | −0.29 | −0.25 | Steady |
| Average patient age | −0.16 | −0.22 | Steady |
| Total payments | −0.04 | +0.10 | Changes direction |

Reading: later-excluded providers bill more per patient than their peers. When their billing collapses near the end, that sign disappears and the fall takes over.

Late, early, and steady use a difference of 0.08 as the cut. It is a label for reading the table, not a test.

## Crime and license loss look different

![By type of exclusion](figures/feature_by_rule.png)

| Feature | Program-related crime | License loss |
|---|---:|---:|
| Total payments | +0.15 (0.09 to 0.20) | −0.12 (−0.17 to −0.06) |
| Services | +0.18 (0.12 to 0.24) | −0.07 (−0.12 to −0.01) |
| Average patient risk score | +0.15 (0.10 to 0.20) | −0.11 (−0.16 to −0.06) |
| Patients also on Medicaid | +0.21 (0.15 to 0.28) | −0.07 (−0.14 to −0.01) |
| Patients with diabetes | +0.41 (0.33 to 0.49) | +0.07 (−0.03 to 0.16) |
| Patient-days per patient | +0.40 (0.36 to 0.44) | +0.23 (0.17 to 0.28) |
| Change in total payments | −0.52 (−0.57 to −0.48) | −0.45 (−0.50 to −0.41) |
| Facility share of services | −0.27 (−0.31 to −0.24) | −0.26 (−0.31 to −0.22) |
| Charges relative to allowed amount | −0.29 (−0.34 to −0.24) | −0.24 (−0.29 to −0.18) |

Providers excluded for crime bill more, treat sicker patients, and have more patients on Medicaid. Providers excluded for license loss are the opposite. One model for both rules averages over two different pictures.

## Features taken together

Each later-excluded provider-year was matched to 100 others of the same specialty and year (conditional logistic regression). An odds ratio is for one standard deviation. Below 1: higher values go with fewer exclusions. **Bold** passes Holm correction. A flag for billing in the previous year was also in the model.

| Feature | Alone | Together | Together, billing had not collapsed |
|---|---:|---:|---:|
| Change in total payments | 0.38 (0.36 to 0.41) | **0.41 (0.37 to 0.46)** | 0.58 (0.50 to 0.67) |
| Facility share of services | 0.43 (0.38 to 0.49) | **0.52 (0.45 to 0.61)** | 0.53 (0.44 to 0.64) |
| Average patient age | 0.72 (0.66 to 0.77) | **0.73 (0.68 to 0.78)** | 0.68 (0.63 to 0.74) |
| Change in payment per patient | 0.46 (0.43 to 0.49) | **0.79 (0.73 to 0.85)** | 0.95 (0.85 to 1.05) |
| Per line, mean of average payment | 0.77 (0.71 to 0.82) | **0.82 (0.76 to 0.89)** | 0.85 (0.77 to 0.93) |
| Change in billing codes used | 0.52 (0.49 to 0.56) | **0.82 (0.77 to 0.88)** | 0.94 (0.86 to 1.03) |
| Charges relative to allowed amount | 0.69 (0.64 to 0.73) | **0.84 (0.78 to 0.90)** | 0.88 (0.80 to 0.96) |
| Billing codes used | 0.84 (0.78 to 0.90) | **0.87 (0.79 to 0.96)** | 0.86 (0.76 to 0.98) |
| Drug share of lines | 1.15 (1.04 to 1.28) | 0.88 (0.79 to 0.98) | 0.83 (0.72 to 0.96) |
| Change in charges relative to allowed amount | 0.88 (0.83 to 0.94) | 0.94 (0.89 to 1.00) | 0.96 (0.89 to 1.05) |
| Visit share of services | 1.26 (1.16 to 1.37) | 1.01 (0.92 to 1.10) | 1.04 (0.92 to 1.18) |
| Payment concentration | 1.23 (1.15 to 1.32) | 1.02 (0.93 to 1.12) | 1.08 (0.96 to 1.21) |
| Average patient risk score | 1.05 (0.99 to 1.13) | **1.18 (1.10 to 1.27)** | 1.14 (1.03 to 1.26) |
| Services per patient-day | 1.30 (1.19 to 1.41) | **1.19 (1.09 to 1.31)** | 1.19 (1.06 to 1.33) |
| Patients | 0.82 (0.76 to 0.88) | **1.28 (1.16 to 1.40)** | 1.40 (1.26 to 1.57) |
| Patient-days per patient | 1.63 (1.51 to 1.76) | **1.30 (1.19 to 1.42)** | 1.49 (1.31 to 1.70) |
| Payment per patient | 1.37 (1.27 to 1.48) | **1.57 (1.42 to 1.73)** | 1.60 (1.40 to 1.82) |

- Four signs survive everything, including removal of providers whose payments fell by more than half: **low facility share, high payment per patient, more days per patient, and younger patients**.
- Visit share and payment concentration drop out once the others are known.
- The number of patients flips from 0.82 (0.76 to 0.88) alone to 1.28 (1.16 to 1.40) together. Fewer patients was a side effect of falling billing.

With patient conditions added (2019–2023 only, 551 provider-years):

| Patients with | Alone | Together |
|---|---:|---:|
| diabetes | 1.52 (1.37 to 1.70) | **1.35 (1.18 to 1.54)** |
| anxiety | 1.50 (1.33 to 1.70) | **1.30 (1.14 to 1.49)** |
| cancer | 0.67 (0.60 to 0.75) | **0.80 (0.71 to 0.90)** |
| arthritis | 1.47 (1.30 to 1.66) | **1.20 (1.08 to 1.35)** |
| COPD | 1.34 (1.20 to 1.50) | 1.08 (0.94 to 1.25) |

## What each group adds to the model

Forward model, unseen providers, 2017–2023. With every group: AUC 0.851, recall in the top 1% 23.5%.

| Group | AUC alone | Recall alone, top 1% | AUC without it | Loss when removed (95% interval) | Share of model output (SHAP), excluded providers |
|---|---:|---:|---:|---:|---:|
| Yearly and peer-relative change | 0.735 | 16.4% | 0.788 | **0.063 (0.051 to 0.076)** | 27% |
| Service mix | 0.725 | 5.9% | 0.844 | 0.007 (0.001 to 0.013) | 17% |
| Peer rank | 0.723 | 8.4% | 0.848 | 0.003 (−0.003 to 0.009) | 17% |
| Provider summary | 0.730 | 8.9% | 0.847 | 0.004 (−0.002 to 0.010) | 21% |
| Aggregated | 0.681 | 6.5% | 0.856 | −0.005 (−0.010 to 0.000) | 14% |
| Specialty and entity type | 0.680 | 2.4% | 0.844 | **0.007 (0.002 to 0.011)** | 4% |

- Every group ranks better than chance by itself, but most of the information is shared.
- Only the change features are hard to replace: without them, recall in the top 1% falls from 23.5% to 11.5%.
- The Aggregated group can be dropped. AUC is slightly higher without it (not significant after correction).

## Specialty and provider type

![By specialty](figures/specialty_rates.png)

Exclusion rates run from 11.50 per 10,000 provider-years in pain management to 0.37 among physical therapists. The average is 1.33. Individuals: 1.38. Organizations: 0.52.

## Stability over time

- 78 of 128 features point the same way in every year.
- 0 features changed significantly between 2014–2019 and 2020–2023 after correction. The patient conditions could not be tested, because they start in 2019.

## What this means for the models

- A model that uses yearly change should always be reported by time to exclusion. Its overall score is mostly late signal.
- For early warning, start from days per patient, payment per patient relative to peers, facility share, charge ratio, and patient age.
- Consider separate models for crime and license loss.
- This analysis covers the same years as the forward tests. Do not pick features from it and then report test results on those years as if they were unseen.

## Limits

- Only providers who were caught and excluded count as positive. The links may reflect who gets investigated.
- The numbers are totals per provider and year. They say nothing about single claims.
- Counts of 10 or fewer are withheld by CMS and were kept missing.
- Patient-condition shares are missing for 2% to 68% of provider-years, depending on the condition, mostly small providers. They cover five years.
- The two billing years before an exclusion can both be positive, so provider-years are not independent. The intervals account for this.

## Files

| File | What |
|---|---|
| [figures/](figures/) | The five figures, black and white |
| `e15_univariate.py`, `e15_analyze.py`, `e15_shapes.py`, `e15_match.py`, `e15_adjust.py`, `e15_model.py`, `e15_model_analyze.py` | Scripts, in `experiments/audit_2026-12/`. Result tables are not in the repository |
