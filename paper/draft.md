# Predicting Medicare exclusions forward in time: a replication and population-scale evaluation across COVID-19

Prathyusha Majety

Working draft, 24 December 2026. Not peer reviewed.

## Abstract

Studies of Medicare provider fraud often report high accuracy under cross-validation. We ask how much of it survives a test that resembles real use. We first replicate Johnson and Khoshgoftaar (2023) on Medicare Part B for 2013–2019. After matching their label counts to within one row (3,953 against 3,954), their Summary by Provider result replicates (AUC 0.809 against 0.831). Their Aggregated result does not (0.762 against 0.939), and none of the explanations we tested closes the gap. We then score about 1.1 million providers a year for 2017–2023, using only exclusions known at the time and only providers not seen in training. A baseline model reaches AUC 0.758 (95% interval 0.740–0.778) for exclusion within 24 months. On the same 2019–2023 cases, standard cross-validation gives 0.807 and the forward test 0.755. Adding year-over-year billing change raises AUC to 0.834 and doubles recall in the top 1% of providers from 10.6% to 22.6%. Most of this gain is not early warning: 55% of providers excluded within 12 months had already lost more than half of their payments. Performance is lower after 2019 and does not recover by 2023, but we cannot attribute this to COVID-19. Even the best model finds about one later-excluded provider per 400 flagged. Such scores may help to prioritise reviews. They cannot support action against a provider.

## 1. Introduction

Medicare publishes yearly billing summaries for every Part B provider. The Office of Inspector General (OIG) publishes the List of Excluded Individuals and Entities (LEIE). Linking the two gives a public benchmark for provider risk models, and a line of work has used it [1–4].

Three features of these data make evaluation difficult:

1. **Labels arrive late.** A provider may be excluded years after the billing in question. At the time of scoring, most future exclusions are unknown.
2. **Providers repeat.** The same provider appears in many years, so random row splits place the same provider in training and test data.
3. **Positives are very rare.** About 1 in 10,000 providers is excluded in the 24 months after a given billing year.

Cross-validation that ignores the first point answers a different question from the one an agency faces, which is whom to review now, given what is known now.

This paper makes four contributions:

- A replication of a recent benchmark with matched labels, including where it fails.
- A full-population evaluation that is forward in time, separates providers, uses only labels known at the time, and gives every test year the same follow-up.
- Evidence that the strongest added signal, year-over-year billing change, mainly reflects billing that has already collapsed.
- A comparison of performance before, during and after the main COVID-19 years.

We use "later excluded" rather than "fraudulent". A provider not on the LEIE is not thereby legitimate.

## 2. Related work

**Medicare fraud benchmarks.** Bauder and Khoshgoftaar [2] mapped LEIE labels to Part B data and compared class distributions, with a best AUC of 0.873. Herland et al. [3] studied class rarity on Medicare data and compared a hold-out set with cross-validation. Johnson and Khoshgoftaar [1] showed that data preparation matters: enriching aggregated billing features with provider summaries gave AUC 0.954 for XGBoost, using folds grouped by provider.

**Time.** Leevy et al. [4] trained on different groupings of 2013–2015 and tested on 2016 for Part D, equipment and combined data. The largest training set was not among the best choices, which suggested that older data may be outdated. Simpson et al. [5] trained on exclusion cohorts up to 2018 and tested on 2019, using 472 excluded physicians and matched controls. They note that matching does not reflect the population rate and is likely to inflate predictions. Three public projects from late 2026, none peer reviewed, also test forward in time on Part B with exclusion labels [15–17]. They report AUC of 0.74 to 0.84. In these tests, earlier years of a scored provider can be in the training data.

**Leakage and realistic evaluation.** Kapoor and Narayanan [6] found leakage across 17 fields, sometimes with wildly optimistic conclusions. A recent preprint by Hasan [7] applies leakage controls to 2019 Part B data with later exclusions as labels and reports AUC of 0.749–0.778. It uses one billing year, sampled controls and random folds.

Our design combines a matched-label replication, a forward split with unseen providers, equal follow-up, and billing change split by time to exclusion.

## 3. Data and labels

### 3.1 Billing data

We use the CMS Medicare Physician and Other Practitioners files, "by Provider and Service" and "by Provider", for 2013–2023 [8]. Each row summarises a provider's year, not individual claims. CMS withholds service lines with 10 or fewer patients.

| Data set | Years | Rows | Unit | Use |
|---|---|---|---|---|
| Replication | 2013–2019 | 8,671,719 | Provider, year, specialty, place of service | Section 5.1 |
| Model comparison | 2019–2023 | 5,626,423 | Provider-year (1,493,778 providers) | Section 5.2 |
| Forward panel | 2013–2023 | 0.91–1.18 million a year | Provider-year | Sections 5.3–5.6 |

Features follow Johnson and Khoshgoftaar [1]:

- **Aggregated (30):** minimum, maximum, median, mean, sum and standard deviation of five service-level measures.
- **Summary by Provider (31):** yearly totals, drug and medical subtotals, patient age, sex and dual-eligibility counts, and mean risk score.
- **Categorical:** provider specialty, with place of service (replication) or entity type (other analyses).

In the replication, rows are also split by place of service. The text of [1] does not list this, but it reports 8,669,497 rows. That is within 0.03% of our count with the split. Without it we get only 7,004,514 rows.

The model comparison adds 25 chronic-condition percentages, giving 86 numeric features. The forward panel leaves these out because they are not available in the same form for all years.

### 3.2 Exclusion labels

We keep seven LEIE exclusion rules: 1128(a)(1), (a)(2), (a)(3), (b)(4), (b)(7), (c)(3)(G)(i) and (c)(3)(G)(ii) [9]. The LEIE lists only current exclusions, so we combine archived lists, monthly supplements and current lists to recover providers who were later reinstated. We match on National Provider Identifier (NPI) only.

Two label definitions are used:

| Label | Definition | Used in |
|---|---|---|
| Benchmark | Billing year earlier than the last year of exclusion, following [1] | Sections 5.1–5.2 |
| Forward | First exclusion falls within 24 months after 31 December of the billing year; 36 months as a check | Sections 5.3–5.6 |

For the forward label, providers already excluded by the end of the billing year are removed.

## 4. Methods

### 4.1 Replication

We follow the published protocol: five folds grouped by provider and repeated six times, XGBoost [10] with depth 4 and Random Forest with depth 16. We rebuilt the label counts at list cut-offs six months apart and compared them with the published counts. We then tested four possible explanations for any remaining gap: label cut-off, tree depth, ordinary row-level folds, and billing year as a feature.

### 4.2 Model comparison

Seventeen models were compared on 2019–2023 with provider-grouped folds: gradient boosting, tree ensembles, linear models, support vector machines, neural networks including FT-Transformer [11] and TabM [12], and Isolation Forest. Settings were selected on validation folds that also serve as test folds in other rotations, so these results are exploratory.

### 4.3 Forward evaluation

For each billing year *t* from 2017 to 2023:

1. Train on billing years *t*−4 to *t*−2, whose 24-month windows close by the end of *t*.
2. Split providers into five folds. Score each provider with a model that never saw that provider in any year.
3. Test on year *t* against exclusions in the following 24 months.

A second variant, "all known labels", trains on the same years but counts every exclusion known by the end of *t*. The model is XGBoost with 200 trees, depth 4 and learning rate 0.05, fixed before the forward tests. It was chosen in the 2019–2023 comparison, so slight optimism for those years is possible. Withheld values are kept missing.

Four feature sets are added to the base features:

| Set | Content |
|---|---|
| Service mix | Facility share, payment concentration, visit level, virtual-care and COVID-related service shares, drug share, charge-to-allowed ratio |
| Peer rank | Percentile within the same specialty and year for 13 key measures |
| Yearly change | Change in log payments, services, patients, codes, and three ratios from the previous year |
| Peer-relative change | Yearly change minus the median change for the same specialty and year |

### 4.4 Stress tests

The forward tests led us to add follow-up tests that were not planned in advance:

- Withhold the latest year's change.
- Hide all decreases from the model.
- Split results by months from year end to exclusion.
- Train on equal-sized sets from the same year, two years earlier and four years earlier.

### 4.5 Metrics and uncertainty

We report AUC within billing year, precision–recall AUC (PR-AUC), precision in the top 1,000, and recall in the top 1% of providers. PR-AUC is informative when positives are rare [13]. Intervals are 95% percentile intervals from resampling excluded providers. They reflect test sampling, not variation from retraining. Differences between models use paired resampling, with Holm correction in Section 5.2.

## 5. Results

### 5.1 Replication

**Labels.** The published counts match a list that runs to about the start of 2021, not 2019.

| List cut-off | Providers listed | Positive rows, 2013–2019 |
|---|---|---|
| January 2019 | 4,304 | 2,392 |
| January 2020 | 4,673 | 3,138 |
| January 2021 | 5,090 | 3,953 |
| January 2023 | 5,886 | 6,103 |
| Published [1] | 5,046 | 3,954 |

This is agreement on counts. It does not show which lists the authors used.

**Performance.** Each cell is the mean of 30 runs.

| Data | Model | Ours | Published [1] | Difference |
|---|---|---|---|---|
| Summary by Provider | XGBoost | 0.809 | 0.831 | −0.022 |
| | Random Forest | 0.807 | 0.794 | +0.013 |
| Aggregated | XGBoost | 0.762 | 0.939 | −0.177 |
| | Random Forest | 0.747 | 0.825 | −0.078 |
| Aggregated-Enriched | XGBoost | 0.805 | 0.954 | −0.149 |
| | Random Forest | 0.803 | 0.872 | −0.069 |

![Replication against published AUC](figures/fig1_replication.png)

*Figure 1. AUC in this study (bars) and as published (markers).*

Summary by Provider replicates to within about 0.02 with both models. Data sets that include the Aggregated features do not. The tested explanations do not account for the gap:

| Explanation tested, Aggregated-Enriched data | AUC |
|---|---|
| Matched labels, grouped folds, depth 4 | 0.805 |
| Earlier label cut-off (January 2019) | 0.803 |
| Billing year added as a feature | 0.837 |
| Ordinary folds, depth 4 | 0.879 |
| Ordinary folds, depth 32 | 0.914 |
| Published [1], grouped folds, depth 4 | 0.954 |

![AUC by fold type and depth](figures/fig2_folds_depth.png)

*Figure 2. Letting the same provider appear in training and test data raises AUC, more so with deeper trees, but not to the published value.*

CMS no longer publishes provider gender or the older chronic-condition columns, so an exact rebuild is not possible.

### 5.2 Model comparison

XGBoost has the highest AUC, 0.780 (0.765–0.796). Eight models cannot be separated from it after correction: LightGBM, Extra Trees, CatBoost, FT-Transformer, Rotation Forest, TabM, Balanced Random Forest and a support vector machine with a radial kernel. The other eight are lower.

| Model | AUC | Difference from XGBoost | AUC within specialty | Recall in top 1% |
|---|---|---|---|---|
| XGBoost | 0.780 | | 0.708 | 0.150 |
| LightGBM | 0.778 | −0.002 (−0.008, 0.004) | 0.704 | 0.141 |
| CatBoost | 0.775 | −0.006 (−0.012, 0.000) | 0.706 | 0.142 |
| FT-Transformer | 0.772 | −0.009 (−0.017, 0.000) | 0.685 | 0.144 |
| Random Forest | 0.763 | −0.017 (−0.027, −0.007) | 0.706 | 0.130 |
| Logistic regression | 0.761 | −0.020 (−0.031, −0.008) | 0.667 | 0.121 |

- **Specialty carries much of the signal.** XGBoost falls from 0.780 to 0.708 when providers are compared only within their specialty.
- **Exclusion rule matters.** AUC is 0.832 for programme-related crime, (a)(1), and 0.735 for licence loss, (b)(4). Licence loss makes up 47% of positive rows.
- **Default settings can mislead.** LightGBM [14] without rebalancing scored 0.560. Requiring a minimum child weight of 1 raised it to 0.773. At this level of imbalance the default allowed extreme leaf values.

### 5.3 Forward evaluation

The seven test years contain 801 positive provider-years from 593 providers.

| Setup, base features | AUC (95% interval) |
|---|---|
| Specialty rate only | 0.695 (0.674–0.716) |
| XGBoost, 24-month labels | 0.758 (0.740–0.778) |
| XGBoost, all known labels | 0.771 (0.753–0.790) |

![Forward AUC by billing year](figures/fig3_prospective_by_year.png)

*Figure 3. Forward AUC by billing year, against a baseline that knows only the provider's specialty.*

For the 537 positives from 2019–2023, standard cross-validation gives 0.807. The forward design gives 0.755, lower by 0.053 (0.032–0.073) with 24-month labels and by 0.039 (0.019–0.059) with all known labels. Part of this gap comes from fewer training positives and 25 fewer features, not from time alone.

We found no measurable loss from older training data. With equal-sized training sets, a model trained two years earlier matched one trained on the same year (+0.012; −0.009 to 0.034). A model trained four years earlier matched one trained two years earlier (−0.008; −0.029 to 0.013).

### 5.4 Added features

| Added to base | AUC gain (95% interval) | Recall in top 1% | Median PR-AUC | Precision in top 1,000 |
|---|---|---|---|---|
| Nothing (base) | AUC 0.758 | 10.6% | 0.0007 | 0.20% |
| Service mix | +0.024 (0.013–0.036) | 11.7% | 0.0008 | 0.31% |
| Peer rank | +0.020 (0.008–0.031) | 10.4% | 0.0007 | 0.36% |
| Yearly change | +0.075 (0.061–0.091) | 22.6% | 0.0017 | 0.77% |
| Peer-relative change | +0.077 (0.062–0.093) | 22.1% | n/a | n/a |
| Mix, rank and yearly change | +0.092 (0.076–0.109) | 23.7% | 0.0021 | 0.77% |

AUC and recall come from the provider-separated models. PR-AUC and precision come from one model per year that scores all providers, as an agency would, and were not run for peer-relative change. A random ranking would score about 0.0001 on both. Peer-relative change is no better than plain yearly change (+0.002; −0.003 to 0.007).

These two metrics are unstable with 80–142 positives a year. We report the median PR-AUC because in 2021 the base model placed two excluded providers at the very top, which alone lifted that year's PR-AUC to 0.0177. For yearly change, 2017 supplies 23 of the 54 hits in the seven top-1,000 lists.

Filling withheld values with zero instead of leaving them missing changed AUC by −0.002 (−0.008 to 0.003).

### 5.5 Is billing change an early warning?

Mostly not.

| Months from year end to exclusion | Payments fell by more than half | AUC gain from yearly change |
|---|---|---|
| 1–12 | 55% | +0.105 (0.072–0.138) |
| 13–24 | 33% | +0.063 (0.044–0.083) |
| 25–36 | 19% | +0.025 (0.011–0.040) |
| Not listed | 7% | |

The AUC gains use the 36-month window.

![Billing change by time to exclusion](figures/fig4_change_by_lead.png)

*Figure 4. Left: share of providers whose payments fell by more than half. Right: AUC with and without yearly change.*

- Withholding the latest year's change reduces the gain to +0.012 (0.002–0.021). Recall in the top 1% no longer clearly improves.
- Hiding decreases leaves about half of the AUC gain, +0.040 (0.028–0.053), but only about a fifth of the recall gain.
- Some earlier signal remains. For exclusions 25–36 months ahead, peer-relative change adds +0.027 (0.013–0.042).

One reading is that billing collapses once a case is under way, through arrest, payment suspension or the provider winding down. Exclusion dates alone cannot confirm this.

### 5.6 Before, during and after COVID-19

The median provider's payments fell by 14% in 2020 and rose by 13% in 2021. In 2014–2019 they moved by less than 3% a year.

| Compared with 2017–2019, 24-month window | Base features | With yearly change |
|---|---|---|
| 2020–2021 | −0.033 (−0.081 to 0.015) | −0.060 (−0.101 to −0.021) |
| 2022–2023 | −0.043 (−0.085 to −0.001) | −0.053 (−0.090 to −0.017) |

Performance is lower after 2019 and does not recover in 2022–2023. The general fall in billing is not the cause: peer-relative change cancels it, yet a drop in 2020–2021 remains (−0.047; −0.087 to −0.008). With a 36-month window the differences are smaller, and most intervals include zero. These comparisons are exploratory. They do not show that COVID-19 caused the change. Two other forward projects [15,16] do not show such a drop, so it may depend on our labels and design.

## 6. Discussion

**Evaluation choices change the answer.** The same data give an AUC of 0.914 when providers leak between folds, 0.81 under grouped cross-validation, and about 0.76–0.77 when only past information is used. The last figure is closest to real use.

**A strong feature can be a late feature.** Billing change, raw or relative to peers, looks like the best addition by a wide margin. Splitting results by time to exclusion shows that much of it describes providers who have already largely stopped billing. Studies that report a single score for temporal features may overstate their preventive value.

**What the scores can support.** Of about 1.1 million providers a year, about 114 are excluded in the next 24 months. The full feature set places about 24% of them in the top 1%. That list has about 11,000 names and about 27 later-excluded providers, or about 1 in 400. This could help to order a review queue alongside other evidence. It is far too weak for any decision about an individual provider.

## 7. Limitations

- **Incomplete labels.** The LEIE covers only providers who were caught, excluded and listed with an NPI. Some high-scoring "negatives" may be undetected cases.
- **Exclusion is not fraud.** Licence loss is a large share of the labels and need not involve billing.
- **Aggregated data.** Nothing here identifies individual claims, and low-volume services are withheld.
- **Release delay.** CMS publishes billing data well after the billing year. We assume data are available at year end, so real lead times are shorter.
- **Telehealth is undercounted.** Only services that are virtual by code can be identified.
- **Small numbers.** Single years and periods have wide intervals, and many contrasts were examined.
- **Part B only.** Prescribing and equipment data are not included.

## 8. Conclusion

With labels matched, one of the two main feature sets in a recent Medicare benchmark replicates and the other does not. When models use only past information on unseen providers, AUC is about 0.76–0.77. Billing change improves this substantially, but mostly by detecting providers whose billing has already collapsed. Provider risk models should be reported forward in time, with equal follow-up, and by time to exclusion.

## Data and code

CMS billing files [8] and the LEIE [9] are public. Code for the replication on matched labels and the forward evaluation is in `experiments/audit_2026-12`. Scores for individual providers are not released.

## References

1. Johnson JM, Khoshgoftaar TM. Data-centric AI for healthcare fraud detection. *SN Computer Science*. 2023;4(4):389. https://doi.org/10.1007/s42979-023-01809-x
2. Bauder RA, Khoshgoftaar TM. The effects of varying class distribution on learner behavior for Medicare fraud detection with imbalanced big data. *Health Information Science and Systems*. 2018;6(1):9. https://doi.org/10.1007/s13755-018-0051-3
3. Herland M, Bauder RA, Khoshgoftaar TM. The effects of class rarity on the evaluation of supervised healthcare fraud detection models. *Journal of Big Data*. 2019;6(1):21. https://doi.org/10.1186/s40537-019-0181-8
4. Leevy JL, Khoshgoftaar TM, Bauder RA, Seliya N. Investigating the relationship between time and predictive model maintenance. *Journal of Big Data*. 2020;7(1):36. https://doi.org/10.1186/s40537-020-00312-x
5. Simpson SS, Agarwal R, Gao G. Using physician behavioral big data for high precision fraud prediction and detection. Summary report, document 306161, award 2019-R2-CX-0016. National Criminal Justice Reference Service; 2023. https://www.ojp.gov/pdffiles1/nij/grants/306161.pdf
6. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*. 2023;4(9):100804. https://doi.org/10.1016/j.patter.2023.100804
7. Hasan AM. Stacking does not outperform simpler models for provider level healthcare fraud detection under leakage controlled evaluation. Preprint, Research Square; 2026. https://doi.org/10.21203/rs.3.rs-11847729/v1
8. Centers for Medicare & Medicaid Services. Medicare Physician & Other Practitioners, by Provider and Service, and by Provider. https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners
9. Office of Inspector General, U.S. Department of Health and Human Services. Background information and exclusion authorities. https://oig.hhs.gov/exclusions/authorities.asp
10. Chen T, Guestrin C. XGBoost: a scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. 2016:785–794. https://doi.org/10.1145/2939672.2939785
11. Gorishniy Y, Rubachev I, Khrulkov V, Babenko A. Revisiting deep learning models for tabular data. arXiv:2106.11959; 2021. https://arxiv.org/abs/2106.11959
12. Gorishniy Y, Kotelnikov A, Babenko A. TabM: advancing tabular deep learning with parameter-efficient ensembling. arXiv:2410.24210; 2024. https://arxiv.org/abs/2410.24210
13. Saito T, Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*. 2015;10(3):e0118432. https://doi.org/10.1371/journal.pone.0118432
14. Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*. 2017;30. https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html
15. Guettler B. argus. GitHub repository; 2026. https://github.com/benyahuta/argus
16. Ullah Z, Khan W. Do sequence and attention deep learning models help detect confirmed Medicare provider fraud? A leakage-controlled benchmark on exclusion-list labels. Manuscript, code and results. GitHub repository; 2026. https://github.com/ziaongit/leie-dl-fraud-benchmark
17. fraud-detection. GitHub repository of user chingkheinganba231005; 2026. https://github.com/chingkheinganba231005/fraud-detection
