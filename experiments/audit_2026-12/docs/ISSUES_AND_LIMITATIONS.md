# Issues and limitations

Last updated: 24 December 2026. "Checked" means tested on the data in the December 2026 audit.

## Fixed or explained in this audit

| # | Issue | Outcome |
|---|---|---|
| 1 | Replication used a January 2019 exclusion list | Checked. That cut-off gives 2,342–2,392 fraud rows; the paper has 3,954. A January 2021 cut-off with rounding gives 3,953. Use the January 2021 labels for the replication |
| 2 | LightGBM scored AUC 0.44–0.56 without rebalancing | Checked, cause found. At a 0.047% fraud rate the default leaf limit lets single leaves reach extreme values. `min_child_weight=1` or `max_delta_step=1` fixes it. It is a settings problem, not a finding about LightGBM |
| 3 | Earlier note: "providers excluded within a year are hardest to detect (AUC 0.58)" | Not supported on current labels. Exclusions one year ahead score 0.81, the best of any lead time. The old figure came from labels that included wrong name matches |
| 4 | Earlier statement: "14 of 17 models score 0.758–0.780" | Miscounted; it is 13 of 17 |
| 4a | "Peer-relative change" in E7 and E10 also contained the 13 peer-rank features | Checked, cause proven. By itself it gives +0.077, not +0.089. Corrected in the documents on 24 December, also on GitHub (commit 44d6105) |

## Open: affects how results are read

| # | Issue | Why it matters | Suggested action |
|---|---|---|---|
| 5 | Two labelling rules exist: Notebook 04 rounds the last exclusion year, the `v2` pipeline does not | About 50 rows differ on 2013–2019 | Use rounding everywhere (it is what the paper describes) |
| 6 | Minimum period of 0 years for rules (b)(4) and (b)(7) is an assumption | Label counts depend on it | Confirm with the advisor |
| 7 | (b)(4) is licence loss, not billing fraud, yet it is 47% of 2019–2023 fraud rows (1,243 of 2,652) | It is also the hardest group (AUC 0.735 against 0.832 for programme-related crime) | Report results by rule |
| 8 | Labels include billing up to 4 years *after* the exclusion date (3 rows in 2019–2023, 33 in 2013–2019) | These rows cannot be "future" fraud | Drop providers once excluded, as the prospective design does |
| 9 | Suppressed counts were filled with 0 in all earlier models | Conflicts with the project's own rule | See finding on missing values; keep them missing |
| 10 | No untouched holdout: settings were chosen on folds that also serve as test folds | Mild optimism in the model sweep | Treat sweep results as exploratory; confirm on the prospective design |
| 11 | Reported ± values were SDs over 5 folds | Not confidence intervals, and folds share training data | Use the provider-clustered intervals from E1 and E4 |
| 12 | Fraud rate by year is not comparable (follow-up differs) | An apparent decline after 2019 | Equal follow-up windows only |
| 13 | `Tot_Benes_sum` adds patients across services, so one patient can be counted many times | Feature is a volume measure, not a patient count | Describe it that way |

## Limits that cannot be fixed with these data

- LEIE covers only providers who were caught, excluded and listed with an NPI. About 90% of LEIE rows have no NPI.
- CMS removes provider-service lines with 10 or fewer patients, so small-volume behaviour is invisible.
- Gender and the 2013–2016 chronic-condition columns used by the paper are no longer published by CMS.
- CMS releases billing data well after the billing year. The prospective design assumes data are available at year end, so real-world lead time is shorter than shown.
- Virtual care is measured only through codes that are virtual by definition. Ordinary visits delivered by video carry a modifier that is not in the public file, so telehealth is undercounted.
- Results by specialty rest on few cases: only internal medicine and family practice have more than 100 positives in seven years.
- The feature analysis shows associations. They reflect who gets caught as well as who breaks the rules.
- Our drop in performance after 2019 is not seen in two other public forward-in-time projects (see `LITERATURE.md`). Treat it as specific to this design until explained.
- Scores are not probabilities. In the top 0.1% the full model predicts about three times too many exclusions.
- Only 80–142 newly excluded providers per test year. Differences between single years or periods are therefore imprecise.

## Not covered by this audit

- Part D and combined B + D notebooks were read at results level only; the code was not re-verified.
- Deep learning runs were not repeated. Their saved scores were re-analysed.
- LinearSVC without rebalancing and with class weights never finished and is not reported.
- The NPPES crosswalk was not re-examined (it is not used in current labels).
