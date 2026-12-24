# Literature note

Last updated: 24 December 2026. Purpose: find earlier work that tests Medicare exclusion prediction forward in time, before making any claim of novelty.

**Answer: do not claim to be first.** Forward-in-time testing with LEIE labels already exists in at least three public projects from October and November 2026 and, on a matched sample, in a 2023 federal report. What this project adds is narrower (see the last section).

## How the search was done

Web search, Crossref, Europe PMC, DOAJ, arXiv and GitHub. Terms combined Medicare, LEIE, exclusion, fraud, forward, temporal, prospective, lead time, early warning, false positives, specialty and billing change. This was a structured search, not a systematic review: one searcher, no protocol, no citation chasing. The Springer site was offline all day, so three Journal of Big Data papers were checked by abstract only.

## Forward-in-time work with exclusion labels

| Work | Status | Design | Main result | Read |
|---|---|---|---|---|
| [argus](https://github.com/benyahuta/argus) (Guettler, Oct 2026) | Code and report, not peer reviewed | Part B + Part D; year Y predicts exclusion in Y+1 to Y+3; retrained for test years 2019–2022; every provider scored | AUC 0.818–0.825 each year; 17% of positives in the top 1% (2021); fairness audit | Report, model card, parts of the code |
| [leie-dl-fraud-benchmark](https://github.com/ziaongit/leie-dl-fraud-benchmark) (Ullah and Khan, Nov 2026) | Code for a manuscript, not peer reviewed | Part B and, separately, Part D; retrained yearly for 2016–2022 on exclusions known at the time; crime and kickback rules only; also tested on 32 state lists | Part B AUC 0.74–0.84 by year and model; logistic regression as good as boosted trees; AUC unchanged when positives are limited to 2–3 years ahead. **Adding the three previous years of billing raised LightGBM from 0.831 to 0.858** (cross-validation only) | README, result files, parts of the code |
| [fraud-detection](https://github.com/chingkheinganba231005/fraud-detection) (Nov 2026) | Code, not peer reviewed | Part B + Part D; train 2014–2017, test 2022 against 2023–2024 exclusions | AUC 0.783 (0.734–0.830), 84 positives; adds a synthetic stress test | README |
| [Hasan, 2026](https://www.researchsquare.com/article/rs-11847729/v1) | Preprint | 2019 Part B, later exclusions, sampled controls, random folds | AUC 0.749–0.778 | Earlier in this project |
| [Simpson et al., 2023](https://www.ojp.gov/pdffiles1/nij/grants/306161.pdf) | Federal grant report | 472 excluded physicians with matched controls; train on cohorts to 2018, test on 2019 | Accuracy 89% one year ahead, 77% five years ahead; authors say matching inflates it | Full |
| [Leevy et al., 2020](https://doi.org/10.1186/s40537-020-00312-x) | Journal | Train on 2013–2015, test on 2016; Part D, equipment, combined | The largest training set was not among the best | Earlier in this project |

## Who gets excluded, and how they bill

| Work | What it shows | Read |
|---|---|---|
| [Chen, Blumenthal and Jena, 2018](https://doi.org/10.1001/jamanetworkopen.2018.5805) | 2,222 physicians excluded 2007–2017 (0.29%). More often male, older, and in family medicine, psychiatry, internal medicine, anesthesiology, surgery and obstetrics | Full |
| [Nicholas et al., 2019](https://doi.org/10.1377/hlthaff.2018.05149) | Patients of 1,364 later-excluded providers were more often non-white, on Medicaid, and disabled and under 65 | Abstract |
| [Nicholas et al., 2020](https://doi.org/10.1001/jamainternmed.2019.4771) | Compared the outcomes of 8,204 patients treated by later-excluded providers with those of other patients | Abstract, in part |
| [OIG report OEI-04-99-00590, 2000](https://oig.hhs.gov/documents/evaluation/2133/OEI-04-99-00590-Complete%20Report.pdf) | Only 1 of 1,107 providers who opted out of Medicare in 1998–1999 was later excluded. So formal opting out is unlikely to explain the billing collapse we see | Yes |
| [O'Malley et al., 2023](https://doi.org/10.1016/j.socscimed.2023.115927) | Shared patients spread high home health billing between agencies | Abstract |

These agree with our feature results: younger patients, more Medicaid patients (for crime-related exclusions), and more exclusions in psychiatry, family medicine and internal medicine. The high rate we find in pain management is not reported by Chen et al.

## Methods and other related work

| Work | Relevance | Read |
|---|---|---|
| [Shekhar, Leder-Luis and Akoglu, 2026](https://doi.org/10.1002/pam.70078) | Hospital claims without labels; the top 50 hospitals held 21 named by the Justice Department, 4.9 times the average rate. Warns that enforcement labels are partial and not random | Journal version |
| [Hancock et al., 2023](https://doi.org/10.1186/s40537-023-00821-5) | Feature selection cut Medicare features by about 87.5% without loss | Abstract |
| [Hancock et al., 2024](https://doi.org/10.1186/s40537-023-00869-3) | Data reduction for imbalanced Medicare data | Title and record only |
| [Johnson and Khoshgoftaar, 2019](https://doi.org/10.1186/s40537-019-0225-0) | Neural networks on Medicare; sampling helps | Abstract |
| [Bekker and Davis, 2020](https://doi.org/10.1007/s10994-020-05877-5) | Survey of learning when negatives are unlabeled, which is the case here | Record only |
| [Mayaki and Riveill, 2022](https://arxiv.org/abs/2203.05842) | Neural network on hospital claims, split by provider | Abstract and design section |

## One result that does not match ours

We find lower performance after 2019. The other forward projects do not. argus is flat for 2019–2022 (0.818, 0.825, 0.825, 0.821), and in Ullah and Khan AUC rises for most models. Their labels leave out license loss (Ullah and Khan) or cover more rules (argus), and their training sets grow each year. So the drop we see may depend on our labels and design. It should be reported as a finding of this study only.

## What this project can still claim to add

Stated carefully, and only as "we did not find another study that combines these":

1. A replication with matched label counts that shows where the published result fails.
2. Forward testing on every provider **and** with no provider in both training and test data.
3. Billing change split by time to exclusion, showing that most of its value comes from billing that has already collapsed. Ullah and Khan also found that billing history helps, but did not test this.
4. Equal follow-up before, during and after COVID-19.
5. The association of every feature with exclusion, by specialty, exclusion type and time to exclusion.

## Still to do

- Read the three Journal of Big Data papers in full when the Springer site is back.
- Check the three GitHub projects again before submission, as at least one has a manuscript in preparation.
