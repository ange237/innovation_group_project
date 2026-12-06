# Step 4 · Future score: method notes (for the technical appendix)

Team 09 · EV charging systems · client: Toyota. Code: `src/05_future_score.py`, `src/future_indicators.py`,
settings in `config/future_score.yaml`, tests in `tests/test_future_score.py`.
Follows Prof. Ascione's `tutorial_5/50_predicting_future_value.ipynb`.

## 0. Results (PATSTAT PROD, extracts of 3 Dec 2026) and reproducibility

**Choice, on the validation years 2013-2015** (methods learned on 2008-2012; `validation_metrics.csv`):
boosted trees 0.302 average precision, random forest 0.296, recipe 0.279, logistic regression 0.278, SVM 0.261,
best baseline 0.249, random 0.173. Boosted trees are chosen, and beat the recipe, so the model is used.

**Test, on 2016-2019, measured once after the choice** (methods learned on 2008-2015; `backtest_metrics.csv`):

| Method (test years 2016-2019) | Average precision | ROC AUC | Lift over random |
|---|---|---|---|
| **Boosted trees (chosen on validation)** | **0.285** | 0.648 | 1.66 |
| Random forest | 0.274 | 0.633 | 1.60 |
| Logistic regression | 0.272 | 0.632 | 1.59 |
| Recipe (weights learned on the earlier years) | 0.271 | 0.633 | 1.58 |
| SVM | 0.270 | 0.641 | 1.57 |
| Baseline: countries at first publication | 0.232 | 0.567 | 1.35 |
| Baseline: originality alone | 0.214 | 0.582 | 1.25 |
| Random ranking (base rate) | 0.172 | 0.500 | 1.00 |
| Baseline: winner rate of the first office | 0.171 | 0.502 | 1.00 |

- **Inside each first patent office** (`metrics_by_first_office.csv`): ROC AUC 0.62 (CN, 9,922 test families),
  0.62 (US), 0.61 (JP), 0.69 (EP), 0.74 (KR), 0.75 (DE). The model ranks families within every office, not only
  between offices; the office alone predicts nothing (AUC 0.50), as the year-and-office rule intends (section 3).
- Out-of-time check on 2020 (never seen by the final model): average precision 0.288 against a base rate of 0.184.
- Most useful signals (drop in average precision without them): prior patents cited, countries at first
  publication, technologies covered (subclasses), inventors. The two EV-specific signals (hot and young subfields)
  did not help.
- Firm aggregation: `mean`, declared in advance (section 6). Check on 2016-2019: Spearman 0.28 with the number of
  families and 0.45 with the real share of winners; `top3` follows size (0.47) and does not predict real success
  (-0.04).
- Fairness check: same-year rule vs year-and-office rule, firm rankings agree at 0.92; Nissan and Panasonic move
  from Leader to Challenger, NIO from Challenger to Leader and Bozhon from Niche player to Visionary.
- **Reproducibility.** PATSTAT returns rows in no fixed order, and tree models depend on row order and on
  differences in the 16th decimal (sums done in another order). The families are therefore sorted by id and the
  model inputs rounded to 10 decimals: a shuffled extract gives identical scores (`tests/test_future_score.py`,
  end-to-end test).

## 1. The question
Step 3 measured how strong each firm is today (ability to execute). Step 4 asks how promising its **newest**
filings are (completeness of vision). For recent filings, the usual value signals (citations, grants) do not
exist yet, so we use signals that are known **on the day a family is first published**, and we check on past
years that those signals really announced success.

## 2. Unit, firms, years
- Unit: the DOCDB patent family (patent perspective, tutorial 50 section 4). Firm scores come at the end (section 7).
- Firms: the 28 firms of the Step 2 screen (`outputs/step3/present_score.csv`), same harmonised names as Step 0,
  including the three without a present score. Toyota is scored and shown as a reference (marked as the client),
  never as a target.
- Years, by priority year (split by **time**, never at random):

| Group | Years | Use |
|---|---|---|
| history | 2000-2007 | only to know which technology combinations and subfields already existed |
| train | 2008-2015 | models learn; recipe weights are learned |
| validation (last train years) | 2013-2015 | methods learned on 2008-2012 are compared here: the model is **chosen** here |
| test | 2016-2019 | the chosen method, the others and the baselines are measured once, on families never seen |
| newest | 2020-2022 | the filings we score (2022 = last complete year of our PATSTAT edition) |

## 3. What a "winner" is (the target)
Forward citations from other families within **3 years of the priority year**, the citing family dated by its
first publication (TLS228 + TLS201), self-citations dropped. A family is a winner if it is **strictly above the
80th percentile of its comparison group** and has at least one citation (tutorial 50, 6.3).

**Comparison group (official): same priority year AND same first patent office** (office of the family's earliest
application; CN, US, JP, KR, DE, EP, WO kept apart, the rest grouped as "other"). The tutorial compares within the
same year only. With the same-year rule, US-first families of 2008-2019 were winners 37% of the time and
German-first only 6% (China 20%; `fairness/winners_by_first_office.csv`): offices differ in citing habits (e.g. US
applicants must disclose known prior art). A model would then learn "file in the US first" instead of quality, and
the firm score would reward filing strategy. Comparing within year and office removes this (16-19% winners in every
office). This choice is about a fair target, not about which method scores better; the same-year rule is kept as
the robustness check (section 6b).

Citations are complete up to 2023 (Step 3 check), so 2008-2019 (train and test) and also 2020 have a full 3-year
window. 3 years (not 5) keeps 2016-2019 testable; it is the same horizon as the Step 3 influence indicator.

## 4. The signals (all known at first publication)
| Signal | How | Source |
|---|---|---|
| inventors, co-applicants, academic applicant | counted per application; the largest application of the family at first publication (the same person has a different id at each office, so we do not add them up) | TLS207, TLS206 (psn_sector contains UNIVERSITY or GOV NON-PROFIT) |
| countries at first publication, PCT filing | offices where the family was filed **by the day it was first published** (WO not counted as a country); WO filed by then | TLS201 dates |
| prior patents cited, scientific/non-patent documents cited | distinct references of the applications filed by first publication; examination (EXA) and opposition (OPP) citations dropped because they come years later | TLS211, TLS212 |
| originality | 1 - Σ s², s = share of CPC subclasses of the cited patents (each cited patent split equally over its subclasses); missing with fewer than 2 cited patents (read as 0 by the models, as in the tutorial) | TLS212 → TLS211 → TLS224 |
| new technology combination; ... of distant fields | the family carries a pair of CPC main groups never seen together in the sector before its priority year; "distant" = different CPC sections. Indexing codes (main group ≥ 2000) excluded | TLS224 |
| technologies covered | distinct CPC main groups and subclasses (indexing codes excluded) | TLS224 |
| in fast-growing subfields (**added for EV charging**) | share of the family's Step 2 subfields (CPC codes under B60L53/ and B60L55/) that, in the 3 years **before** its priority year, grew faster than the whole sector compared with the 3 years before those (≥ 10 families in the earlier period, the Step 2 rule) | TLS224 |
| in a young subfield (**added**) | one of its subfields first appeared in the sector at most 3 years before | TLS224 |

The last two answer the kickoff's "early filing in hot subfields" and reuse the Step 2 subfield definition, but
use only past years for each family, so there is no leakage. Text novelty with a language model (tutorial 4.6)
was not used: on TIP's CPU it would take hours for our ~54,000 families.

Departures from the tutorial: the tutorial uses EP publications only; our sector is mostly filed outside Europe
(China first), so we use all offices, restricted to applications filed by the family's first publication. The
people counts take the largest application instead of adding ids across offices.

## 5. Two ways to score, tested on the past
1. **Recipe** (tutorial section 5): each signal divided by its average (1 = average family), then a weighted sum.
   Weights are **learned from the past**: the mean absolute SHAP value of each signal in a logistic regression
   (tutorial 5.3 and 6.7). For a linear model SHAP is exact: SHAP = coefficient × (standardised value - its mean)
   (Lundberg & Lee, 2017). Signals whose coefficient is negative (more of it = less chance to win) get weight 0,
   because a recipe adds up good signs. Weights for the backtest come from 2008-2015 only.
2. **Models** (tutorial 6.5): logistic regression, SVM (RBF, calibrated, learns on at most 15,000 random
   families for speed), random forest, boosted trees (XGBoost if installed, otherwise scikit-learn's
   histogram boosting, the tutorial's fallback). Rare winners: class weights "balanced".

**Metric chosen first** (tutorial 6.6): average precision, because winners are rare (about 1 in 5 or fewer);
accuracy would reward "always no". Also reported: ROC AUC, lift over a random pick, precision and recall in the
top 10%. **Baselines**: countries at first publication alone, originality alone, the winner rate of the family's
first office in the training years, random ranking.

**Choosing, then testing.** The methods first learn on 2008-2012 and are compared on the **validation years
2013-2015**: the best model, and model or recipe, are chosen there (`choose: auto`). They then learn on all train
years 2008-2015 and are measured **once** on 2016-2019. Nothing is chosen on the test years, so their scores are an
honest estimate. The chosen method is finally refit on 2008-2019 and applied to 2020-2022.
**Office check:** the test is also run inside each first office (`metrics_by_first_office.csv`), to show that the
method does not merely tell offices apart.
**Last check:** 2020 families already have their full 3-year window, so the final model's average precision on
them is a truly out-of-time check (it never saw 2020).

## 6. From families to firms
Full counting (a co-owned family counts for each owner). A firm with no 2020-2022 family gets 0; firms with fewer
than 3 are flagged. Scale: 100 = average of the 28 firms.

**Aggregation: the mean predicted chance of the firm's 2020-2022 families, declared before testing.** Tutorial 50
(section 7) asks to choose the aggregation that fits the client and to say why. Toyota looks for partners or
targets whose new inventions are good on average; the present score already rewards size (volume), so the future
score must not reward it a second time. `top3` and `max` favour large portfolios (a firm with 970 families has many
more chances to own 3 strong ones than a firm with 50) and `sum` is pure size.

The other aggregations are kept next to it (`rank_if_...` in `future_score.csv`), and a firm-level check on the
test years is reported, without choosing on it (`aggregation_choice.csv`): with the methods trained on 2008-2015
only, each aggregation is computed on each firm's 2016-2019 families (firms with at least 5) and compared
(Spearman) with the **share of those families that really became winners**, next to its correlation with the
number of families.

**Uncertainty:** `future_score_p05` and `future_score_p95` give a 90% band from 1,000 resamplings of each firm's
newest families (the average of the firms kept fixed). A wide band means a score resting on few families (Nissan,
18 families: 99-124).

## 6b. Fairness check: patent offices (`python src/05_future_score.py fairness`)
Reruns the chosen method (same model, same aggregation) with the OTHER winner rule and compares the two firm
rankings: winner share by first office under both rules, each firm's mix of first offices, the backtest with the
alternative rule, the Spearman correlation between the rankings, and the firms that change quadrant group.
Winners by first office (2008-2019) under the same-year rule: US 37%, CN 20%, EP 20%, JP 18%, KR 8%, DE 6%, WO 7%,
other 7%; under the year-and-office rule 16-19% everywhere. Firm rankings under the two rules agree at 0.92.
Outputs: outputs/step4/fairness/.

## 7. Toyota's gaps (input for Step 6, tutorial 2.3)
Toyota's profile = shares of its sector families (2000-2022) across the Step 2 subfields; the sector profile =
all sector families. Toyota is **thin** in a subfield when its specialisation (its share ÷ sector share) is below 1.
For each firm's 2020-2022 families: overlap with Toyota (cosine similarity of the profiles, 1 = same technologies),
share of its subfield entries that fall where Toyota is thin, and its top 3 such subfields.

## 8. Limits
- Citations within 3 years are a proxy of technological impact, not of money (tutorial 6.1).
- "New combination" means new **in this sector**; a pair common elsewhere can look new here. CPC codes are today's
  (reclassification): a small accepted leak (tutorial 4.5).
- Non-patent references are free text (books, standards, articles): a rough proxy of closeness to science.
- Offices differ in citing habits: handled by comparing within the same first office (section 3); the signals
  themselves (countries, prior art cited) still differ by office. The signals are those of the family, not of the firm's strategy.
- Firms with few newest families: their average rests on few cases (flagged with *, and visible in the width of
  the 90% band).

## References
Fleming (2001); Hall, Jaffe & Trajtenberg (2001); Lerner (1994); Lundberg & Lee (2017); Trajtenberg, Henderson &
Jaffe (1997); Verhoeven, Bakker & Veugelers (2016); Prof. Ascione, tutorial 50 (A.Y. 2026/27).
