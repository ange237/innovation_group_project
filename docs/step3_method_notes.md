# Step 3 · Present score: method notes (for the technical appendix)

Team 09 · EV charging systems · client: Toyota.
Code: `src/04_present_score.py` (queries and run), `src/present_indicators.py` (calculations),
settings in `config/present_score.yaml`, tests in `tests/test_present_score.py`.
The method follows Prof. Ascione's `tutorial_4/40_present_value_score.ipynb`; every place where
we depart from its basic version is listed in section 4.

## 0. Results (PATSTAT PROD, extract of 3 Dec 2026)

24,505 sector families in the window 2012-2019. The Step 2 screen gives 28 firms (Toyota included); 25 of them
have at least 10 families in the window and are scored. Present score (RRF, 100 = first on every indicator):

| Rank | Firm | Score | Families in window | How it entered (Step 2) |
|---|---|---|---|---|
| 1 | Toyota Motor | 89.7 | 741 | client (benchmark) |
| 2 | Kia | 85.3 | 510 | present weight; co-owns 100% of its families with Hyundai |
| 3 | Honda Motor | 84.1 | 399 | present weight and emerging |
| 4 | Huawei | 83.8 | 51 | emerging; highest influence of all firms (2.27) |
| 5 | Ford Motor | 82.7 | 493 | present weight |
| 6 | Hyundai Motor | 81.2 | 720 | present weight |
| 7 | Nissan Motor | 76.9 | 197 | present weight; widest protection (4.2 offices per family) |
| 8 | NIO | 74.1 | 262 | present weight |
| 9 | Aulton | 74.0 | 124 | emerging; incl. Shanghai Dianba |
| 10 | CATL | 72.4 | 17 | emerging |
| ... | ... | ... | ... | full table: outputs/step3/present_score.csv |
| 25 | Mercedes-Benz Group | 58.5 | 420 | present weight; lowest success (section 4.1) |

Not scored (fewer than 10 families in 2012-2019): China FAW (8), Sungrow (8), Rivian (4). They entered Step 2 as
emerging firms, keep their future score (Step 4) and are shown beside the quadrant (Step 5).

Robustness: Spearman 0.87-0.99 with every alternative (`robustness_correlations.csv`), 0.97 with the ranking
computed among all 267 companies with at least 10 families. Toyota, Kia and Honda stay in the top 5 under every
weighting.

## 1. The question

Which of the firms screened in Step 2 hold the most valuable EV charging patents **today**?
"Present" means: judged on what has already happened to their patents (citations received,
examiners' decisions, countries where they are protected). Like the Clarivate *Top 100 Global
Innovators*, we use four dimensions, here measured inside one sector.

## 2. Data and design decisions

| Decision | Our choice | Why |
|---|---|---|
| Unit | DOCDB family = one invention | Same as Steps 0–2; an invention filed in many countries counts once |
| Firms | Exactly the firms of the Step 2 screen (`outputs/step2/q4_player_screening.csv`), same harmonised names. The rule is fixed before any score (config/sector.yaml, step2): the 15 companies with the most families in this window (tutorial 40, 3.2) and the 15 with the largest gain in sector share that are specialised in a growing subfield (the kickoff's emerging players). No firm is added or removed by hand | Step 2 selects, Step 3 scores. One list per axis of the quadrant, so the firms are relevant either for what they hold today or for where they are going. Toyota is the client: scored as a benchmark, never a target, and takes no place on either list |
| Minimum portfolio | **At least 10 families in the window** to be scored (tutorial 40, `MIN_FAMILIES`) | With fewer, one citation or one refusal changes a rate completely. Firms below keep their future score and are shown beside the quadrant |
| Ownership | Full counting: a family filed by two firms counts for both | Tutorial 40, section 3 |
| Window | One window of priority years for all firms and all indicators: **2012–2019** (number of families: `score_manifest.json`) | See section 2.1 |
| Citation data | Citations counted up to **2023**, the last complete year of this PATSTAT edition | Citing families per first-publication year: about 53,000 in 2022 and 2023, then 38,700 (2024) and 24,500 (2025): the last two years are still filling up |

### 2.1 Choosing the window (chart `01_window_check.png`)

Tutorial 40 ends the window before the share of granted families starts to fall. In EV charging
that share is flat at 63–70% from 2008 to 2015 and falls from 2016 (56%), so the strict rule
gives 2008–2015. Two facts made us end in 2019 instead:

1. **The strict window would leave most emerging firms with almost nothing to score.** With 2008–2015,
   11 of the 27 screened candidates would have fewer than 10 families (Huawei 2, Aulton 2, CATL 0, Bozhon 0,
   Dongfeng 2, Mahle 1...): most of them first file in the sector from 2014 to 2018. These risers are the likeliest
   targets for the client, so a present score without them would not answer the client's question.
2. **The 2016–2017 dip is only partly a matter of age.** A 2017 family is nine years old, yet
   only 45% have a grant; the EP-only grant share stays at 66% in 2016 and falls only from
   2018. The sector's families jumped from 1,440 (2015) to 5,255 (2017), most likely through
   filings at offices with lower grant rates: a change of who files, not only missing data.

To keep young families comparable with old ones we apply the tutorial's own normalisation idea
(5.1) to every time-sensitive indicator: **each family is compared only with the families of the
same priority year**, for influence *and* for success, and citations are counted over
**3 years** (tutorial 40, 5.2). With citations up to 2023, a 3-year window is complete for
families first published by 2020: about 99% of the 2012–2018 families and 69% of the 2019
families (`window_check.csv`); the others are left out of the influence average, not counted as zero. The strict
version (5-year citations, raw grant shares) is reported as a robustness check.
Firms whose families are mostly recent (Bozhon from 2018, CATL from 2016) rest on few years: their present score
is read with care, and their real test is the future score (Step 4).

## 3. The four indicators

| Dimension | Formula (per firm) | Reads as | Source |
|---|---|---|---|
| **Volume** | firm's families in the window ÷ all sector families in the window | weight in the sector | Ernst (1998) |
| **Influence** | mean over the firm's families of: citing families within 3 years of first publication ÷ mean of the sector families with the same priority year | 1 = cited like the average family of the same year | Hall, Jaffe & Trajtenberg (2001, 2005) |
| **Success** | mean over the firm's families of: share of the family's national applications that are granted ÷ the same share averaged over the sector families of the same priority year | 1 = granted like the average family of the same year | Guellec & van Pottelsberghe (2000) |
| **Globalization** | mean number of distinct offices per family (EP counts as one office) | breadth of market protection | Harhoff, Scherer & Vopel (2003) |

Cleaning rules: self-citations of a family by itself are dropped; PCT requests (`WO`) and
translations of granted EP patents (kind `T`) are not national applications, so they count for
neither success nor globalization (tutorial 40, 6.2 and 7.1).

## 4. Where we depart from the tutorial's basic version, and why

1. **Success across offices, not EP only.** The tutorial's basic success counts EP applications
   only (one examiner for all firms). In EV charging many screened firms (State Grid, China Southern Power Grid,
   Aulton, Bozhon, Dongfeng) file mostly in China and have few or no EP applications, so an EP-only rate would be
   missing or rest on a handful of cases. We use the tutorial's refinement 6.2 (share of offices that granted
   each invention) and report the EP-only rate as a check (`success_ep_only`, blank below 5 EP applications).
   The raw share (`success_raw_share`) is also reported.

   **German applications in families with an EP application are not counted.** Until 2023 German law did not let
   a German patent and a European patent for the same invention both stay in force in Germany, so German
   applicants routinely let the DE filing lapse once the EP application covers Germany; counting it as a refusal
   would penalise German firms (BMW and Bosch gain from this rule).

   **Mercedes-Benz stays last on success, and the reason is real, not a bug.** 93% of its families in the window
   are German-only, and only 1% of its German applications are granted: German law lets an applicant wait up to
   seven years before asking for examination, and an application never examined lapses. Its EP applications,
   which are examined, are granted 62% of the time (`success_ep_only`). In the deck: Mercedes files widely in
   Germany but takes few of those filings to grant.
2. **Shorter citation window and success relative to the year** (section 2.1).
3. **Influence normalised by priority year only.** The kickoff suggests the CPC subclass × year
   cohort. All our families belong to one sector defined by B60L 53 / B60L 55 and charging
   keywords, so, as in tutorial 40 (5.1), the field is fixed by the sample and comparing within
   the year is comparing within field and year.

4. **Small portfolios are pulled toward the sector average.** Above the minimum of 10 families, a firm with
   a few dozen families can still lead an indicator because of one well-cited family. For influence, success
   and globalization we use (n × firm average + k × sector average) / (n + k), with n the firm's families with
   a value and k = 10: a firm with 10 families counts half its own value and half the average, a firm with
   hundreds keeps its own value (the credibility, or empirical-Bayes, idea). This is our choice, not the
   tutorial's: the ranking without it is a robustness check (Spearman 0.99).
5. **The reference pool (check).** RRF positions depend on which firms are ranked. As a check, the same score is
   computed among all 267 companies with at least 10 families in the window (`rank_among_all_companies`), and the
   order of our firms in that larger pool is compared with ours (Spearman 0.97).

## 5. From four indicators to one score

**Method: Reciprocal Rank Fusion (RRF) of the positions** (tutorial 40, 8.5 B; Cormack, Clarke &
Büttcher, 2009). On each indicator the firms are ranked (1 = best); each position gives
(c + 1)/(c + position) points with c = number of firms; points are weighted and summed.
100 = first on every indicator.

*Why ranks and not the ratio to the mean:* the screened firms differ hugely in size (in the window Volkswagen
has 829 families, CATL and Dongfeng 17). With the ratio to the mean, volume
would decide the ranking almost alone; tutorial 40 (8.3) recommends ranks when one indicator is
this skewed. The ratio-to-mean ranking is reported as a robustness check.

**Weights: influence 30%, globalization 30%, volume 20%, success 20%.**

- *Influence 30%.* EV charging hardware is built on shared standards for connectors and
  car–charger communication. A design is visible once sold and cannot be kept secret
  (Step 1, patents vs secrecy), so the patents that later inventions must build on are the ones
  that give bargaining power. This is the dimension a buyer or partner pays for.
- *Globalization 30%.* Toyota sells cars worldwide; a target or partner whose charging
  technology is protected only in one country is worth much less to it. Filing in many offices
  is costly, so firms do it only for inventions they expect to be valuable.
- *Volume 20%.* Size matters (a larger portfolio is more to acquire or license), but large
  carmakers and grid operators file many incremental patents; counting them should not
  dominate quality.
- *Success 20%.* Grants confirm novelty and inventive step, but grant practices differ across
  offices (China, Europe, US), so we give it less weight than influence and globalization.

## 6. Robustness (tutorial 40, section 9)

The same ranking is recomputed with: equal weights, "size first", "impact first", each
indicator left out in turn, the ratio-to-mean method, the tutorial's strict version (5-year citations, raw grant
shares), influence within CPC subclass x year (the kickoff's suggestion), the ranking without the small-portfolio
adjustment and the ranking among all companies with at least 10 families (section 4.5). `robustness_correlations.csv`
gives the Spearman correlation with our ranking (above about 0.8: the result does not depend
much on our assumptions). Firms that stay in the top 5 under every weighting are listed in
`score_manifest.json` and are the safest candidates for Steps 5–6.

## 7. Limits

- Citations, grants and filings are proxies for value, not financial valuations.
- Recent inventions (after the window) are not in the present score: that is the job of the
  future score (Step 4).
- Firm identities follow the Step 0 name rules (majority ownership): Hyundai and Kia, and Toyota and Denso, stay
  separate; joint ventures stay separate from their parents. `shares_portfolio_with` flags two scored firms when
  one co-owns at least 80% of its families with the other: Kia co-owns 100% of its window families with Hyundai
  Motor, so on the quadrant they are largely the same patents, shown twice (read them as one group).
- Chinese filings may lack applicant countries in PATSTAT; this does not affect the score,
  which uses names, not countries.

## References

Clarivate (2017). *Top 100 Global Innovators*. · Cormack, G. V., Clarke, C. L. A., & Büttcher, S.
(2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.
*SIGIR '09*, 758–759. · Ernst, H. (1998). Patent portfolios for strategic R&D planning. *JETM*,
15(4), 279–308. · Guellec, D., & van Pottelsberghe de la Potterie, B. (2000). Applications,
grants and the value of patent. *Economics Letters*, 69(1), 109–114. · Hall, B. H., Jaffe, A. B.,
& Trajtenberg, M. (2001). The NBER patent citation data file. NBER WP 8498. · Hall, B. H., Jaffe,
A., & Trajtenberg, M. (2005). Market value and patent citations. *RAND Journal of Economics*,
36(1), 16–38. · Harhoff, D., Scherer, F. M., & Vopel, K. (2003). Citations, family size,
opposition and the value of patent rights. *Research Policy*, 32(8), 1343–1363.
