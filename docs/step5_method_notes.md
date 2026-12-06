# Step 5 · Magic Quadrant: method notes (for the technical appendix)

Team 09 · EV charging systems · client: Toyota. Code: `src/06_magic_quadrant.py`, `src/quadrant.py`,
settings in `config/magic_quadrant.yaml`, tests in `tests/test_magic_quadrant.py`.
Follows the kickoff (Deck Step 5) and Prof. Ascione's tutorial_5/50, section 8 ("The quadrant tomorrow").
Firms that file almost everything together (Kia with Hyundai, Step 3) carry "(≈ Hyundai Motor)" in their label.

## 0. Result (PATSTAT PROD, extracts of 3 Dec 2026)

Lines at the medians of the 24 candidates with both scores: present 71.2, future 105.8. 39 versions in the
stability check (13 Step 3 rankings x 3 Step 4 versions).

| Group | Firms (borderline = same group in < 75% of versions) |
|---|---|
| Leaders | Ford, Hyundai Motor, Kia (≈ Hyundai), Honda, Nissan (borderline), Panasonic (borderline), BYD (borderline), Huawei (borderline) |
| Challengers | **Aulton** (buyable), Volkswagen, CATL (borderline), NIO (borderline) |
| Visionaries | **State Grid** (borderline: Leader in the other versions), China Southern Power Grid, Dongfeng, Geely |
| Niche players | Bozhon (buyable, borderline), Mahle (borderline), Renault (borderline), Siemens, Stellantis, Bosch, BMW, Mercedes-Benz |
| Future only (no present score) | China FAW (future 111), Rivian (110), Sungrow (110): drawn in a strip below the quadrant |

Toyota (client) sits above every candidate on both axes (present 89.7, future 121.7).

## 1. Axes and lines
- Vertical: present score, ability to execute (Step 3, reciprocal rank fusion of volume, influence, success,
  globalization; inventions first filed 2012-2019).
- Horizontal: future score, completeness of vision (Step 4, boosted trees, average predicted chance of the firm's
  2020-2022 inventions to become highly cited, 100 = average firm).
- Lines: the **medians of the candidates** (tutorial 50, 8.1). Toyota is drawn as a star for reference but is
  not in the medians: it is the client, not a candidate.
- Firms without a present score (fewer than 10 families in the Step 3 window, tutorial 40) cannot be placed on
  the vertical axis. They are not given an invented present score: they are drawn in a strip below the quadrant,
  at their future score, and are not in the medians. All three are emerging firms with a high future score: for
  the deck they are "too young to judge on present strength, promising on new filings".
- Groups: Leaders (above both medians), Challengers (high present, low future), Visionaries (low present, high
  future), Niche players (below both).

## 2. Bubbles
Bubble **area** proportional to the firm's inventions first filed in 2020-2022 (Step 4 `newest_families`): how much
the firm files now, consistent with the future axis (kickoff: bubble size = number of families).

## 3. Stability of each firm's group
The lines are medians, so a firm near a line can change group with a small change of method. Every firm is placed
again under every pair (Step 3 alternative ranking × Step 4 version):
- Step 3: our ranking and its alternatives in `outputs/step3/robustness_ranks.csv` (equal weights, size first,
  impact first, each indicator left out, the mean method, the tutorial's strict version, CPC subclass x year
  influence, no small-portfolio adjustment, the ranking among all companies); ranks are used, and a median split
  of ranks equals a median split of scores;
- Step 4: official (boosted trees, same year and office), recipe (weights learned from the past), and the
  same-year rule (`outputs/step4/fairness/fairness_compare.csv`).
Stability = share of pairs in which the firm keeps its official group. Below 75% the firm is **borderline**
(hollow bubble).

## 4. Buy or partner (tutorial 50, section 3: the `LARGE` list)
A Visionary is a possible **acquisition target** only if Toyota could realistically buy it or take a stake; a large
or state-owned Visionary, like a Challenger, is a possible **partner**. Checked on the web on 3 Dec 2026:
- **Aulton New Energy** — private battery-swap specialist (Shanghai/Guangzhou), valued about ¥11.9bn after its 2022
  round; refiled for a Hong Kong IPO on 19 July 2026; investors include NIO Capital (5.53%) and Toyota Tsusho
  (36Kr; CnEVPost; The Bamboo Works). → buyable / stake.
- **Bozhon Precision Industry** — listed on the Shanghai STAR Market (688097) since 2021; automation equipment and
  battery-swap stations; market value about ¥30bn in June 2026 (SSE; StockAnalysis). → stake, mid-sized.
- Partner-only: all carmakers (the state-owned Dongfeng and China FAW included); State Grid and China Southern Power
  Grid (state-owned grids); large listed or foundation-owned suppliers and battery, electronics and equipment groups
  (Bosch, Siemens, Panasonic, Mahle, CATL, Huawei, Sungrow).

## 5. Limits
- Medians split the candidates in half by construction: "Leader" means better than the median candidate,
  not good in absolute terms.
- The present score is a rank fusion (here 58.5-89.7), the future score a ratio to the average (here 67.3-121.7):
  only positions relative to the lines are meaningful, not distances.
- Ownership and size facts change (IPOs, stakes); they come from public web sources on 3 Dec 2026.

## Sources (web, 3 Dec 2026)
- 36Kr Europe, Aulton prospectus coverage: https://eu.36kr.com/en/p/3915097954916227
- CnEVPost, Aulton revives Hong Kong IPO bid (20 Jul 2026): https://cnevpost.com/2026/07/20/aulton-revives-hk-ipo-bid/
- The Bamboo Works, Aulton IPO and investors: https://thebambooworks.com/aulton-swaps-out-narrowing-losses-for-falling-revenue/
- Shanghai Stock Exchange, Bozhon (688097): https://www.sse.com.cn/star/en/marketdata/snapshot/c/5485107.shtml
- StockAnalysis, Bozhon market cap: https://stockanalysis.com/quote/sha/688097/
