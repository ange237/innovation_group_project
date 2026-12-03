# Team 09 · EV Charging Systems · Innovation Management 2026/27

Patent analysis of the EV charging sector for the client **Toyota**, built on PATSTAT
through the EPO Technology Intelligence Platform (TIP). Politecnico di Torino,
Innovation Management, A.Y. 2026/27.

The client's three questions:
1. How is the sector doing overall?
2. Which segments are growing and which are fading?
3. Who are the emerging players to acquire or partner with?

This package covers **Step 0** (building the dataset) and **Step 1** (general
description of the sector). Step 2 is in the team repository.

## Repository layout

```text
README.md
requirements.txt                 package versions used on TIP
config/sector.yaml               all settings: sector definition, years, counting rules
src/
  01_extract.py                  kickoff structure · Extract: SQL queries run on TIP (Step 0, stage 1)
  02_clean.py                    kickoff structure · Clean: families, applicants, dates (Step 0, stage 2)
  03_landscape.py                kickoff structure · Steps 1-2
  04_present_score.py            kickoff structure · Step 3, y-axis (to be filled)
  05_future_score.py             kickoff structure · Step 4, our algorithm (to be filled)
  06_quadrant.py                 kickoff structure · Steps 3-4 figures, Magic Quadrant (to be filled)
  settings.py                    reads config/sector.yaml
  patstat_queries.py             PATSTAT connection, sector selection, scopes, counting functions
  helpers.py                     pandas/matplotlib helpers (no database)
  harmonise.py                   applicant name harmonisation rules (no database)
  keywords.py                    keyword check: phrases typical of EV charging (no database)
  step0_build_dataset.py         Step 0: sector size, validation sample, applicant names
  step0_keyword_check.py         Step 0: how the keywords hold up against the data
  step1_general_description.py   Step 1: volume, growth, technology mix, geography
tests/                           offline tests of helpers.py, harmonise.py, keywords.py and the pipeline files
docs/HARMONISATION_CHECK.md      check of the applicant names on PROD: what was missing and what changed
notebooks/
  02_step1_general_description.ipynb   the course tutorial notebook with our additions (#Anna)
validation/                      the manually reviewed validation samples (rounds 1 and 2)
```

The scripts contain the same queries and counting rules as the notebook, so they
reproduce its numbers and figures. The notebook keeps the explanations from the
course tutorial, which the technical appendix cites.

## How to run on TIP

Open a terminal on TIP and run, one line at a time. The numbered files follow the
structure suggested in the kickoff; each one calls the step scripts below, so the
code exists only once.

```bash
cd ~/im26-pw-team-09
python -m unittest discover -s tests -v          # offline checks, a few seconds
python src/01_extract.py                         # Step 0, stage 1: queries on TIP
python src/02_clean.py                           # Step 0, stage 2: families, applicants, dates
python src/03_landscape.py                       # Step 1 and Step 2
```

The same steps one script at a time:

```bash
python src/step0_build_dataset.py                # Step 0 (= 01_extract + 02_clean)
python src/step0_keyword_check.py                # Step 0: keyword check (optional)
python src/step1_general_description.py          # Step 1
```

- `01_extract.py` keeps the raw applicant table in `outputs/step0/raw/` on TIP only:
  bulk PATSTAT extracts are not committed.

- The database is set in `config/sector.yaml` (`environment: PROD`). Use `TEST` only
  while developing; every reported figure comes from PROD.
- Each script prints its tables and saves them in `outputs/step0/` and `outputs/step1/`.
- `python src/step0_build_dataset.py --validation-sample 100` also draws a **new**
  random sample of 100 families for manual review. It never overwrites a file.
  The samples we actually reviewed are in `validation/`.

## Step 0 · The dataset

**Sector definition.** A DOCDB family belongs to the sector if any of its applications has
- a CPC code starting with `B60L53/` (charging of electric vehicles) or `B60L 55/00`
  (vehicle-to-grid), **or**
- one of 10 keywords in its title or abstract: *electric vehicle charging, EV charging
  station, vehicle charging system, electric vehicle charger, wireless vehicle
  charging, inductive vehicle charging, fast charging electric vehicle,
  vehicle-to-grid, V2G charging, battery swapping electric vehicle*.

**Keyword check.** `src/step0_keyword_check.py` tests the keywords against the data: it
compares random samples of families of the charging classes (B60L 53, B60L 55) and of the
neighbouring technologies (B60L, B60W, H02J, H01M without the charging classes). For each
current keyword it reports how often it appears in each group; it also lists the phrases most
typical of the charging families (log-odds ratio with an uninformative Dirichlet prior,
Monroe, Colaresi & Quinn, 2008). It does not change the sector definition.

**Exclusion rule.** Whole families carrying a CPC code starting with `B63` (ships),
`B64` (aircraft and drones) or `F03D` (wind turbines) are dropped. The rule comes
from validation round 1, where these classes were almost entirely false positives:
B64 11 of 12, B63 7 of 7, F03D 7 of 8.

**Validation.** Two rounds of 100 random families, each reviewed independently by
three reviewers, with every disagreement adjudicated against a written rulebook.

| Round | Sample | Agreement (Cohen's kappa) | Relevant |
|---|---|---|---|
| 1 | TEST, before the exclusion rule | 0.47–0.58 | 67% |
| 2 | PROD, after the exclusion rule | 0.61–0.72 | **72%** (95% CI about 63–80%) |

Round 2 is the reported precision. Relevant = Core (EV charging technology itself)
plus Supporting (enables charging). We measured precision, not recall.

**Cleaning.**

| Choice | Rule |
|---|---|
| Unit of analysis | DOCDB family, so each invention is counted once |
| Time | Family: earliest priority year. Application: its own filing year |
| Patent type | Patents of invention only (`ipr_type = PI`, no utility models) |
| Window | 2000–2025. The last 3 years are incomplete (18-month publication lag): complete years end in **2022**. Incomplete years are shaded grey in every figure and never used for growth |
| Counting | Fractional: a family is split equally among its distinct CPC subclasses, WIPO fields (by weight) and persons with a known country |
| Applicant names | PSN name (EPO standardised), raw name if PSN is missing; legal forms removed (method A of tutorial 11); then our group rules (`src/harmonise.py`) |

**Applicant name rules.** PSN merges spelling variants of one name. On top of PSN we merge:
- renamed firms (Daimler → Mercedes-Benz Group, PSA/FCA → Stellantis, LSIS → LS Electric)
- IP-holding arms (Ford Global Technologies → Ford, GM Global Technology Operations → General Motors)
- majority-owned subsidiaries (Audi and Porsche → Volkswagen Group; State Grid provincial companies → State Grid)

Joint ventures, typically 50/50 in China (FAW Toyota, SAIC-GM, Beijing Hyundai…),
are never merged into a parent. Business groups without majority ownership
(Hyundai–Kia–Mobis, Toyota–Denso–Aisin) stay separate by default. Set
`use_business_groups: true` in the config to merge them as a sensitivity check.
`outputs/step0/applicant_name_merges.csv` lists every merged name for checking.

The rules were checked on the PROD names in December 2026 (`docs/HARMONISATION_CHECK.md`):
31 company groups were added (e.g. Aulton's spellings, NextEV → NIO, Huawei Digital Power → Huawei,
CATL's subsidiaries), dotted and Chinese legal forms are now removed, and the Chinese names of
the large groups (奥迪 = Audi, 宝马 = BMW...) are merged into their group. NIO, CATL, Huawei and
ABB enter the top 30.

**Checking the harmonisation.** Tutorial 11 provides `PATSTAT_500_label_datav4.csv`, names
grouped by hand into their real organisations. Copy it into `config/` and Step 0 also
measures pairwise precision, recall and F1 of three methods (PSN as it is, legal forms
removed, legal forms removed + our group rules), saved in
`outputs/step0/harmonisation_gold_standard.csv`.

## Step 1 · Outputs

| Figure (`outputs/step1/`) | Shows |
|---|---|
| `01_volume_per_year.png` | Families and applications per year, all and via PCT |
| `02_volume_three_datings.png` | The same patents dated by filing, publication and priority year |
| `03_growth_vs_all_patents.png` | Growth of the sector against all patents |
| `04_cpc_mix_over_time.png` | CPC subclass mix over time (top 8, chosen at family level) |
| `05_wipo_sectors.png` | Split across the 5 WIPO technology sectors |
| `06_filing_offices_over_time.png` | Filings at the IP5 offices and Germany |
| `07_applicant_countries_over_time.png` | Applicant countries over time |

The tables behind them are saved next to the figures as CSV files: growth from each
base year with CAGR, PCT share and grant rate, CPC/WIPO shares, office shares,
country shares and the share of families with no applicant country.

## Who did what

| Member | Contribution |
|---|---|
| Anahita Karami (s358809) | Step 0: sector query (CPC codes, keywords, exclusion rule), written decision rulebook, manual validation of two random samples of 100 families (TEST and PROD) with adjudication of all disagreements, applicant name rules and their check on the PROD names (`docs/HARMONISATION_CHECK.md`). Step 1: full analysis, figures and appropriability argument. Repository structure and Step 0-1 scripts. |
| Mirco Orlandi | First version of the Step 2 code (concentration, entrants, subfields), on which `src/step2_competitive_landscape.py` is built; verification that the Step 1 scripts reproduce the notebook results; PROD run of Step 0 used for the harmonisation check; two improvements to the name cleaning (names in non-Latin alphabets are kept; share of each applicant's families with a known country). |
| Roberto | Exploratory keyword research with TF-IDF. |

## Known limitations

- **Missing applicant countries.** 43.7% of families have no applicant country in
  PATSTAT, mostly filings at the Chinese office, so China's ownership share is understated.
- **Precision only.** Validation measures precision. Recall (how much of the sector the query finds) is not measured.
- **CPC codes are today's classification**, not the codes at filing time.
- **Rounds not comparable.** Validation round 1 was sampled from TEST and round 2 from PROD.
- **Group rules are ours.** Subsidiary and joint-venture rules cover the largest applicants
  only and reflect today's ownership, not the ownership at filing time.
