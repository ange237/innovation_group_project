# Harmonisation check · December 2026

Step 0 author: Anahita Karami. Check run on the PROD Step 0 outputs produced by Mirco Orlandi
(`outputs/step0/sector_family_applicants.csv`, same sector and same name rules), complete years
2000–2022, fractional counting.

## What was checked

1. **Companies still split across several names.** For about 90 large firms in the sector
   (carmakers, suppliers, grid companies, charging firms, universities), every harmonised name
   containing the firm's name was listed and read by hand.
2. **Legal forms the cleaning missed.** Names still ending in a legal form after method A.
3. **Names in other alphabets.** Applicant names written in Chinese, Japanese or Korean.

## What was found and changed

| Problem | Example | Fix in `src/harmonise.py` |
|---|---|---|
| Same company, several spellings | AULTON NEW ENERGY AUTOMOTIVE TECHNOLOGY / ... AUTOMOBILE TECHNOLOGY / ... TECHNAOLOGY | group rule `AULTON` |
| Renamed company | NEXTEV → NIO (2016), Weilai = NIO in Chinese; TESLA MOTORS → TESLA | group rules `NIO`, `TESLA` |
| Wholly or majority-owned subsidiaries | HUAWEI DIGITAL POWER, NINGDE CONTEMPORARY AMPEREX (CATL), ABB E-MOBILITY, NARI (State Grid), DONGFENG LIUZHOU | 29 new group rules, each with its ownership reason in a comment |
| Dotted legal forms not removed | RENAULT S.A.S., ENEL X S.R.L. | single letters that spell a legal form are joined (S A S → SAS) and removed |
| Translated legal forms | TDK JOINT STOCK AGENCY (= kabushiki kaisha) | multi-word legal forms removed |
| Chinese legal forms | ABB电动交通有限公司, RWE股份公司 | 有限公司, 股份公司... removed |
| Names in Chinese script | 奥迪 (Audi, 128 families), 保时捷 (Porsche, 120), 宝马 (BMW), 福特全球技术 (Ford Global Technologies) | Chinese/Japanese/Korean names of the large groups added to their rules |
| Dongfeng never merged | the joint-venture rule `DONGFENG` caught Dongfeng's own companies too | JV rule narrowed to Dongfeng's real JVs (Dongfeng Nissan, Honda, Peugeot...) |

**Names in other alphabets.** The first version erased every non-Latin letter, so about 1,900
families lost an applicant name written in Chinese, Japanese or Korean (about 880 fractional
families). Mirco Orlandi's version keeps these letters; the current version adopts his change.

**Errors caught while writing the new rules** (each one is now a test in `tests/test_harmonise.py`):
inventors whose surname is a firm (HONDA MASAKATSU, BOSCH ANDREAS), firms that are no longer
owned by the group (Siemens Energy, ABB Power Grids = Hitachi Energy, Renault Trucks = AB Volvo,
Guodian NARI), unrelated firms with the same word (Nantong Huawei, Changan Minsheng logistics),
and 充电装置 ("charging device"), which contains the Chinese name of Denso.

## Effect on the top 30

Distinct applicants: 24,395 → 24,073. `families_before` is the largest single name inside the
new group under the old rules.

| Rank now | Applicant | Families now | Families before | Rank before | Names merged |
|---|---|---|---|---|---|
| 1 | Toyota Motor | 1,526.9 | 1,523.4 | 1 | 4 |
| 2 | Volkswagen Group | 1,300.3 | 1,143.8 | 3 | 6 |
| 3 | State Grid (CN) | 1,201.3 | 1,148.6 | 2 | 13 |
| 4 | Hyundai Motor | 736.5 | 735.0 | 4 | 3 |
| 5 | Ford Motor | 713.5 | 659.3 | 7 | 3 |
| 6 | Honda Motor | 712.8 | 696.7 | 5 | 8 |
| 7 | Mercedes-Benz Group | 687.6 | 681.5 | 6 | 3 |
| 8 | Robert Bosch | 558.5 | 503.5 | 8 | 10 |
| 9 | BMW | 548.3 | 487.3 | 9 | 6 |
| 10 | **Aulton** | 489.3 | 421.0 | 12 | 6 |
| 11 | BYD | 473.1 | 462.5 | 10 | 8 |
| 12 | Kia | 453.6 | 452.0 | 11 | 3 |
| 13 | Panasonic | 378.5 | 378.5 | 13 | 1 |
| 14 | Siemens | 327.1 | 270.9 | 16 | 17 |
| 15 | Stellantis | 321.4 | 318.4 | 14 | 3 |
| 16 | General Motors | 320.0 | 258.4 | 17 | 2 |
| 17 | **NIO** | 312.3 | 49.0 | 93 | 18 |
| 18 | Geely | 296.8 | 278.3 | 15 | 4 |
| 19 | Denso | 254.1 | 254.1 | 18 | 1 |
| 20 | Renault | 244.5 | 185.5 | 21 | 5 |
| 21 | Nissan Motor | 237.7 | 210.6 | 20 | 5 |
| 22 | **Huawei** | 217.1 | 89.8 | 40 | 5 |
| 23 | BAIC Group | 217.0 | 217.0 | 19 | 1 |
| 24 | **ABB** | 180.2 | 93.7 | 38 | 12 |
| 25 | Phoenix Contact | 178.9 | 146.3 | 22 | 3 |
| 26 | **CATL** | 178.5 | 55.1 | 78 | 9 |
| 27 | **Dongfeng Motor** | 148.2 | 38.0 | 123 | 20 |
| 28 | Yazaki | 144.7 | 144.7 | 23 | 1 |
| 29 | **LG Chem (incl. LG Energy Solution)** | 142.8 | 74.2 | 50 | 4 |
| 30 | KAIST | 141.0 | 141.0 | 24 | 1 |

Leave the top 30: LS Electric, LG Electronics, Hyundai Mobis, Bozhon Precision, Continental
Automotive, Mitsubishi Electric.

**Why it matters for Steps 2 and 3.** The top 9 barely move, so the incumbents story holds.
But NIO (battery swapping, first patents 2015–2016), CATL, Huawei and ABB were hidden by
split names. NIO and Aulton together make battery swapping, the fastest-growing subfield,
a two-player race, and these firms are candidates for the "emerging players" question.

## Rules added after this check (final version)

The check above was run before the last rules of `src/harmonise.py` (listed in its docstring): Unicode NFKC
normalisation (full-width letters), Japanese and Korean legal forms, Aulton + Shanghai Dianba (321 of Dianba's
331 families are co-filed with Aulton), China Southern Power Grid + its five provincial grids, and the rules for
WiTricity, GE, Noodoe, Rivian, Sungrow, Bozhon, Mahle and NIO's subsidiaries. LG Chem's filings carry the label
LG ENERGY SOLUTION. Effect on the final top 30 (`outputs/step0/applicants_top30.csv`): Aulton 589.0 families (8th),
NIO 347.0 (14th), China Southern Power Grid enters at 19th (276.0), LG Energy Solution 163.2 (28th); KAIST leaves.

## Still to check by hand (left separate on purpose)

| Case | Why it is not merged |
|---|---|
| Mitsubishi Electric / Motors / Heavy Industries | separate companies (keiretsu, no majority owner) |
| Samsung Electronics / Samsung SDI | Samsung Electronics owns about 20% of SDI |
| LG Electronics / LG Innotek | LG Electronics owns about 40% of Innotek |
| Hitachi / Hitachi Astemo / Hitachi Energy | ownership changed in 2022–2023 |
| Continental Automotive | spun off as Aumovio in 2025 |
| Delphi Technologies / Aptiv | Delphi split in 2017; Delphi Technologies is BorgWarner since 2020 |
| Sumitomo Electric / Sumitomo Wiring Systems | to confirm the ownership share |
| Universities with similar names (Harbin Institute of Technology / Harbin University of Science and Technology) | different universities |

`python src/01_extract.py` and `python src/02_clean.py` on PROD give the official numbers;
`outputs/step0/applicant_name_merges.csv` lists every merged name.
