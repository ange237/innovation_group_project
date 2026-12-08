# Finding keywords for EV charging patents

For our Toyota project, `Key_search.ipynb` asks how many relevant EV charging inventions we can find by reading patent titles and abstracts in addition to searching by Cooperative Patent Classification (CPC) code. We search across all applicants so the results also cover competitors and potential partners.

## 1. Build the first keyword dictionary

We start with six parts of the charging process: stations, on-board chargers, physical interfaces, wireless charging, charging management and bidirectional charging. In `KEYWORD_RULES`, each entry records the segment, whether a vehicle term is required, and the phrases to search for. For example, the notebook uses these rules:

| Phrase | Vehicle term required? | Reason |
|---|---|---|
| `electric vehicle supply equipment` or `EVSE` | No | The expression itself identifies EV charging equipment. |
| `wireless charging` | Yes | Phones and other consumer devices use the same terminology. |
| `charging inlet` | Yes | A reference to a vehicle helps narrow the search to automotive inlets. |

The accepted vehicle terms are listed in `VEHICLE_TERMS` and include `electric vehicle`, `plug-in hybrid` and `EV`. The notebook saves the dictionary used in each run to `keyword_dictionary.csv`.

## 2. Search titles and abstracts

The notebook looks for whole phrases in English titles and abstracts in PATSTAT. It converts text to lowercase and replaces punctuation with spaces, so `on-board charger` also matches “on board charger”.

Each phrase must occur within one field. A required vehicle term can appear elsewhere in the same application. For example, a title containing “electric vehicle” and an abstract mentioning “wireless charging” together satisfy the wireless rule.

## 3. Measure what the keywords add

The CPC and keyword searches run independently. The notebook then groups applications by DOCDB patent family so that filings for the same invention count once. In `families.csv`, each family is labelled `cpc_only`, `keyword_only` or `both`.

Use `keyword_contribution.csv` to compare phrases. For each phrase, `families_found` counts all matching families and `families_outside_cpc` counts those missed by the selected CPC codes. Several phrases can retrieve the same family. For the total added by the dictionary, count the `keyword_only` rows in `families.csv`. The corresponding breakdown by CPC rule is in `cpc_contribution.csv`.



