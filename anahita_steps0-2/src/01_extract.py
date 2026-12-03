"""01 · Extract (TIP · PATSTAT): the SQL queries run on TIP.  [kickoff: "01_extract.py SQL queries run on TIP"]

What it does
  1. Sector size: families matching the CPC codes or keywords of config/sector.yaml,
     before and after the exclusion rule (B63 ships, B64 aircraft/drones, F03D wind).
  2. Optional: a new random sample of families for manual validation (--validation-sample N).
  3. Applicants of every sector family, with their PATSTAT standardised name (PSN) and country.

The queries themselves are in src/patstat_queries.py (tables tls201_appln, tls224_appln_cpc,
tls202/tls203 titles and abstracts, tls206_person + tls207_pers_appln).
The raw applicant table is saved in outputs/step0/raw/ on TIP only: bulk PATSTAT extracts
are not committed (kickoff requirement).

Run from the repository root, then run 02_clean.py:
    python src/01_extract.py
    python src/01_extract.py --validation-sample 100

Step 0 author: Anahita Karami.
"""
from step0_build_dataset import extract, parse_args, save_raw


if __name__ == "__main__":
    args = parse_args()
    save_raw(extract(args.validation_sample))
    print("\nNext: python src/02_clean.py")
