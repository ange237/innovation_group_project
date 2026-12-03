"""02 · Clean: families, applicants, dates.  [kickoff: "02_clean.py families, applicants, dates"]

What it does (on the raw extract of 01_extract.py)
  - Unit of analysis: the DOCDB family, so each invention is counted once.
  - Time: earliest priority year; the last ~3 years are flagged as incomplete, not read as a decline.
  - Applicants: PSN names, legal forms removed (method A of tutorial 11), then our own rules
    for subsidiaries, renamed firms and names in other alphabets (src/harmonise.py;
    checked on the PROD names in docs/HARMONISATION_CHECK.md). Joint ventures stay separate.
  - Fractional counting: a family with n applicants gives 1/n to each.

Outputs in outputs/step0/: applicants_top30.csv, applicant_name_merges.csv,
sector_family_applicants.csv, applicant_info.csv, applicant_psn_ids.csv (inputs of Step 2),
harmonisation_gold_standard.csv (if config/PATSTAT_500_label_datav4.csv is present).

Run from the repository root, after 01_extract.py:
    python src/02_clean.py

Step 0 author: Anahita Karami.
"""
from step0_build_dataset import clean, load_raw


if __name__ == "__main__":
    clean(load_raw())
    print("\nNext: python src/03_landscape.py")
