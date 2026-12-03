"""Step 0 · Build the dataset.

1. Sector size before and after the exclusion rule (B63 ships, B64 aircraft/drones, F03D wind).
2. Optional: a new random sample of sector families for manual validation.
3. Applicant name harmonisation: PSN names, legal forms removed (tutorial 11, method A),
   then our group rules (section 10 of the notebook).
4. Optional: the harmonisation checked on the hand-labelled names of tutorial 11.

Run from the repository root:
    python src/step0_build_dataset.py                       # extract + clean in one go
    python src/step0_build_dataset.py --validation-sample 100
or in the two stages of the kickoff structure:
    python src/01_extract.py                                # queries on TIP -> outputs/step0/raw/
    python src/02_clean.py                                  # families, applicants, dates

Step 0 author: Anahita Karami (sector query, exclusion rule, manual validation, name rules).
"""
import argparse
from datetime import date

import pandas as pd

from settings import (
    ENV, GOLD_STANDARD_FILE, LEGAL_FORM_CLEANING, STEP0_DIR, TOP_APPLICANTS, USE_BUSINESS_GROUPS,
)
from patstat_queries import (
    applicants_by_family, count_rows, sector_family_ids, sector_ids, validation_sample,
)
from harmonise import (
    applicant_info, applicant_psn_ids, evaluate_on_gold, family_applicants, harmonise,
    joint_ventures_found, merge_report, name_version_comparison, top_applicants,
)
from helpers import save_table


RAW_DIR = STEP0_DIR / "raw"                      # local extracts: never committed (bulk PATSTAT data)
RAW_APPLICANTS = RAW_DIR / "applicants_by_family.pkl"


def extract(sample_size=0):
    """Stage 1 (01_extract.py): run the PATSTAT queries on TIP; returns the raw applicant table."""
    STEP0_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ 1. sector size
    print("\n=== 1. Sector size (all years, before the time window) ===")
    n_before = count_rows(sector_family_ids())
    n_after = count_rows(sector_ids)
    size = pd.DataFrame({
        "families": [n_before, n_after, n_before - n_after],
    }, index=["CPC or keywords", "after excluding B63/B64/F03D", "excluded"])
    print(size.to_string())
    save_table(size, STEP0_DIR / "sector_size.csv")

    # ------------------------------------------------------------ 2. validation sample (optional)
    if sample_size > 0:
        print(f"\n=== 2. New validation sample of {sample_size} families ===")
        path = STEP0_DIR / f"validation_sample_{ENV}_{date.today():%Y%m%d}.xlsx"
        if path.exists():
            raise FileExistsError(f"{path} already exists; it is never overwritten.")
        review_data = validation_sample(sample_size)
        review_data.to_excel(path, index=False)
        print("Excel file created:", path, "| families:", len(review_data))
    else:
        print("\n=== 2. Validation sample: skipped (the reviewed samples are in validation/) ===")

    # ------------------------------------------------------------ 3a. applicants (raw PSN names)
    print("\n=== 3a. Applicants of every sector family (PATSTAT PSN names) ===")
    raw = applicants_by_family()
    print(f"{len(raw):,} rows extracted")
    return raw


def clean(raw):
    """Stage 2 (02_clean.py): families, applicants, dates; harmonised names and the Step 2 inputs."""
    STEP0_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== 3b. Applicant name harmonisation ===")
    harmonised = harmonise(raw, use_business_groups=USE_BUSINESS_GROUPS, legal_forms=LEGAL_FORM_CLEANING)
    print(f"{len(harmonised):,} family-applicant rows, {harmonised['family_id'].nunique():,} families "
          f"| legal forms removed: {LEGAL_FORM_CLEANING} | business groups merged: {USE_BUSINESS_GROUPS}")

    comparison = name_version_comparison(harmonised)
    print(comparison.round(1).to_string(index=False))
    save_table(comparison, STEP0_DIR / "applicant_name_versions.csv", index=False)

    merges = merge_report(harmonised)
    save_table(merges, STEP0_DIR / "applicant_name_merges.csv", index=False)
    print(f"{len(merges):,} PSN names merged into {merges['applicant'].nunique()} groups "
          f"(check applicant_name_merges.csv by eye)")

    jv = joint_ventures_found(harmonised)
    print(f"{len(jv)} joint ventures kept separate:", *jv, sep="\n  ")

    # Inputs for Step 2, saved at FULL precision: rounding the shares (1/3 -> 0.3) would break the counts
    fam_app = family_applicants(harmonised)
    fam_app.to_csv(STEP0_DIR / "sector_family_applicants.csv", index=False)
    info = applicant_info(harmonised)
    info.to_csv(STEP0_DIR / "applicant_info.csv")
    applicant_psn_ids(harmonised).to_csv(STEP0_DIR / "applicant_psn_ids.csv", index=False)
    print("Step 2 inputs saved: sector_family_applicants.csv, applicant_info.csv, applicant_psn_ids.csv")

    top = top_applicants(harmonised, TOP_APPLICANTS).drop(columns="type").join(info)
    print(top.round(1).to_string())
    save_table(top, STEP0_DIR / f"applicants_top{TOP_APPLICANTS}.csv")

    # ------------------------------------------------------------ 4. gold standard (optional)
    if GOLD_STANDARD_FILE.is_file():
        print("\n=== 4. Harmonisation checked on the hand-labelled names of tutorial 11 ===")
        gold_check = evaluate_on_gold(pd.read_csv(GOLD_STANDARD_FILE))
        print(gold_check.round(3).to_string())
        gold_check.round(3).to_csv(STEP0_DIR / "harmonisation_gold_standard.csv")
    else:
        print(f"\n=== 4. Gold-standard check skipped: {GOLD_STANDARD_FILE.name} not found in config/ ===")

    print("\nStep 0 done. Outputs in", STEP0_DIR)
    return harmonised


def save_raw(raw):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_pickle(RAW_APPLICANTS)
    print("Raw extract saved (local only, not committed):", RAW_APPLICANTS)


def load_raw():
    if not RAW_APPLICANTS.is_file():
        raise FileNotFoundError(f"{RAW_APPLICANTS} not found: run  python src/01_extract.py  first.")
    return pd.read_pickle(RAW_APPLICANTS)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-sample", type=int, default=0,
                        help="draw a new random sample of N families for manual review (default: none)")
    return parser.parse_args()


def main():
    args = parse_args()
    raw = extract(args.validation_sample)
    save_raw(raw)
    clean(raw)


if __name__ == "__main__":
    main()
