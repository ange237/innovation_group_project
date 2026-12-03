"""Step 0 · Keyword check: are the sector keywords typical of EV charging, and which ones are missing?

1. A random sample of families of the charging classes (CPC B60L 53, B60L 55; ships, aircraft
   and wind turbines excluded) and a random sample of families of the neighbouring technologies
   (B60L, B60W, H02J, H01M without the charging classes), with their English titles and abstracts.
2. The current keywords of config/sector.yaml: in how many families of each group they appear.
3. The phrases most typical of the charging families (log-odds ratio, Monroe et al. 2008),
   as candidates to compare with the current keywords.

This script does NOT change the sector: changing the keywords changes every number of Steps 1-2
and needs a new manual validation. It documents how the keywords hold up against the data.

Run from the repository root:
    python src/step0_keyword_check.py

Step 0 author: Anahita Karami.
"""
from settings import (
    EXCLUDE_CPC_PREFIXES, KW_MIN_SHARE, KW_NEIGHBOUR_PREFIXES, KW_SAMPLE_SIZE, KW_TOP, SECTOR_CPC_PREFIXES,
    SECTOR_KEYWORDS, STEP0_DIR,
)
from patstat_queries import text_sample
from keywords import check_keywords, distinctive_phrases, family_texts
from helpers import save_table


def main():
    STEP0_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Sampling {KW_SAMPLE_SIZE:,} families of the charging classes and {KW_SAMPLE_SIZE:,} of the neighbours...")
    charging = family_texts(text_sample(SECTOR_CPC_PREFIXES, EXCLUDE_CPC_PREFIXES, KW_SAMPLE_SIZE))
    neighbours = family_texts(text_sample(KW_NEIGHBOUR_PREFIXES, SECTOR_CPC_PREFIXES + EXCLUDE_CPC_PREFIXES,
                                          KW_SAMPLE_SIZE))
    print(f"English texts found: {len(charging):,} charging families, {len(neighbours):,} neighbour families")

    print("\n=== The current keywords (matched as in the sector query) ===")
    current = check_keywords(SECTOR_KEYWORDS, charging, neighbours)
    print(current.round(2).to_string())
    save_table(current, STEP0_DIR / "keyword_check_current.csv")

    print(f"\n=== The {KW_TOP} phrases most typical of the charging families ===")
    candidates = distinctive_phrases(charging, neighbours, SECTOR_KEYWORDS, KW_MIN_SHARE, KW_TOP)
    print(candidates.round(2).to_string())
    save_table(candidates, STEP0_DIR / "keyword_candidates.csv")

    print("\nHow to read: a good keyword has a large share of charging families and a high lift"
          "\n(it is many times more frequent among charging families than among the neighbours)."
          "\nA keyword with lift close to 1 brings in neighbouring technology: a source of false positives.")
    print("\nKeyword check done. Outputs in", STEP0_DIR)


if __name__ == "__main__":
    main()
