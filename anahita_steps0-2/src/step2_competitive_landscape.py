"""Step 2 · Competitive landscape (tutorial 11_competitive_landscape, section 5).

5.1 How concentrated is the field, and is it consolidating?  six measures + HH/CR4 over time
5.2 Who are the incumbents, and who are the new entrants?    top applicants, entry and exit per year
5.3 Which subfields are growing fastest?                     growth of the CPC groups, growth map
5.4 PEST analysis: written separately, with sources outside PATSTAT (see README).

Applicants come from Step 0 (harmonised names), so run Step 0 first:
    python src/step0_build_dataset.py
    python src/step2_competitive_landscape.py

Builds on the Step 2 code written by Mirco Orlandi (team 09).
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from settings import (
    LAST_COMPLETE_YEAR, SECTOR_CPC_PREFIXES, SECTOR_NAME, SPLIT_YEAR, STEP0_DIR, STEP2_DIR,
    SUBFIELD_YEARS, TOP_N_STEP2, WINDOW, YEAR_MAX, YEAR_MIN,
)
from patstat_queries import first_patent_ever, sector_family_cpc
from concentration import (
    concentration_windows, entry_exit_table, fastest_subfields, gini, lorenz_curve, six_measures,
    subfield_growth, top_applicants_table,
)
from helpers import save_figure, save_table, shade_truncated

# Short names of the charging subfields (CPC B60L 53 and B60L 55): check them in the CPC scheme
SUBFIELD_LABELS = {
    "B60L53/00": "EV charging, general",
    "B60L53/10": "energy transfer between station and vehicle",
    "B60L53/12": "inductive (wireless) charging",
    "B60L53/14": "conductive (plug-in) charging",
    "B60L53/16": "charging connectors",
    "B60L53/18": "charging cables",
    "B60L53/20": "on-board charging converters",
    "B60L53/22": "charging converter design",
    "B60L53/24": "charging through the propulsion converter",
    "B60L53/30": "charging station design",
    "B60L53/31": "charging columns",
    "B60L53/35": "automatic positioning of charger and vehicle",
    "B60L53/36": "positioning the vehicle",
    "B60L53/37": "optical position detection",
    "B60L53/38": "positioning the charging device",
    "B60L53/39": "positioning for inductive charging",
    "B60L53/50": "stations with energy storage or generation",
    "B60L53/51": "solar (photovoltaic) charging stations",
    "B60L53/52": "wind-powered charging stations",
    "B60L53/53": "stations with batteries",
    "B60L53/54": "stations with fuel cells",
    "B60L53/55": "stations with capacitors",
    "B60L53/56": "stations with mechanical storage",
    "B60L53/57": "off-grid charging stations",
    "B60L53/60": "monitoring and control of charging",
    "B60L53/62": "control by charging-station parameters",
    "B60L53/63": "control by vehicle parameters",
    "B60L53/64": "optimising energy costs",
    "B60L53/65": "vehicle or battery identification",
    "B60L53/66": "data exchange station-vehicle",
    "B60L53/67": "controlling several stations",
    "B60L53/68": "remote (off-site) monitoring and control",
    "B60L53/80": "battery swapping",
    "B60L55/00": "vehicle-to-grid (V2G)",
}


def load_step0():
    """Harmonised applicants, their type and country, and their PATSTAT psn_ids, from Step 0."""
    paths = {name: STEP0_DIR / f"{name}.csv" for name in ("sector_family_applicants", "applicant_info", "applicant_psn_ids")}
    missing = [p.name for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {missing}: run python src/step0_build_dataset.py first.")
    links = (pd.read_csv(paths["sector_family_applicants"])
             .rename(columns={"family_id": "unit_id"}))
    info = pd.read_csv(paths["applicant_info"], index_col="applicant")
    psn_ids = pd.read_csv(paths["applicant_psn_ids"])
    return links, info, psn_ids


def section51_concentration(links):
    """5.1 Six measures on the whole sector (complete years), then HH and CR4 over time."""
    complete = links[links["year"] <= LAST_COMPLETE_YEAR]
    full = complete.groupby("applicant")["unit_id"].nunique()        # whole counting, as in tutorial 11
    fractional = complete.groupby("applicant")["share"].sum()         # each family split among its applicants
    measures = pd.DataFrame({
        "whole counting": six_measures(full.to_numpy()),
        "fractional counting": six_measures(fractional.to_numpy(), with_lotka=False),
    }).T
    print("\n", measures.round(3).to_string())
    # Not save_table: it rounds to 1 decimal, which turns HH (about 0.003) and the Lotka p-value into 0.0
    measures.to_csv(STEP2_DIR / "concentration_six_measures.csv", float_format="%.6g")

    windows = concentration_windows(links, YEAR_MIN, LAST_COMPLETE_YEAR, WINDOW)
    print("\n", windows.round(4).to_string())
    windows.to_csv(STEP2_DIR / "concentration_over_time.csv", float_format="%.6g")

    mid = (windows["start"] + windows["end"]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].plot(mid, windows["HH"], marker="o", label="HH")
    axes[0].set(title=f"Herfindahl index ({WINDOW}-year windows)", ylabel="HH", xlabel="window")
    axes[1].plot(mid, windows["CR4 (%)"], marker="o", label="CR4")
    axes[1].plot(mid, windows["CR8 (%)"], marker="o", label="CR8")
    axes[1].set(title="Share of the 4 and 8 largest applicants", ylabel="share of families", xlabel="window")
    axes[1].yaxis.set_major_formatter(PercentFormatter(100))
    for ax in axes:
        ax.set_xticks(mid, windows.index, rotation=45, ha="right")
        ax.legend()
    fig.suptitle(f"{SECTOR_NAME}: is the field consolidating?")
    plt.tight_layout()
    save_figure(STEP2_DIR / "08_concentration_over_time.png")

    share_of_firms, share_of_families = lorenz_curve(full.to_numpy())
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(share_of_firms, share_of_families, color="black", ls="--",
            label=f"{SECTOR_NAME} (Gini = {gini(full.to_numpy()):.2f})")
    ax.plot([0, 1], [0, 1], color="black", lw=1, label="equal distribution")
    ax.set(title=f"Lorenz curve, {YEAR_MIN}-{LAST_COMPLETE_YEAR}", xlabel="cumulative share of applicants (smallest first)",
           ylabel="cumulative share of families")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    save_figure(STEP2_DIR / "09_lorenz_curve.png")


def section52_entrants(links, info, psn_ids):
    """5.2 Top applicants (incumbent or entrant) and entry and exit per year."""
    first = first_patent_ever(psn_ids["psn_id"].unique())
    first_ever = (psn_ids.merge(first, on="psn_id").groupby("applicant")["first_patent_year"].min())

    top = top_applicants_table(links, info, first_ever, SPLIT_YEAR)
    print("\n", top.head(TOP_N_STEP2).to_string())
    top.head(TOP_N_STEP2).to_csv(STEP2_DIR / "top_applicants.csv")
    top.to_csv(STEP2_DIR / "all_applicants.csv")

    entry_exit = entry_exit_table(links, first_ever, LAST_COMPLETE_YEAR)
    print("\n", entry_exit.round(1).to_string())
    save_table(entry_exit, STEP2_DIR / "entry_exit_per_year.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    entry_exit[["active_applicants", "new_to_the_sector", "new_to_patenting"]].plot(ax=axes[0], marker="o", ms=3)
    axes[0].set(title="applicants per year", xlabel="year")
    entry_exit[["entrants' share of families (%)", "rate of disappearance (%)"]].plot(ax=axes[1], marker="o", ms=3)
    axes[1].set(title="entry and exit", xlabel="year", ylim=(0, 100))
    axes[1].yaxis.set_major_formatter(PercentFormatter(100))
    for ax in axes:
        shade_truncated(ax)
    fig.suptitle(f"{SECTOR_NAME}: entry and exit")
    plt.tight_layout()
    save_figure(STEP2_DIR / "10_entry_exit.png")

    top15 = top.head(TOP_N_STEP2)
    recent_entry = entry_exit.loc[LAST_COMPLETE_YEAR - 4:LAST_COMPLETE_YEAR, "entrants' share of families (%)"].mean()
    print(f"\nAmong the {TOP_N_STEP2} largest applicants: {(top15['status'] == 'incumbent').sum()} incumbents, "
          f"{(top15['status'] == 'entrant').sum()} entrants (first family from {SPLIT_YEAR}).")
    print(f"In the last five complete years, on average {recent_entry:.0f}% of each year's families "
          f"had at least one applicant new to the sector.")


def section53_subfields():
    """5.3 Growth of the CPC groups of the sector between two periods, and the growth map."""
    family_cpc = sector_family_cpc()
    table, past, recent = subfield_growth(family_cpc, SECTOR_CPC_PREFIXES, LAST_COMPLETE_YEAR, SUBFIELD_YEARS)
    table.insert(0, "subfield", table.index.map(SUBFIELD_LABELS).fillna("see CPC scheme"))
    print("\n", table.round(1).to_string())
    save_table(table, STEP2_DIR / "subfield_growth.csv")

    plot = table[table.iloc[:, 1] > 0]                     # growth is defined only if the subfield existed before
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.scatter(plot.iloc[:, 2], plot["growth (%)"], s=80, alpha=0.6)
    for code, row in plot.iterrows():
        label = SUBFIELD_LABELS.get(code, code)
        ax.annotate(label, (row.iloc[2], row["growth (%)"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(title=f"{SECTOR_NAME}: subfield growth map", xlabel=f"families {recent[0]}-{recent[1]} (size today)",
           ylabel=f"growth vs {past[0]}-{past[1]}")
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    save_figure(STEP2_DIR / "11_subfield_growth_map.png")

    fastest = fastest_subfields(table.drop(columns="subfield"))
    print("\nFastest-growing subfields (at least as large as the median one today):")
    for code, row in fastest.iterrows():
        print(f"  {code} {SUBFIELD_LABELS.get(code, '')}: {row['growth (%)']:+.0f}%")


def main():
    STEP2_DIR.mkdir(parents=True, exist_ok=True)
    links, info, psn_ids = load_step0()
    print(f"{links['applicant'].nunique():,} applicants on {links['unit_id'].nunique():,} families "
          f"({YEAR_MIN}-{YEAR_MAX}; complete years up to {LAST_COMPLETE_YEAR})")
    print("\n=== 5.1 How concentrated is the field, and is it consolidating? ===")
    section51_concentration(links)
    print("\n=== 5.2 Who are the incumbents, and who are the new entrants? ===")
    section52_entrants(links, info, psn_ids)
    print("\n=== 5.3 Which subfields are growing fastest? ===")
    section53_subfields()
    print("\nStep 2 done. Outputs in", STEP2_DIR)


if __name__ == "__main__":
    main()
