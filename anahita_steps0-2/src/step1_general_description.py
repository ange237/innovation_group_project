"""Step 1 · General description of the sector (sections 7-9 of the notebook).

Same queries, same counting rules and the same seven figures as
notebooks/02_step1_general_description.ipynb; the tables the notebook displays
are also saved as CSV files.

Run from the repository root:
    python src/step1_general_description.py

Step 1 author: Anahita Karami.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from settings import (
    APPLN_TIME_COLUMN, FAMILY_TIME_COLUMN, GROWTH_BASE_YEARS, IP5_OFFICES, LAST_COMPLETE_YEAR, LEVELS,
    SECTOR_NAME, SHOWN_OFFICES, STEP1_DIR, TOP_N, UNIT_LABEL, YEAR_MIN,
)
from patstat_queries import (
    SCOPES, SECTOR_SCOPES, Scope, application_scope, count_by_office, count_per_year,
    fractional_by_country, fractional_by_cpc_subclass, fractional_by_techn_field,
    missing_applicant_country, scope_profile, sector_ids, techn_field_names,
)
from helpers import (
    complete_years, pool_other, save_figure, save_table, shade_truncated, share_over_time,
    share_table, side_by_side, stack_100,
)

#Anna: definitions of the CPC subclasses shown in the table
CPC_DEFINITIONS = {
    "B60L": "PROPULSION OF ELECTRICALLY-PROPELLED VEHICLES",
    "Y02T": "CLIMATE CHANGE MITIGATION TECHNOLOGIES RELATED TO TRANSPORTATION",
    "H02J": "ELECTRIC POWER NETWORKS; CIRCUIT ARRANGEMENTS OR SYSTEMS FOR SUPPLYING OR DISTRIBUTING ELECTRIC POWER; SYSTEMS FOR STORING ELECTRIC ENERGY",
    "Y02E": "REDUCTION OF GREENHOUSE GAS [GHG] EMISSIONS, RELATED TO ENERGY GENERATION, TRANSMISSION OR DISTRIBUTION",
    "Y04S": "SYSTEMS INTEGRATING TECHNOLOGIES RELATED TO POWER NETWORK OPERATION, COMMUNICATION OR INFORMATION TECHNOLOGIES FOR IMPROVING THE ELECTRICAL POWER GENERATION, TRANSMISSION, DISTRIBUTION, MANAGEMENT OR USAGE, i.e. SMART GRIDS",
    "G06Q": "INFORMATION AND COMMUNICATION TECHNOLOGY [ICT] SPECIALLY ADAPTED FOR ADMINISTRATIVE, COMMERCIAL, FINANCIAL, MANAGERIAL OR SUPERVISORY PURPOSES; SYSTEMS OR METHODS SPECIALLY ADAPTED FOR ADMINISTRATIVE, COMMERCIAL, FINANCIAL, MANAGERIAL OR SUPERVISORY PURPOSES, NOT OTHERWISE PROVIDED FOR",
    "F03D": "WIND MOTORS",
    "Y02B": "CLIMATE CHANGE MITIGATION TECHNOLOGIES RELATED TO BUILDINGS, e.g. HOUSING, HOUSE APPLIANCES OR RELATED END-USER APPLICATIONS",
    "H01M": "PROCESSES OR MEANS, e.g. BATTERIES, FOR THE DIRECT CONVERSION OF CHEMICAL ENERGY INTO ELECTRICAL ENERGY",
    "H01R": "ELECTRICALLY-CONDUCTIVE CONNECTIONS; STRUCTURAL ASSOCIATIONS OF A PLURALITY OF MUTUALLY INSULATED ELECTRICAL CONNECTING ELEMENTS; COUPLING DEVICES; CURRENT COLLECTORS",
    "B60Y": "INDEXING SCHEME RELATING TO ASPECTS CROSS-CUTTING VEHICLE TECHNOLOGY",
    "Other": "Aggregated group of remaining CPC subclasses.",
}


def section7_volume():
    """7. Volume per year (figure 01), the three datings (figure 02), growth (figure 03), profile."""
    volume = pd.concat(
        [count_per_year(s).assign(series="all") for s in SCOPES]
        + [count_per_year(s, only_pct=True).assign(series="via PCT") for s in SCOPES],
        ignore_index=True,
    )
    save_table(volume, STEP1_DIR / "volume_per_year.csv", index=False)

    fig, axes = side_by_side(f"{SECTOR_NAME}: volume per year", sharex=True)
    for ax, scope in zip(axes, SECTOR_SCOPES):
        data = volume.query("scope == @scope.name and level == @scope.level")
        for series, grp in data.groupby("series"):
            ax.plot(grp["year"], grp["n"], marker="o", ms=3, label=f"{UNIT_LABEL[scope.level]}, {series}")
        shade_truncated(ax)
        year_col = FAMILY_TIME_COLUMN if scope.level == "family" else APPLN_TIME_COLUMN
        ax.set(title=f"{UNIT_LABEL[scope.level]} per {year_col}", xlabel="year", ylabel=UNIT_LABEL[scope.level])
        ax.legend()
    plt.tight_layout()
    save_figure(STEP1_DIR / "01_volume_per_year.png")

    # 7.1 The same sector, three ways to date it
    dating = pd.concat(
        [
            count_per_year(Scope(SECTOR_NAME, "application", application_scope(sector_ids, col)))
            .assign(series=f"applications by {col}")
            for col in ("appln_filing_year", "earliest_publn_year", "earliest_filing_year")
        ]
        + [volume.query("scope == @SECTOR_NAME and level == 'family' and series == 'all'")
           .assign(series=f"families by {FAMILY_TIME_COLUMN}")],
        ignore_index=True,
    )
    save_table(dating, STEP1_DIR / "volume_three_datings.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    for series, grp in dating.groupby("series"):
        ax.plot(grp["year"], grp["n"], marker="o", ms=3, label=series)
    shade_truncated(ax)
    ax.set(title=f"{SECTOR_NAME}: the same patents dated in different ways", xlabel="year", ylabel="count")
    ax.legend()
    save_figure(STEP1_DIR / "02_volume_three_datings.png")

    # 7.2 Growth: sector vs all patents, from each base year (complete years only)
    totals = volume.query("series == 'all'").pivot_table(index="year", columns=["level", "scope"], values="n")
    end = LAST_COMPLETE_YEAR
    growth_tables = []
    for base in GROWTH_BASE_YEARS:
        yrs = end - base
        g = pd.DataFrame({
            "base year": base,
            "count base year": totals.loc[base],
            f"count {end}": totals.loc[end],
            "total growth (%)": (totals.loc[end] / totals.loc[base] - 1) * 100,
            "CAGR (%)": ((totals.loc[end] / totals.loc[base]) ** (1 / yrs) - 1) * 100,
        })
        print(f"\n--- base year {base} ---")
        print(g.drop(columns="base year").round(1).to_string())
        growth_tables.append(g)
    save_table(pd.concat(growth_tables), STEP1_DIR / "growth_by_base_year.csv")

    start = YEAR_MIN
    growth_path = (totals.loc[start:end] / totals.loc[start] - 1) * 100
    fig, axes = side_by_side(f"{SECTOR_NAME} vs all patents: growth (%) since {start}", sharey=True)
    for ax, level in zip(axes, LEVELS):
        for scope_name in ("all patents", SECTOR_NAME):
            ax.plot(growth_path.index, growth_path[(level, scope_name)], marker="o", ms=3, label=scope_name)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set(title=UNIT_LABEL[level], xlabel="year", ylabel=f"growth since {start}")
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.legend()
    plt.tight_layout()
    save_figure(STEP1_DIR / "03_growth_vs_all_patents.png")

    # Patent intensity: PCT share, grant rate, family size (appropriability question)
    profile = pd.concat([scope_profile(s) for s in SCOPES], ignore_index=True)
    profile["pct_share (%)"] = profile["n_pct"] / profile["n"] * 100
    profile["grant_rate (%)"] = profile["n_granted"] / profile["n"] * 100
    profile = profile[["scope", "level", "n", "pct_share (%)", "grant_rate (%)", "mean_family_size"]]
    print("\n", profile.round(2).to_string(index=False))
    profile.round(2).to_csv(STEP1_DIR / "scope_profile.csv", index=False)


def section8_technology():
    """8. CPC subclass mix (figure 04) and WIPO technology sectors and fields (figure 05)."""
    cpc_mix = pd.concat([fractional_by_cpc_subclass(s) for s in SECTOR_SCOPES], ignore_index=True)

    #Anna: inspect all CPC subclasses before pooling them into "Other"
    cpc_raw_counts = cpc_mix.groupby(["subclass", "level"])["n_frac"].sum().unstack(fill_value=0)
    cpc_raw_counts["total"] = cpc_raw_counts.sum(axis=1)
    save_table(cpc_raw_counts.sort_values("total", ascending=False), STEP1_DIR / "cpc_all_subclasses.csv")

    # one top-8 list, chosen at family level, used for both levels
    top = (complete_years(cpc_mix[cpc_mix["level"] == "family"])
           .groupby("subclass")["n_frac"].sum().nlargest(TOP_N).index)
    cpc_pooled = cpc_mix.copy()
    cpc_pooled["subclass"] = cpc_pooled["subclass"].where(cpc_pooled["subclass"].isin(top), "Other")
    cpc_pooled = cpc_pooled.groupby(["subclass", "year", "level"], as_index=False)["n_frac"].sum()

    cpc_counts = complete_years(cpc_pooled).pivot_table(index="subclass", columns="level", values="n_frac",
                                                        aggfunc="sum", fill_value=0)[list(LEVELS)]
    cpc_shares = share_table(cpc_counts)
    print("\n", cpc_shares.round(1).to_string())
    cpc_shares["definition"] = cpc_shares.index.map(CPC_DEFINITIONS)
    save_table(cpc_shares, STEP1_DIR / "cpc_subclass_shares.csv")

    fig, axes = side_by_side(f"{SECTOR_NAME}: CPC subclass mix over time", sharey=True)
    for ax, level in zip(axes, LEVELS):
        stack_100(ax, share_over_time(cpc_pooled[cpc_pooled["level"] == level], "subclass"),
                  f"share of {UNIT_LABEL[level]}")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    plt.tight_layout()
    save_figure(STEP1_DIR / "04_cpc_mix_over_time.png")

    # 8.2 WIPO technology sectors (5) and fields (35)
    fields = (
        pd.concat([fractional_by_techn_field(s) for s in SECTOR_SCOPES], ignore_index=True)
        .merge(techn_field_names(), on="techn_field_nr", how="left")
    )
    techn_sector_counts = complete_years(fields).pivot_table(index="techn_sector", columns="level", values="n_frac",
                                                             aggfunc="sum", fill_value=0)[list(LEVELS)]
    techn_sector_shares = share_table(techn_sector_counts)
    print("\n", techn_sector_shares.round(1).to_string())
    save_table(techn_sector_shares, STEP1_DIR / "wipo_sector_shares.csv")

    bars = techn_sector_shares.drop("Total").T   # one bar per level, each bar = 100%
    fig, ax = plt.subplots(figsize=(11, 3))
    left = np.zeros(len(bars))
    for techn_sector in bars.columns:
        values = bars[techn_sector].values
        ax.barh([UNIT_LABEL[l] for l in bars.index], values, left=left, label=techn_sector)
        for y, (x0, v) in enumerate(zip(left, values)):
            if v >= 5:
                ax.text(x0 + v / 2, y, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=9)
        left += values
    ax.set(title=f"{SECTOR_NAME}: split across the 5 WIPO technology sectors", xlim=(0, 100))
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.invert_yaxis()
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save_figure(STEP1_DIR / "05_wipo_sectors.png")

    field_counts = complete_years(fields).pivot_table(index="techn_field", columns="level", values="n_frac",
                                                      aggfunc="sum", fill_value=0)[list(LEVELS)]
    top_fields = field_counts["family"].nlargest(TOP_N).index
    field_counts = field_counts.groupby(field_counts.index.where(field_counts.index.isin(top_fields), "Other")).sum()
    field_shares = share_table(field_counts)
    print("\n", field_shares.round(1).to_string())
    save_table(field_shares, STEP1_DIR / "wipo_field_shares.csv")


def section9_geography():
    """9. Filing offices (figure 06) and applicant/inventor countries (figure 07)."""
    off_raw = pd.concat([count_by_office(s) for s in SECTOR_SCOPES], ignore_index=True)

    #Anna: all offices, not only the IP5 (Germany is larger than Korea in this sector)
    app = complete_years(off_raw.query("level == 'application'")).groupby("office")["n"].sum()
    all_offices = (app / app.sum() * 100).sort_values(ascending=False).head(15).to_frame("applications (%)")
    print("\n", all_offices.round(1).to_string())
    save_table(all_offices, STEP1_DIR / "office_shares_top15.csv")

    offices = off_raw.copy()
    offices["office"] = offices["office"].where(offices["office"].isin(SHOWN_OFFICES + ("WO",)), "Other")
    offices = offices.groupby(["level", "office", "year"], as_index=False)["n"].sum()

    office_counts = complete_years(offices.query("level == 'application'")).groupby("office")["n"].sum().to_frame("applications")
    office_shares = share_table(office_counts)
    ip5_share = office_shares.loc[list(IP5_OFFICES), "applications"].sum()
    print(f"\nShare of the sector's applications filed at the IP5: {ip5_share:.1f}%")
    save_table(office_shares, STEP1_DIR / "office_shares.csv")

    fig, axes = side_by_side(f"{SECTOR_NAME}: filings at the IP5 offices and Germany (DE)", sharex=True)
    for ax, level in zip(axes, LEVELS):
        data = offices.query("level == @level and office in @SHOWN_OFFICES")
        for office, g in data.groupby("office"):
            ax.plot(g["year"], g["n"], marker="o", ms=3, label=office)
        shade_truncated(ax)
        title = ("families with an application at the office" if level == "family"
                 else "applications filed at the office")
        ax.set(title=title, xlabel="year", ylabel=UNIT_LABEL[level])
    axes[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    save_figure(STEP1_DIR / "06_filing_offices_over_time.png")

    # 9.2 Applicant and inventor countries (fractional counts)
    countries = pd.concat(
        [fractional_by_country(s, role) for s in SECTOR_SCOPES for role in ("applicant", "inventor")],
        ignore_index=True,
    )
    country_counts = complete_years(countries).pivot_table(index="ctry", columns=["level", "role"], values="n_frac",
                                                           aggfunc="sum", fill_value=0)
    country_counts = country_counts[[(lvl, role) for lvl in LEVELS for role in ("applicant", "inventor")]]
    top_countries = country_counts[("family", "applicant")].nlargest(TOP_N).index
    country_counts = country_counts.groupby(country_counts.index.where(country_counts.index.isin(top_countries), "Other")).sum()
    country_shares = share_table(country_counts)
    print("\n", country_shares.round(1).to_string())
    save_table(country_shares, STEP1_DIR / "country_shares.csv")

    #Anna: the shares above only cover families WITH a known applicant country
    n_total, n_missing = missing_applicant_country()
    print(f"\n{n_missing:,} of {n_total:,} sector families ({n_missing / n_total * 100:.1f}%) have no applicant country")
    pd.DataFrame({"families": [n_total], "no_applicant_country": [n_missing],
                  "missing (%)": [round(n_missing / n_total * 100, 1)]}).to_csv(
        STEP1_DIR / "missing_applicant_country.csv", index=False)

    fig, axes = side_by_side(f"{SECTOR_NAME}: applicant countries over time", sharey=True)
    for ax, level in zip(axes, LEVELS):
        data = countries.query("role == 'applicant' and level == @level")
        stack_100(ax, share_over_time(pool_other(data, "ctry"), "ctry"), f"share of {UNIT_LABEL[level]}")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    save_figure(STEP1_DIR / "07_applicant_countries_over_time.png")


def main():
    STEP1_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== 7. Volume and growth ===")
    section7_volume()
    print("\n=== 8. Technology mix ===")
    section8_technology()
    print("\n=== 9. Geography ===")
    section9_geography()
    print("\nStep 1 done. Outputs in", STEP1_DIR)


if __name__ == "__main__":
    main()
