"""Step 2 calculations (tutorial 11): concentration, entry and exit, subfields.

The measures are those of Liston-Heyes & Pilkington (2004), as written in tutorial 11,
section 3. No database connection here, so everything can be tested offline.
"""
import numpy as np
import pandas as pd
from scipy import stats

# ================================================================ 3. Six measures of concentration

def concentration_ratio(patents_per_firm, k):
    "Share (%) of all patents held by the k largest firms."
    largest_first = np.sort(patents_per_firm)[::-1]
    return largest_first[:k].sum() / largest_first.sum() * 100


def herfindahl(patents_per_firm):
    "Sum of the squared shares of the firms."
    shares = np.asarray(patents_per_firm) / np.sum(patents_per_firm)
    return np.sum(shares ** 2)


def coefficient_of_variation(patents_per_firm):
    "Standard deviation of patents per firm divided by their mean."
    x = np.asarray(patents_per_firm, dtype=float)
    return x.std(ddof=1) / x.mean()


def lorenz_curve(patents_per_firm):
    "Cumulative share of firms (smallest first) and cumulative share of their patents."
    x = np.sort(patents_per_firm)                     # smallest firms first
    share_of_firms = np.arange(0, len(x) + 1) / len(x)
    share_of_patents = np.concatenate([[0], np.cumsum(x) / x.sum()])
    return share_of_firms, share_of_patents


def gini(patents_per_firm):
    "Area between the diagonal and the Lorenz curve, divided by the area below the diagonal (= 0.5)."
    share_of_firms, share_of_patents = lorenz_curve(patents_per_firm)
    widths = np.diff(share_of_firms)
    heights = (share_of_patents[1:] + share_of_patents[:-1]) / 2
    area_below_curve = np.sum(widths * heights)
    return (0.5 - area_below_curve) / 0.5


def lotka(patents_per_firm):
    "Slope (and its p-value) of log(number of firms with n patents) on log(n)."
    f = pd.Series(patents_per_firm).value_counts().sort_index()   # n -> number of firms with n patents
    if len(f) < 3:                                                 # too few points to fit a line
        return np.nan, np.nan
    fit = stats.linregress(np.log(f.index), np.log(f.values))
    return fit.slope, fit.pvalue


def six_measures(patents_per_firm, with_lotka=True):
    """All the measures for one group of firms, as one row of a table.

    with_lotka=False for fractional counts: Lotka's law needs whole numbers of patents.
    """
    lotka_slope, lotka_pvalue = lotka(patents_per_firm) if with_lotka else (np.nan, np.nan)
    return {
        "firms": len(patents_per_firm),
        "families (sum over firms)": float(np.sum(patents_per_firm)),
        "CV": coefficient_of_variation(patents_per_firm),
        "CR4 (%)": concentration_ratio(patents_per_firm, 4),
        "CR8 (%)": concentration_ratio(patents_per_firm, 8),
        "HH": herfindahl(patents_per_firm),
        "1/HH": 1 / herfindahl(patents_per_firm),
        "Lotka L": lotka_slope,
        "Lotka p-value": lotka_pvalue,
        "Gini": gini(patents_per_firm),
    }


def concentration_windows(links, start, end, window):
    """HH, 1/HH, CR4 and CR8 on consecutive windows ending in `end` (5.1: is the field consolidating?).

    links: one row per (unit_id, applicant) with its year. Windows are aligned on the last
    complete year, so the most recent window is complete; earlier years that do not fill a
    whole window are left out.
    """
    rows = []
    first_start = end - window + 1
    while first_start - window >= start:
        first_start -= window
    for w_start in range(first_start, end - window + 2, window):
        w_end = w_start + window - 1
        in_window = links[links["year"].between(w_start, w_end)]
        per_firm = in_window.groupby("applicant")["unit_id"].nunique().to_numpy()
        if len(per_firm) == 0:
            continue
        rows.append({"window": f"{w_start}-{w_end}", "start": w_start, "end": w_end,
                     "firms": len(per_firm), "HH": herfindahl(per_firm), "1/HH": 1 / herfindahl(per_firm),
                     "CR4 (%)": concentration_ratio(per_firm, 4), "CR8 (%)": concentration_ratio(per_firm, 8)})
    return pd.DataFrame(rows).set_index("window")


# ================================================================ 5.2 Incumbents, entrants, entry and exit

def top_applicants_table(links, info, first_ever, split_year):
    """The deck table: type, country, families, first and last year in the sector, first patent ever, status."""
    by_applicant = links.groupby("applicant")
    table = pd.DataFrame({
        "type": info["type"],
        "country": info["country"],
        "families": by_applicant["unit_id"].nunique(),
        f"families since {split_year}": links[links["year"] >= split_year].groupby("applicant")["unit_id"].nunique(),
        "first year in the sector": by_applicant["year"].min(),
        "last year in the sector": by_applicant["year"].max(),
        "first patent ever": first_ever,
    }).dropna(subset=["families"]).fillna({f"families since {split_year}": 0})
    table["status"] = np.where(table["first year in the sector"] < split_year, "incumbent", "entrant")
    return table.sort_values("families", ascending=False)


def entry_exit_table(links, first_ever, last_complete_year):
    """Per year: active applicants, new to the sector, new to patenting, rate of disappearance,
    and the share of families with an applicant new to the sector (tutorial 11, section 5.2)."""
    by_applicant = links.groupby("applicant")
    first_year = by_applicant["year"].min()      # first family of each applicant in the sector
    last_year = by_applicant["year"].max()       # last family of each applicant in the sector

    active = links[["applicant", "year"]].drop_duplicates()
    active["new to the sector"] = active["year"] == active["applicant"].map(first_year)
    active["new to patenting"] = active["year"] == active["applicant"].map(first_ever)
    active["last family"] = active["year"] == active["applicant"].map(last_year)

    entry_exit = active.groupby("year").agg(
        active_applicants=("applicant", "count"),
        new_to_the_sector=("new to the sector", "sum"),
        new_to_patenting=("new to patenting", "sum"),
        leaving=("last family", "sum"),
    )
    entry_exit["rate of disappearance (%)"] = entry_exit["leaving"] / entry_exit["active_applicants"] * 100
    # an applicant silent in the last years may simply not be published yet
    entry_exit.loc[entry_exit.index > last_complete_year - 3, "rate of disappearance (%)"] = np.nan

    links_new = links.assign(new=links["year"] == links["applicant"].map(first_year))
    entry_exit["entrants' share of families (%)"] = (
        links_new.groupby(["year", "unit_id"])["new"].any().groupby("year").mean() * 100)
    return entry_exit


# ================================================================ 5.3 Subfields

def subfield(cpc):
    "CPC group with the first two digits after the slash: B60L53/1234 -> B60L53/12."
    main_group, subgroup = cpc.split("/")
    return f"{main_group}/{subgroup[:2]}"


def subfield_growth(family_cpc, sector_prefixes, last_complete_year, years=5):
    """Families per subfield in the last `years` complete years against the `years` before."""
    recent = (last_complete_year - years + 1, last_complete_year)
    past = (recent[0] - years, recent[0] - 1)
    prefixes = tuple(p.replace(" ", "") for p in sector_prefixes)
    in_sector = family_cpc[family_cpc["cpc"].str.startswith(prefixes) & family_cpc["cpc"].str.contains("/")].copy()
    in_sector["subfield"] = in_sector["cpc"].map(subfield)
    in_sector = in_sector.drop_duplicates(["unit_id", "subfield"])

    n_past = in_sector[in_sector["year"].between(*past)].groupby("subfield")["unit_id"].nunique()
    n_recent = in_sector[in_sector["year"].between(*recent)].groupby("subfield")["unit_id"].nunique()
    table = pd.DataFrame({f"families {past[0]}-{past[1]}": n_past,
                          f"families {recent[0]}-{recent[1]}": n_recent}).fillna(0)
    table["growth (%)"] = (table.iloc[:, 1] / table.iloc[:, 0].replace(0, np.nan) - 1) * 100
    return table.sort_values(table.columns[1], ascending=False), past, recent


def fastest_subfields(table, n=3):
    "Fastest-growing subfields among those existing before and at least as large as the median today."
    plot = table[table.iloc[:, 0] > 0]
    size_today = plot.iloc[:, 1]
    return plot[size_today >= size_today.median()].sort_values("growth (%)", ascending=False).head(n)
