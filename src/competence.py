"""Step 6 · Core competences: specialisation (RTA), breadth, citation centrality and persistence.

Pure pandas, checked in tests/test_core_competences.py. Kickoff, Deck Step 6: "Hard to imitate: specialisation
(revealed technological advantage, Patel & Pavitt, 1997), citation centrality, persistence over time";
"Access to many markets: breadth of CPC classes and application domains".
"""
import numpy as np
import pandas as pd


def specialisation(sub, links, firms, min_families=5):
    """Revealed technological advantage of each firm in each subfield (Patel & Pavitt, 1997).

    sub: docdb_family_id, subfield (one row per family and subfield); links: docdb_family_id, firm.
    RTA = (firm's families in the subfield / firm's families with any subfield)
          / (sector's families in the subfield / sector's families with any subfield).
    1 = as specialised as the sector; > 1 = specialised. Blank when the firm has fewer than min_families there.
    Returns (rta, counts), firms x subfields.
    """
    sector_total = sub.docdb_family_id.nunique()
    sector_share = sub.groupby("subfield").docdb_family_id.nunique() / sector_total
    rows = sub.merge(links[links.firm.isin(firms)], on="docdb_family_id")
    counts = rows.groupby(["firm", "subfield"]).docdb_family_id.nunique().unstack(fill_value=0)
    counts = counts.reindex(index=firms, columns=sector_share.index, fill_value=0)
    firm_total = rows.groupby("firm").docdb_family_id.nunique().reindex(firms)
    rta = counts.div(firm_total, axis=0).div(sector_share, axis=1)
    return rta.where(counts >= min_families), counts


def breadth(cpc, links, firms, domains):
    """Distinct technologies per family (size-free), in total, and share of families reaching each domain."""
    tech = cpc[~cpc.indexing][["docdb_family_id", "group", "subclass"]].drop_duplicates()
    rows = tech.merge(links[links.firm.isin(firms)], on="docdb_family_id")
    per_family = rows.groupby(["firm", "docdb_family_id"]).subclass.nunique()
    all_codes = cpc[["docdb_family_id", "subclass"]].drop_duplicates().merge(links[links.firm.isin(firms)],
                                                                            on="docdb_family_id")
    families = rows.groupby("firm").docdb_family_id.nunique()
    out = pd.DataFrame({
        "families": families,
        "subclasses_per_family": per_family.groupby(level=0).mean(),
        "distinct_subclasses": rows.groupby("firm").subclass.nunique(),
        "distinct_groups": rows.groupby("firm").group.nunique(),
    }).reindex(firms)
    for code in domains:
        reach = all_codes[all_codes.subclass == code].groupby("firm").docdb_family_id.nunique()
        out[f"share_{code}"] = (reach.reindex(firms).fillna(0) / out.families).where(out.families > 0)
    return out


def top_subclasses(cpc, links, firm, n=6):
    """The firm's most frequent CPC subclasses (indexing codes kept: Y02/Y04 tags are informative here)."""
    codes = cpc[["docdb_family_id", "subclass"]].drop_duplicates().merge(links[links.firm == firm], on="docdb_family_id")
    total = codes.docdb_family_id.nunique()
    return (codes.groupby("subclass").docdb_family_id.nunique() / max(total, 1)).sort_values(ascending=False).head(n)


def centrality(feat, links, firms, years):
    """Citation centrality of each firm's families whose 3-year window is complete.

    feat: indexed by family, with priority_year, y (winner, official rule) and fwd_relative (citations / mean of
    the same comparison group). winner_share: share of its families among the top 20% of their group.
    """
    known = feat[feat.priority_year.between(*years) & feat.y.notna()]
    rows = links[links.firm.isin(firms)].merge(known[["y", "fwd_relative"]], left_on="docdb_family_id", right_index=True)
    out = pd.DataFrame({"families_with_outcome": rows.groupby("firm").docdb_family_id.nunique(),
                        "winner_share": rows.groupby("firm").y.mean(),
                        "relative_citations": rows.groupby("firm").fwd_relative.mean()})
    return out.reindex(firms)


def persistence(links, priority_year, firms, years):
    """Years with at least one family, first year, and the longest run of consecutive active years."""
    rows = links[links.firm.isin(firms)].assign(year=lambda d: d.docdb_family_id.map(priority_year))
    rows = rows[rows.year.between(*years)]
    out = {}
    for firm in firms:
        active = sorted(set(rows.loc[rows.firm == firm, "year"].dropna().astype(int)))
        run = best = 0
        for i, y in enumerate(active):
            run = run + 1 if i and y == active[i - 1] + 1 else 1
            best = max(best, run)
        out[firm] = {"active_years": len(active), "first_year": active[0] if active else np.nan,
                     "longest_run": best}
    return pd.DataFrame(out).T.reindex(firms)


def persistent_strengths(sub, links, firm, halves, min_families=5):
    """Subfields where the firm is specialised (RTA > 1) in BOTH halves of the recent period."""
    out = {}
    for start, end in halves:
        part = sub[sub.year.between(start, end)]
        rta, _ = specialisation(part, links, [firm], min_families)
        out[f"rta_{start}_{end}"] = rta.loc[firm]
    table = pd.DataFrame(out).dropna(how="all")
    table["persistent"] = (table > 1).all(axis=1)
    return table
