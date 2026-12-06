"""Step 3 · Present score: the indicator calculations.

Follows Prof. Ascione's tutorial_4/40_present_value_score.ipynb, adapted to
EV charging. No database connection here, so every function can be tested
offline (tests/test_present_score.py). The PATSTAT queries are in
src/04_present_score.py.

Input tables (all one row per item, docdb_family_id as integer):
  families   docdb_family_id, priority_year, first_publn_year
  members    appln_id, docdb_family_id, appln_auth, appln_kind, granted   (PI applications)
  citations  citing_family, cited_family, citing_year                     (TLS228 pairs)
  links      docdb_family_id, firm                                        (full counting)
  cpc        docdb_family_id, subclass                                    (optional: subclass x year check)
"""
import numpy as np
import pandas as pd

INDICATORS = ["volume", "influence", "success", "globalization"]
QUADRILATERAL = {"CN", "EP", "JP", "US"}


# ================================================================ families and owners

def clean_publication_year(values):
    """PATSTAT writes 9999 for 'not published': turn it into a missing value."""
    years = pd.to_numeric(values, errors="coerce")
    return years.where(years < 9999)


def in_window(families, window):
    """The families whose priority year is inside the window (both ends included)."""
    start, end = window
    return families[families.priority_year.between(start, end)].copy()


def firm_links(family_applicants, firms, family_ids):
    """One row per (family, firm) for the scored firms, inside the window.

    Full counting, as in tutorial 40 (section 3): a family filed by two firms
    together counts for both of them.
    """
    links = family_applicants.loc[family_applicants.applicant.isin(firms)
                                  & family_applicants.family_id.isin(family_ids),
                                  ["family_id", "applicant"]]
    links = links.rename(columns={"family_id": "docdb_family_id", "applicant": "firm"}).drop_duplicates()
    links["docdb_family_id"] = links.docdb_family_id.astype("int64")
    return links.reset_index(drop=True)


def per_firm(links, family_values, firms, how="mean"):
    """Aggregate one value per family over the families of each firm (missing values are skipped)."""
    values = links.merge(family_values.rename("value"), left_on="docdb_family_id", right_index=True, how="left")
    return values.groupby("firm").value.agg(how).reindex(firms)


# ================================================================ 4. volume

def volume(links, n_window_families, firms):
    """Share of ALL the sector's families in the window held by each firm (tutorial 40, 4.1)."""
    n = links.groupby("firm").docdb_family_id.nunique().reindex(firms, fill_value=0)
    return (n / n_window_families).rename("volume")


# ================================================================ 5. influence

def forward_citations(families, citations, w, last_citation_year):
    """Citing families within w years of the cited family's first publication (tutorial 40, 5.1).

    A family citing itself is dropped. The value is missing (not zero) when the
    family's w-year window is not complete in this PATSTAT edition.
    """
    pairs = citations[citations.citing_family != citations.cited_family]
    first_publn = families.set_index("docdb_family_id").first_publn_year
    lag = pairs.citing_year - pairs.cited_family.map(first_publn)
    counts = pairs[lag.between(0, w)].groupby("cited_family").citing_family.nunique()
    fwd = families.docdb_family_id.map(counts).fillna(0.0)
    complete = (families.first_publn_year + w) <= last_citation_year
    return fwd.where(complete).set_axis(families.docdb_family_id.to_numpy())


def normalise_by_cohort(values, cohort):
    """Each family's value divided by the mean of the families of the same priority year.

    1 = cited as much as the average family of the sector filed in the same year.
    """
    mean = values.groupby(cohort.to_numpy()).transform("mean")
    return (values / mean).where(mean > 0, 0.0).where(values.notna())


def normalise_by_subclass_and_year(values, priority_year, cpc, min_cohort=5):
    """Influence compared within the same CPC subclass AND priority year (kickoff suggestion), used as a
    robustness check of the priority-year normalisation.

    values: one value per family (index = docdb_family_id), e.g. 5-year forward citations.
    For each (subclass, year) cohort the mean value of its families is computed; a family's
    normalised value is the average, over its subclasses, of value / cohort mean. Cohorts with
    fewer than min_cohort families, or whose mean is 0, are not used. Missing values stay missing.
    """
    v = values.dropna().rename("value")
    pairs = cpc[["docdb_family_id", "subclass"]].drop_duplicates()
    pairs = pairs[pairs.docdb_family_id.isin(v.index)]
    pairs = pairs.assign(value=pairs.docdb_family_id.map(v),
                         year=pairs.docdb_family_id.map(priority_year))
    cohort = pairs.groupby(["subclass", "year"]).value
    pairs["mean"] = cohort.transform("mean")
    pairs["size"] = cohort.transform("size")
    usable = pairs[(pairs["size"] >= min_cohort) & (pairs["mean"] > 0)]
    norm = (usable.value / usable["mean"]).groupby(usable.docdb_family_id).mean()
    return norm.reindex(values.index)


def shared_portfolio(links, firms, threshold=0.8):
    """For each firm: the other scored firm that co-owns the largest share of its families.

    A share above threshold means the two firms file almost everything together (e.g. Kia and
    Hyundai): on the quadrant they are largely the same portfolio, shown twice.
    """
    own = links.groupby("firm").docdb_family_id.apply(set)
    rows = []
    for f in firms:
        fams = own.get(f, set())
        best, share = "", 0.0
        for g in firms:
            if g == f or not fams:
                continue
            s = len(fams & own.get(g, set())) / len(fams)
            if s > share:
                best, share = g, s
        rows.append((f, best if share >= threshold else "", share))
    out = pd.DataFrame(rows, columns=["firm", "shares_portfolio_with", "max_shared_family_share"]).set_index("firm")
    return out


# ================================================================ 6-7. success and globalization

def national_members(members):
    """Applications that are protection in a country: no PCT requests (WO), no translations of EP patents (kind T)."""
    office = members.appln_auth.fillna("").astype(str).str.strip()
    kind = members.appln_kind.fillna("").astype(str).str.strip()
    out = members[(office != "WO") & (kind != "T")].copy()
    out["appln_auth"] = office[out.index]
    out["is_granted"] = out.granted.fillna("").astype(str).str.strip().eq("Y")
    return out


def success_members(national):
    """The applications that count for success: in a family with an EP application, the German (DE)
    application is left out.

    Until 2023 German law did not let a German and a European patent for the same invention both
    stay in force in Germany, so German applicants routinely let the DE filing lapse once the EP
    application covers Germany. Counting those DE filings as failures would penalise German firms.
    """
    has_ep = national.groupby("docdb_family_id").appln_auth.transform(lambda offices: offices.eq("EP").any())
    return national[~(national.appln_auth.eq("DE") & has_ep)]


def family_success(national):
    """For each family: share of its national applications that are granted (tutorial 40, 6.2)."""
    return national.groupby("docdb_family_id").is_granted.mean()


def shrink(firm_means, firm_counts, target, k):
    """Pull the averages of small portfolios toward the sector average (a design choice of ours,
    not in tutorial 40; the ranking without it is one of the robustness checks).

    (n * firm mean + k * sector mean) / (n + k): a firm with k families counts half its own value
    and half the average; with many families it keeps its own value. k = 0 changes nothing.
    Firms below the minimum portfolio of config/present_score.yaml (min_families) are not scored at
    all, so this only moderates the firms with a few dozen families.
    """
    n = firm_counts.fillna(0)
    own = firm_means.fillna(target)
    return (n * own + k * target) / (n + k) if k > 0 else firm_means.copy()


def offices_per_family(national, family_ids):
    """For each family: number of distinct offices; EP counts as one office (tutorial 40, 7.1)."""
    return national.groupby("docdb_family_id").appln_auth.nunique().reindex(family_ids).fillna(1.0)


def quadrilateral(national, family_ids):
    """1 if the family was filed in China, Europe, Japan AND the US (tutorial 40, 7.3)."""
    quad = national.groupby("docdb_family_id").appln_auth.agg(lambda offices: QUADRILATERAL.issubset(set(offices)))
    return quad.reindex(family_ids, fill_value=False).astype(float)


def ep_success(national, links, firms, min_applications):
    """Check on success: share of the firm's EP applications granted (tutorial 40, 6.1).

    Blank when the firm has fewer than min_applications EP applications.
    """
    ep = national[national.appln_auth.eq("EP")].merge(links, on="docdb_family_id")
    rate = ep.groupby("firm").is_granted.mean().reindex(firms)
    count = ep.groupby("firm").appln_id.nunique().reindex(firms, fill_value=0)
    return rate.where(count >= min_applications), count


# ================================================================ window check

def window_check_table(families, members, citations, w, last_citation_year):
    """One row per priority year: how 'finished' the data are (tutorial 40, section 2.1)."""
    national = national_members(members)
    fam = families.set_index("docdb_family_id")
    has_grant = national.groupby("docdb_family_id").is_granted.any().reindex(fam.index, fill_value=False)
    fwd = forward_citations(families, citations, w, last_citation_year)
    data = pd.DataFrame({"priority_year": fam.priority_year,
                         "has_grant": has_grant.astype(float),
                         "complete_citation_window": fam.first_publn_year.add(w).le(last_citation_year).astype(float),
                         f"fwd{w}": fwd.reindex(fam.index)})
    national_year = national.merge(fam.priority_year, left_on="docdb_family_id", right_index=True)
    ep_year = national_year[national_year.appln_auth.eq("EP")]
    table = data.groupby("priority_year").agg(families=("has_grant", "size"),
                                              families_with_a_grant_pct=("has_grant", "mean"),
                                              complete_citation_window_pct=("complete_citation_window", "mean"),
                                              **{f"mean_fwd{w}": (f"fwd{w}", "mean")})
    table["national_applications_granted_pct"] = national_year.groupby("priority_year").is_granted.mean()
    table["ep_applications_granted_pct"] = ep_year.groupby("priority_year").is_granted.mean()
    for col in [c for c in table.columns if c.endswith("_pct")]:
        table[col] = 100 * table[col]
    return table.reset_index()


def suggest_window_end(table, reference=(2010, 2015), tolerance=0.9):
    """A SUGGESTION only: the last year whose grant share is at least 90% of its 2010-2015 level.

    The team decides the window by looking at the chart; this number is a starting point.
    """
    col = "families_with_a_grant_pct"
    level = table.loc[table.priority_year.between(*reference), col].mean()
    ok = table[(table.priority_year >= reference[0]) & (table[col] >= tolerance * level)]
    if ok.empty:
        return None
    years = ok.priority_year.sort_values().to_list()
    end = years[0]
    for year in years[1:]:          # stop at the first gap: the drop
        if year != end + 1:
            break
        end = year
    return int(end)


# ================================================================ 8. one ranking

def positions(table):
    """1 = best firm on each indicator; a missing value goes to the bottom."""
    return table.rank(ascending=False, method="min", na_option="bottom")


def combine(table, weights, method, rrf_c):
    """One score per firm, higher = better (tutorial 40, section 8.5).

    'rrf':  100 * sum_k w_k (c+1)/(c+position)   (100 = first on every indicator)
    'mean': 100 * sum_k w_k x/mean(x)            (100 = the average firm)
    """
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    t = table[w.index]
    if method == "rrf":
        return 100 * (w * (rrf_c + 1) / (rrf_c + positions(t))).sum(axis=1)
    if method == "mean":
        return 100 * (t / t.mean() * w).fillna(0.0).sum(axis=1)
    raise ValueError("method must be 'rrf' or 'mean'")


def contributions(table, weights, method, rrf_c):
    """Points that each indicator gives to each firm's score (the bars of the score chart)."""
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    t = table[w.index]
    if method == "rrf":
        return 100 * w * (rrf_c + 1) / (rrf_c + positions(t))
    return 100 * (t / t.mean() * w).fillna(0.0)


def final_rank(scores):
    """From scores to the ranking: 1 = best firm."""
    return scores.rank(ascending=False, method="min").astype(int)


def weight_schemes(weights):
    """Our weights plus the alternatives of tutorial 40, section 9."""
    schemes = {"ours": dict(weights), "equal": {k: 1 for k in INDICATORS},
               "size first": {"volume": 0.40, "globalization": 0.25, "influence": 0.20, "success": 0.15},
               "impact first": {"influence": 0.40, "globalization": 0.25, "success": 0.20, "volume": 0.15}}
    for k in INDICATORS:
        schemes[f"without {k}"] = {j: 1 for j in INDICATORS if j != k}
    return schemes


def robustness(table, weights, method, rrf_c):
    """Rank of every firm under each weighting scheme, and its Spearman correlation with ours."""
    ranks = pd.DataFrame({name: final_rank(combine(table, w, method, rrf_c))
                          for name, w in weight_schemes(weights).items()})
    other = "mean" if method == "rrf" else "rrf"
    ranks[f"ours, {other} method"] = final_rank(combine(table, weights, other, rrf_c))
    corr = ranks.corr(method="spearman")["ours"].drop("ours").rename("spearman_with_ours")
    return ranks, corr
