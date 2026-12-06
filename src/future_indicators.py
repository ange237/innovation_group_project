"""Step 4 · Future score: the signals of each family, the target, the recipe and the firm scores.

Pure pandas/numpy, no database: every function is checked on hand-computed examples
in tests/test_future_score.py. Section numbers refer to Prof. Ascione's
tutorial_5/50_predicting_future_value.ipynb.
"""
import numpy as np
import pandas as pd

FEATURES = ["n_inventors", "n_applicants", "academic", "family_size_pub", "pct_pub", "backward_pat",
            "backward_npl", "originality", "new_pair", "new_pair_far", "n_groups", "n_subclasses",
            "hot_subfield", "young_subfield"]

PLAIN = {   # plain-language names for charts and the deck
    "n_inventors": "inventors in the team",
    "n_applicants": "co-applicants",
    "academic": "university or public lab",
    "family_size_pub": "countries at first publication",
    "pct_pub": "international (PCT) filing",
    "backward_pat": "prior patents cited",
    "backward_npl": "scientific papers cited",
    "originality": "originality (varied prior art)",
    "new_pair": "new technology combination",
    "new_pair_far": "new combination of distant fields",
    "n_groups": "technologies covered (groups)",
    "n_subclasses": "technologies covered (subclasses)",
    "hot_subfield": "in fast-growing subfields",
    "young_subfield": "in a young subfield",
}


# ================================================================ 4.2 the family at first publication

def parse_dates(apps):
    """Filing and first-publication dates as dates; 9999-12-31 (never published) becomes missing."""
    apps = apps.copy()
    for col in ("appln_filing_date", "earliest_publn_date"):
        dates = pd.to_datetime(apps[col].astype(str).str[:10], errors="coerce", format="%Y-%m-%d")
        apps[col] = dates.where(dates.dt.year < 9999)     # recent pandas versions can read 9999-12-31 as a date
    return apps


def filed_by_first_publication(apps):
    """Applications filed by the day the family was first published (later filings would be leakage)."""
    first = apps.groupby("docdb_family_id").earliest_publn_date.min()
    t0 = apps.docdb_family_id.map(first)
    return apps[apps.appln_filing_date.notna() & (apps.appln_filing_date <= t0)]


def family_at_publication(eligible, family_ids):
    """family_size_pub: offices filed by then (WO excluded); pct_pub: a PCT request (WO) by then."""
    offices = eligible[eligible.appln_auth != "WO"].groupby("docdb_family_id").appln_auth.nunique()
    pct = eligible.appln_auth.eq("WO").groupby(eligible.docdb_family_id).any().astype(int)
    out = pd.DataFrame({"family_size_pub": offices, "pct_pub": pct}).reindex(family_ids)
    return out.fillna(0)


# ================================================================ 4.1 team and applicants

def team(persons, eligible, family_ids):
    """Inventors, applicants and academic applicant of the family, at first publication.

    persons has one row per application (counted in the database). The same person gets
    a different id at each office, so we take the LARGEST application of the family,
    not the sum, to avoid counting the same inventor twice.
    """
    rows = persons.merge(eligible[["appln_id", "docdb_family_id"]], on="appln_id")
    out = rows.groupby("docdb_family_id")[["n_inventors", "n_applicants", "academic"]].max()
    return out.reindex(family_ids).fillna(0)


# ================================================================ 4.3-4.4 prior art, science, originality

def backward(bw_pat, bw_npl, eligible, family_ids):
    """Distinct cited patents and non-patent documents of the family's applications at first publication."""
    family_of = eligible.set_index("appln_id").docdb_family_id
    pat = bw_pat.assign(docdb_family_id=bw_pat.appln_id.map(family_of)).dropna(subset=["docdb_family_id"])
    npl = bw_npl.assign(docdb_family_id=bw_npl.appln_id.map(family_of)).dropna(subset=["docdb_family_id"])
    pat["docdb_family_id"] = pat.docdb_family_id.astype("int64")
    npl["docdb_family_id"] = npl.docdb_family_id.astype("int64")
    out = pd.DataFrame({
        "backward_pat": pat.groupby("docdb_family_id").cited_pat_publn_id.nunique(),
        "backward_npl": npl.groupby("docdb_family_id").cited_npl_publn_id.nunique(),
    }).reindex(family_ids).fillna(0)
    return out, pat[["docdb_family_id", "cited_pat_publn_id"]].drop_duplicates()


def originality(family_cited, cited_subclasses, family_ids):
    """1 - sum of squared subclass shares of the cited patents (tutorial 50, 4.4).

    Each cited patent counts once, split equally over its subclasses. Missing (not 0)
    with fewer than two cited patents.
    """
    cited = cited_subclasses[["cited_pat_publn_id", "subclass"]].drop_duplicates()
    cited = cited.assign(weight=1 / cited.groupby("cited_pat_publn_id").subclass.transform("size"))
    links = family_cited.merge(cited, on="cited_pat_publn_id")
    n_cited = links.groupby("docdb_family_id").cited_pat_publn_id.nunique()
    s = links.groupby(["docdb_family_id", "subclass"]).weight.sum() / n_cited
    value = (1 - (s ** 2).groupby(level=0).sum()).where(n_cited >= 2)
    return value.reindex(family_ids)


# ================================================================ 4.5 and 4.7 technologies

def cpc_table(cpc):
    """One row per (family, CPC code): symbol without blanks, main group, subclass, section, indexing flag."""
    out = cpc[["docdb_family_id", "cpc_class_symbol"]].dropna().copy()
    out["symbol"] = out.cpc_class_symbol.astype(str).str.replace(" ", "", regex=False)
    out = out[out.symbol.str.contains("/", regex=False)].drop_duplicates(["docdb_family_id", "symbol"])
    out["group"] = out.symbol.str.split("/").str[0]
    out["subclass"] = out.symbol.str[:4]
    out["section"] = out.symbol.str[:1]
    number = pd.to_numeric(out.group.str[4:], errors="coerce")
    out["indexing"] = ~(number < 2000)           # main group 2000 and above: tags, not technologies
    return out.drop(columns="cpc_class_symbol").reset_index(drop=True)


def breadth(cpc, family_ids):
    tech = cpc[~cpc.indexing]
    out = pd.DataFrame({"n_groups": tech.groupby("docdb_family_id").group.nunique(),
                        "n_subclasses": tech.groupby("docdb_family_id").subclass.nunique()})
    return out.reindex(family_ids).fillna(0)


def group_pairs(cpc, priority_year):
    """Every pair of main groups that appear together in a family, with its first year in the sector."""
    tech = cpc[~cpc.indexing].drop_duplicates(["docdb_family_id", "group"])[["docdb_family_id", "group", "section"]]
    tech = tech[tech.docdb_family_id.isin(priority_year.index)]
    pairs = tech.merge(tech, on="docdb_family_id", suffixes=("_a", "_b"))
    pairs = pairs[pairs.group_a < pairs.group_b]
    pairs = pd.DataFrame({"docdb_family_id": pairs.docdb_family_id.to_numpy(), "a": pairs.group_a.to_numpy(),
                          "b": pairs.group_b.to_numpy(), "far": (pairs.section_a != pairs.section_b).to_numpy()})
    pairs["year"] = pairs.docdb_family_id.map(priority_year)
    pairs["first_year"] = pairs.groupby(["a", "b"]).year.transform("min")
    return pairs


def new_pairs(pairs, family_ids):
    """new_pair: the family carries a pair first seen in the sector in its own priority year."""
    new = pairs[pairs.year == pairs.first_year]
    return pd.DataFrame({"new_pair": pd.Index(family_ids).isin(new.docdb_family_id).astype(int),
                         "new_pair_far": pd.Index(family_ids).isin(new[new.far].docdb_family_id).astype(int)},
                        index=pd.Index(family_ids, name="docdb_family_id"))


def pairs_that_caught_on(pairs, since, owner=None, top=15):
    """New pairs since a year, ordered by how many sector families reused them (tutorial 50, 4.5)."""
    reuse = pairs.groupby(["a", "b"]).agg(first_year=("first_year", "first"), across_sections=("far", "first"),
                                          families_using_it=("docdb_family_id", "nunique"))
    recent = reuse[reuse.first_year >= since].sort_values(["families_using_it", "first_year"],
                                                          ascending=[False, False]).head(top)
    if owner is not None:
        first = (pairs[pairs.year == pairs.first_year].sort_values("docdb_family_id")
                 .drop_duplicates(["a", "b"]).set_index(["a", "b"]).docdb_family_id)
        recent["first_family"] = first.reindex(recent.index)
        recent["first_applicant"] = recent.first_family.map(owner)
    return recent.reset_index()


# ================================================================ hot and young subfields (added for EV charging)

def subfield_signals(cpc, priority_year, prefixes, period=3, min_base=10, young_within=3):
    """For each family, using only the years BEFORE its priority year t:

    hot_subfield   share of its sector subfields that grew faster than the whole sector:
                   families in t-period..t-1 vs t-2*period..t-period-1, relative to the sector,
                   with at least min_base families in the earlier period (Step 2 rule);
    young_subfield 1 if one of its subfields first appeared in the sector at most young_within years before t.
    Families without a sector subfield (found by keywords only) get 0 for both.
    """
    sub = cpc[cpc.symbol.str.startswith(tuple(prefixes))][["docdb_family_id", "symbol"]].drop_duplicates()
    sub = sub[sub.docdb_family_id.isin(priority_year.index)].rename(columns={"symbol": "subfield"})
    sub["year"] = sub.docdb_family_id.map(priority_year).astype(int)
    years = range(int(priority_year.min()), int(priority_year.max()) + 1)
    counts = sub.groupby(["subfield", "year"]).docdb_family_id.nunique().unstack(fill_value=0)
    counts = counts.reindex(columns=years, fill_value=0)
    sector = priority_year.value_counts().reindex(years, fill_value=0)

    def span(t, back_from, back_to):      # the years t-back_from .. t-back_to that exist in the data
        return [y for y in range(t - back_from, t - back_to + 1) if y in sector.index]

    rows = []
    for t in years:
        recent_years, past_years = span(t, period, 1), span(t, 2 * period, period + 1)
        recent, past = counts[recent_years].sum(axis=1), counts[past_years].sum(axis=1)
        s_recent, s_past = sector[recent_years].sum(), sector[past_years].sum()
        if s_past == 0 or s_recent == 0:
            hot = pd.Series(False, index=counts.index)
        else:
            relative = (recent / past.replace(0, np.nan)) / (s_recent / s_past)
            hot = (past >= min_base) & (relative > 1)
        rows.append(pd.DataFrame({"subfield": counts.index, "year": t, "hot": hot.to_numpy()}))
    hot = pd.concat(rows, ignore_index=True)
    first_seen = sub.groupby("subfield").year.min()

    sub = sub.merge(hot, on=["subfield", "year"], how="left")
    sub["young"] = sub.subfield.map(first_seen) >= sub.year - young_within
    out = pd.DataFrame({"hot_subfield": sub.groupby("docdb_family_id").hot.mean(),
                        "young_subfield": sub.groupby("docdb_family_id").young.any().astype(int)})
    return out.reindex(priority_year.index).fillna(0)


# ================================================================ 6.1-6.3 target

def forward_from_priority(families, citations, horizon, last_citation_year):
    """Citing families (not itself) first published within `horizon` years of the cited family's priority year.

    Missing when the window does not end inside the data (priority year + horizon > last year).
    """
    pairs = citations[citations.citing_family != citations.cited_family]
    priority = families.set_index("docdb_family_id").priority_year
    lag = pairs.citing_year - pairs.cited_family.map(priority)
    counts = pairs[lag.between(0, horizon)].groupby("cited_family").citing_family.nunique()
    fwd = families.docdb_family_id.map(counts).fillna(0.0)
    complete = families.priority_year + horizon <= last_citation_year
    return fwd.where(complete.to_numpy()).set_axis(families.docdb_family_id.to_numpy())


def winners(fwd, priority_year, top_share=0.20):
    """1 if strictly above the (1 - top_share) percentile of its priority year and cited at least once."""
    threshold = fwd.groupby(priority_year).transform(lambda s: s.quantile(1 - top_share))
    y = ((fwd > threshold) & (fwd >= 1)).astype(float).where(fwd.notna())
    table = pd.DataFrame({"families": fwd.groupby(priority_year).size(),
                          "threshold": fwd.groupby(priority_year).quantile(1 - top_share),
                          "winners_pct": 100 * y.groupby(priority_year).mean()})
    return y, table


def role_of(year, groups):
    for name, (a, b) in groups.items():
        if a <= year <= b:
            return name
    return "outside"


# ================================================================ 5 and 6.7 the recipe, with weights learned from the past

def linear_shap(coef, Z):
    """Exact SHAP values of a linear model in log-odds: coef_k * (z_ik - mean_k) (Lundberg & Lee, 2017)."""
    Z = np.asarray(Z, dtype=float)
    return np.asarray(coef, dtype=float) * (Z - Z.mean(axis=0))


def recipe_weights(coef, Z, features):
    """Weight of each signal = its mean |SHAP| in the logistic regression, kept only if it pushes UP.

    Signals with a negative coefficient (more of it = less chance to be a winner) get weight 0:
    a recipe adds up good signs. Returns the weights (sum 1) and the full table for the report.
    """
    importance = np.abs(linear_shap(coef, Z)).mean(axis=0)
    table = pd.DataFrame({"coefficient": coef, "mean_abs_shap": importance}, index=features)
    table["direction"] = np.select([table.coefficient > 1e-9, table.coefficient < -1e-9], ["raises", "lowers"],
                                   "no effect")
    kept = table.mean_abs_shap.where(table.coefficient > 0, 0.0)
    table["recipe_weight"] = kept / kept.sum() if kept.sum() > 0 else kept
    return table.recipe_weight, table


def recipe_score(X, weights, means):
    """Family-level recipe: weighted sum of the signals, each divided by its average (1 = average family)."""
    w = weights[weights > 0]
    scaled = X[w.index] / means[w.index].replace(0, np.nan)
    return scaled.fillna(0).mul(w).sum(axis=1)


# ================================================================ 6.6 evaluation helpers

def at_k(y, score, k):
    """precision@k and recall@k of a ranking."""
    y = np.asarray(y)
    top = y[np.argsort(-np.asarray(score), kind="stable")[:k]]
    return top.mean(), top.sum() / max(y.sum(), 1)


# ================================================================ fairness check: patent offices

def first_office(apps, main_offices):
    """The office of the family's earliest application (a national filing wins a same-day tie with WO).

    Offices outside main_offices become "other".
    """
    a = apps.dropna(subset=["appln_filing_date"]).assign(is_wo=lambda d: d.appln_auth.eq("WO"))
    a = a.sort_values(["docdb_family_id", "appln_filing_date", "is_wo", "appln_id"])
    first = a.drop_duplicates("docdb_family_id").set_index("docdb_family_id").appln_auth.astype(str).str.strip()
    return first.where(first.isin(main_offices), "other")


def quadrant_group(future, present, client=None):
    """Magic Quadrant group of each firm: the rule of Step 5 (src/quadrant.py), used by the fairness check."""
    from quadrant import quadrant_group as step5_group
    return step5_group(future, present, client)[0]


# ================================================================ 7 from patents to firms

def aggregate(scored, firms, top_decile):
    """scored: docdb_family_id, firm, value. The five aggregations of tutorial 50, section 7.

    A firm with no newest family gets 0 everywhere (it shows no sign of where it is going).
    """
    g = scored.groupby("firm").value
    out = pd.DataFrame({
        "newest_families": scored.groupby("firm").docdb_family_id.nunique(),
        "mean": g.mean(),
        "sum": g.sum(),
        "top_decile": g.apply(lambda s: (s >= top_decile).mean()),
        "max": g.max(),
        "top3": g.apply(lambda s: s.nlargest(3).mean()),
    })
    return out.reindex(firms).fillna(0)


AGG_PLAIN = {
    "mean": "average of all its new families",
    "top_decile": "share of its new families in the sector's top 10%",
    "top3": "average of its 3 best new families",
    "max": "its single best new family",
    "sum": "sum over its new families",
}


def size_dependence(agg):
    """Spearman correlation of each way of adding up with the plain number of families (1 = only size)."""
    count = agg.newest_families
    return agg.drop(columns="newest_families").corrwith(count, method="spearman")


def firm_level_check(scored, actual, firms, top_decile, min_families):
    """Test years: each aggregation of the predicted values, and the share of the firm's families that really won."""
    out = aggregate(scored, firms, top_decile).rename(columns={"newest_families": "families"})
    out["real_winner_share"] = scored.assign(y=scored.docdb_family_id.map(actual)).groupby("firm").y.mean()
    return out[out.families >= min_families]


def aggregation_diagnostics(size_corr, success_corr, limit, candidates, used):
    """Each way of adding up, next to its size dependence and its firm-level agreement with real success.

    A diagnostic only: the aggregation used is declared in the config before the test years are looked at
    (tutorial 50, section 7: "choose the aggregation that fits the client, and say why").
    """
    table = pd.DataFrame({"spearman_with_number_of_families": size_corr.reindex(candidates),
                          "spearman_with_real_success": success_corr.reindex(candidates)})
    table["size_free"] = table.spearman_with_number_of_families.abs() <= limit
    table["used"] = table.index == used
    table["meaning"] = [AGG_PLAIN[a] for a in table.index]
    return table


def bootstrap_band(scored, firms, how, average, draws, seed):
    """5th and 95th percentile of each firm's future score when its newest families are resampled.

    scored: docdb_family_id, firm, value. The average of the quadrant (the denominator of to_100) is kept
    fixed, so the band shows how much the score depends on which of the firm's families happen to be there.
    """
    rng = np.random.default_rng(seed)
    rows = {}
    for firm, values in scored.groupby("firm").value:
        v = values.to_numpy(dtype=float)
        sample = v[rng.integers(0, len(v), size=(draws, len(v)))]
        if how == "mean":
            stat = sample.mean(axis=1)
        elif how == "max":
            stat = sample.max(axis=1)
        elif how == "top3":
            stat = np.sort(sample, axis=1)[:, -3:].mean(axis=1)
        else:                       # top_decile: no band (its threshold is a property of the whole sector)
            stat = np.full(draws, np.nan)
        rows[firm] = np.percentile(100 * stat / average, [5, 95]) if average > 0 and not np.isnan(stat).all() else [np.nan, np.nan]
    return pd.DataFrame(rows, index=["p05", "p95"]).T.reindex(firms)


def to_100(values):
    """100 = the average firm of the quadrant."""
    mean = values.mean()
    return 100 * values / mean if mean > 0 else values * 0


# ================================================================ Toyota's gaps (tutorial 50, 2.3, for Step 6)

def client_gaps(subfields, links, client, newest_ids, client_ids, firms, top_n=3):
    """What each firm's newest families cover that the client covers little.

    subfields: docdb_family_id, subfield. The client's profile is all its sector families
    (client_ids); the sector profile is all sector families of the same years. A subfield is
    "thin" for the client when its share there is below the sector's share (specialisation < 1).
    overlap: cosine similarity of the firm's newest profile with the client's (1 = same technologies).
    in_client_gaps: share of the firm's newest subfield entries that fall in the client's thin subfields.
    """
    sector_share = subfields.subfield.value_counts(normalize=True)
    client_rows = subfields[subfields.docdb_family_id.isin(client_ids)]
    client_share = client_rows.subfield.value_counts(normalize=True).reindex(sector_share.index, fill_value=0)
    specialisation = client_share / sector_share
    thin = set(specialisation[specialisation < 1].index)

    new_links = links[links.docdb_family_id.isin(newest_ids)].merge(subfields, on="docdb_family_id")
    rows, profiles = [], {}
    for firm in firms:
        own = new_links[new_links.firm == firm]
        profile = own.subfield.value_counts().reindex(sector_share.index, fill_value=0)
        profiles[firm] = profile / own.docdb_family_id.nunique() if len(own) else profile
        denominator = np.linalg.norm(profile) * np.linalg.norm(client_share)
        in_gaps = own.subfield.isin(thin)
        gaps = own[in_gaps].subfield.value_counts().head(top_n)
        rows.append({"firm": firm, "newest_families_with_subfield": own.docdb_family_id.nunique(),
                     "overlap_with_client": float(profile @ client_share / denominator) if denominator else np.nan,
                     "in_client_gaps": in_gaps.mean() if len(own) else np.nan,
                     "top_gap_subfields": "; ".join(f"{s} ({n})" for s, n in gaps.items())})
    table = pd.DataFrame(rows).set_index("firm")
    table.loc[client, ["overlap_with_client", "in_client_gaps", "top_gap_subfields"]] = [np.nan, np.nan, "client"]
    shares = pd.DataFrame(profiles).T
    return table, shares, specialisation.rename("client_specialisation")
