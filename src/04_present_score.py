"""Step 3 · Present score of the firms screened in Step 2.

Follows Prof. Ascione's tutorial_4/40_present_value_score.ipynb, adapted to EV charging:
four indicators (volume, influence, success, globalization), combined into one
ranking, then tested for robustness. Settings: config/present_score.yaml.

Run from the project root, after 01_extract.py, 02_clean.py and landscape.py:

    python src/04_present_score.py extract
        PATSTAT queries (database named in config/sector.yaml, PROD for final numbers).
        Saves the data in outputs/step3/cache/ and draws 01_window_check.png,
        the chart used to choose the scoring window.

    python src/04_present_score.py score
        No database needed: scores the firms with the window of config/present_score.yaml.

    python src/04_present_score.py score --start 2012 --end 2019
        Same, trying another window without editing the config.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")   # scripts run in a terminal: save figures to files, no windows

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import yaml

import present_indicators as pi
from settings import ENV, IPR_TYPE, LAST_COMPLETE_YEAR, OUTPUT_DIR, ROOT, STEP0_DIR

STEP3_DIR = OUTPUT_DIR / "step3"
CACHE_DIR = STEP3_DIR / "cache"
CONFIG_PATH = ROOT / "config" / "present_score.yaml"
CFG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["present_score"]
# The extract depends on these files: if one changes, the cache is out of date.
EXTRACT_SOURCES = ["config/sector.yaml", "src/patstat_queries.py", "src/settings.py", "src/04_present_score.py"]

NAVY, ORANGE, BLUE, GREY, MID, LIGHT = "#002B49", "#EF7B00", "#4F7CA3", "#4A5A6A", "#8A9AAB", "#D9E1E8"
COLOURS = {"influence": NAVY, "globalization": MID, "success": BLUE, "volume": ORANGE}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(df, name, index=True):
    df.to_csv(STEP3_DIR / name, index=index)
    print("table saved: ", STEP3_DIR / name)


def save_figure(fig, name):
    fig.savefig(STEP3_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figure saved:", STEP3_DIR / name)


# ================================================================ extract (PATSTAT)

def extract():
    """Four queries on the sector families up to the last complete year; cached for 'score'."""
    from sqlalchemy import case, func
    from epo.tipdata.patstat.database.models import TLS201_APPLN, TLS228_DOCDB_FAM_CITN
    from patstat_queries import SECTOR_SCOPES, db, patstat

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    scope = next(s for s in SECTOR_SCOPES if s.level == "family").sq
    in_years = scope.c.year <= LAST_COMPLETE_YEAR          # 2023-2025 can never be scored
    sector_family_ids = db.query(scope.c.unit_id).filter(in_years).subquery().select()

    print("\n=== 1/4 Sector families: priority year and first publication ===")
    published = case((TLS201_APPLN.earliest_publn_year < 9999, TLS201_APPLN.earliest_publn_year), else_=None)
    q = (db.query(scope.c.unit_id.label("docdb_family_id"), scope.c.year.label("priority_year"),
                  func.min(published).label("first_publn_year"))
         .join(TLS201_APPLN, TLS201_APPLN.docdb_family_id == scope.c.unit_id)
         .filter(in_years)
         .group_by(scope.c.unit_id, scope.c.year))
    families = patstat.df(q)
    families["first_publn_year"] = pi.clean_publication_year(families.first_publn_year)
    print(f"{len(families):,} families, priority years {families.priority_year.min()}-{families.priority_year.max()}")

    print("\n=== 2/4 Their applications: office, kind, granted ===")
    q = (db.query(TLS201_APPLN.appln_id, TLS201_APPLN.docdb_family_id, TLS201_APPLN.appln_auth,
                  TLS201_APPLN.appln_kind, TLS201_APPLN.granted)
         .filter(TLS201_APPLN.docdb_family_id.in_(sector_family_ids), TLS201_APPLN.ipr_type == IPR_TYPE))
    members = patstat.df(q).drop_duplicates("appln_id")
    print(f"{len(members):,} applications (patents of invention)")

    print("\n=== 3/4 Forward citations between families (TLS228) ===")
    pairs = (db.query(TLS228_DOCDB_FAM_CITN.docdb_family_id.label("citing_family"),
                      TLS228_DOCDB_FAM_CITN.cited_docdb_family_id.label("cited_family"))
             .filter(TLS228_DOCDB_FAM_CITN.cited_docdb_family_id.in_(sector_family_ids))
             .distinct().subquery())
    citing_ids = db.query(pairs.c.citing_family).subquery().select()
    citing_year = (db.query(TLS201_APPLN.docdb_family_id.label("family"),
                            func.min(TLS201_APPLN.earliest_publn_year).label("citing_year"))
                   .filter(TLS201_APPLN.docdb_family_id.in_(citing_ids), TLS201_APPLN.earliest_publn_year < 9999)
                   .group_by(TLS201_APPLN.docdb_family_id).subquery())
    q = (db.query(pairs.c.citing_family, pairs.c.cited_family, citing_year.c.citing_year)
         .outerjoin(citing_year, citing_year.c.family == pairs.c.citing_family))
    citations = patstat.df(q)
    citations["citing_year"] = pd.to_numeric(citations.citing_year, errors="coerce")
    print(f"{len(citations):,} citing-cited pairs from {citations.citing_family.nunique():,} citing families")

    print("\n=== 4/4 CPC subclasses of each family (TLS224), for the subclass x year check ===")
    from epo.tipdata.patstat.database.models import TLS224_APPLN_CPC
    q = (db.query(TLS201_APPLN.docdb_family_id,
                  func.substr(func.replace(TLS224_APPLN_CPC.cpc_class_symbol, " ", ""), 1, 4).label("subclass"))
         .join(TLS224_APPLN_CPC, TLS224_APPLN_CPC.appln_id == TLS201_APPLN.appln_id)
         .filter(TLS201_APPLN.docdb_family_id.in_(sector_family_ids), TLS201_APPLN.ipr_type == IPR_TYPE)
         .distinct())
    cpc = patstat.df(q).drop_duplicates()
    print(f"{len(cpc):,} (family, CPC subclass) pairs")

    for name, table in [("families", families), ("members", members), ("citations", citations), ("cpc", cpc)]:
        table.to_pickle(CACHE_DIR / f"{name}.pkl")
    by_year = citations.citing_year.value_counts().sort_index()
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "environment": ENV,
                "last_complete_year": LAST_COMPLETE_YEAR,
                "rows": {"families": len(families), "members": len(members), "citations": len(citations),
                         "cpc": len(cpc)},
                "citing_families_by_first_publication_year": {str(int(k)): int(v) for k, v in by_year.items()},
                "source_sha256": {p: sha256(ROOT / p) for p in EXTRACT_SOURCES},
                "cache_sha256": {f"{n}.pkl": sha256(CACHE_DIR / f"{n}.pkl") for n in ("families", "members", "citations", "cpc")}}
    (CACHE_DIR / "extract_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nCitations by first-publication year of the CITING family (the last full year is the limit):")
    print(by_year.loc[by_year.index >= LAST_COMPLETE_YEAR - 2].astype(int).to_string())
    print(f"config last_citation_year = {CFG['last_citation_year']}: change it if the last full year above differs.")
    window_check(families, members, citations)
    print("\nExtract done. Look at outputs/step3/01_window_check.png, then choose the window.")


def window_check(families, members, citations):
    """Chart and table to choose the scoring window (tutorial 40, section 2.1)."""
    w, last = CFG["citation_window"], CFG["last_citation_year"]
    table = pi.window_check_table(families, members, citations, w, last)
    save_csv(table.round(2), "window_check.csv", index=False)
    suggestion = pi.suggest_window_end(table)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(table.priority_year, table.families_with_a_grant_pct, marker="o", color=NAVY,
            label="families with at least one granted patent (%)")
    ax.plot(table.priority_year, table.national_applications_granted_pct, marker="o", color=BLUE,
            label="national applications granted (%)")
    ax.plot(table.priority_year, table.complete_citation_window_pct, marker="s", color=ORANGE, ls="--",
            label=f"families with a complete {w}-year citation window (%)")
    if suggestion:
        ax.axvline(suggestion + 0.5, color=GREY, ls=":", lw=1.2)
        ax.text(suggestion + 0.6, 5, f"suggested end: {suggestion}", color=GREY, fontsize=9)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set(ylim=(0, 100), xlabel="priority year (earliest filing)", ylabel="%",
           title="EV charging: recent patents are not granted or cited YET. Score only the years before the drop")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.grid(alpha=0.2)
    save_figure(fig, "01_window_check.png")

    shown = table[table.priority_year >= 2008].set_index("priority_year")
    cols = ["families", "families_with_a_grant_pct", "national_applications_granted_pct",
            "ep_applications_granted_pct", "complete_citation_window_pct"]
    print("\n", shown[cols].round(1).to_string())
    if suggestion:
        print(f"\nSuggested end of the window: {suggestion} (a starting point: decide by looking at the chart).")


def load_cache():
    """Read the cached extract and refuse it if the sector definition changed since."""
    manifest_path = CACHE_DIR / "extract_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Run python src/04_present_score.py extract first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative in ("config/sector.yaml", "src/patstat_queries.py", "src/settings.py"):
        if sha256(ROOT / relative) != manifest["source_sha256"][relative]:
            raise ValueError(f"{relative} changed after the extract: rerun 'extract'.")
    for name, expected in manifest["cache_sha256"].items():
        if sha256(CACHE_DIR / name) != expected:
            raise ValueError(f"cache/{name} changed after the extract: rerun 'extract'.")
    cpc = pd.read_pickle(CACHE_DIR / "cpc.pkl") if (CACHE_DIR / "cpc.pkl").is_file() else None
    if cpc is None:
        print("NOTE: no cpc.pkl in the cache (older extract): the CPC subclass x year check is skipped. "
              "Rerun 'extract' to get it.")
    return (pd.read_pickle(CACHE_DIR / "families.pkl"), pd.read_pickle(CACHE_DIR / "members.pkl"),
            pd.read_pickle(CACHE_DIR / "citations.pkl"), cpc, manifest)


def load_step0_and_shortlist(window):
    """Step 0 owners of each family (same names as Step 2), the Step 2 shortlist and the broad pool.

    The firms scored are exactly the Step 2 shortlist (outputs/step2/q4_player_screening.csv): the rule is
    in config/sector.yaml, step2, and no firm is added by hand. The broad pool (a robustness check) is every
    company of outputs/step2/q2_applicant_summary.csv with at least min_families families in the window.
    """
    handoff = STEP0_DIR / "sector_family_applicants.csv"
    handoff_manifest = STEP0_DIR / "handoff_manifest.json"
    if not handoff.is_file() or not handoff_manifest.is_file():
        raise FileNotFoundError("Run 01_extract.py, 02_clean.py and landscape.py before Step 3.")
    if sha256(handoff) != json.loads(handoff_manifest.read_text(encoding="utf-8"))["applicants_sha256"]:
        raise ValueError("outputs/step0/sector_family_applicants.csv changed after 02_clean.py: rerun Step 0.")
    family_applicants = pd.read_csv(handoff)
    shortlist_path, summary_path = ROOT / CFG["shortlist_file"], ROOT / CFG["applicant_summary_file"]
    step2_manifest = shortlist_path.parent / "step2_run_manifest.json"
    if not shortlist_path.is_file() or not summary_path.is_file() or not step2_manifest.is_file():
        raise FileNotFoundError(f"{CFG['shortlist_file']} not found: run python src/landscape.py first.")
    screen = json.loads(step2_manifest.read_text(encoding="utf-8")).get("screen", {})
    if tuple(screen.get("present_window", ())) != tuple(window):
        raise ValueError(f"The Step 2 screen used the window {screen.get('present_window')}, Step 3 scores "
                         f"{list(window)}: set the same years in config/sector.yaml (step2.screen_present_window) "
                         "and config/present_score.yaml (window), then rerun landscape.py.")
    shortlist = pd.read_csv(shortlist_path)
    firms = list(dict.fromkeys(shortlist.clean_name))
    if CFG["client"] not in firms:
        raise ValueError(f"The client {CFG['client']} is not in {CFG['shortlist_file']}: rerun landscape.py.")
    unknown = [f for f in firms if f not in set(family_applicants.applicant)]
    if unknown:
        raise ValueError(f"Not found among the Step 0 applicant names: {unknown}")
    summary = pd.read_csv(summary_path, usecols=["clean_name", "is_recorded_company"])
    companies = set(summary.loc[summary.is_recorded_company.astype(bool), "clean_name"])
    return family_applicants, shortlist, firms, companies


def firm_indicators(links, firms, fam_values, n_window_families, w, success_col, k):
    """The four indicators of each firm (tutorial 40, sections 4-7); averages pulled toward the sector average
    when the portfolio is small (k, see present_indicators.shrink)."""
    table = pd.DataFrame(index=pd.Index(firms, name="firm"))
    table["families_in_window"] = links.groupby("firm").docdb_family_id.nunique().reindex(firms, fill_value=0)
    table["volume"] = pi.volume(links, n_window_families, firms)
    for name, values in [("influence", fam_values[f"fwd{w}_norm"]), ("success", fam_values[success_col]),
                         ("globalization", fam_values.offices)]:
        own = pi.per_firm(links, values, firms)
        count = pi.per_firm(links, values.notna().astype(float), firms, how="sum")
        table[f"{name}_unadjusted"] = own
        table[f"{name}_families_used"] = count
        table[name] = pi.shrink(own, count, float(values.mean()), k)
    return table


# ================================================================ score (no database)

def score(window):
    STEP3_DIR.mkdir(parents=True, exist_ok=True)
    families, members, citations, cpc, extract_manifest = load_cache()
    family_applicants, shortlist, firms, companies = load_step0_and_shortlist(window)
    start, end = window
    if not (families.priority_year.min() <= start <= end <= LAST_COMPLETE_YEAR):
        raise ValueError(f"The window must lie inside {families.priority_year.min()}-{LAST_COMPLETE_YEAR}.")
    weights = {k: float(v) for k, v in CFG["weights"].items()}
    if set(weights) != set(pi.INDICATORS) or not np.isclose(sum(weights.values()), 1):
        raise ValueError("config weights: one value for each of the four indicators, summing to 1.")
    method, w, last = CFG["method"], CFG["citation_window"], CFG["last_citation_year"]
    min_families, k = int(CFG["min_families"]), float(CFG.get("small_portfolio_k", 0))

    window_fams = pi.in_window(families, window).reset_index(drop=True)
    ids = window_fams.docdb_family_id.to_numpy()
    links = pi.firm_links(family_applicants, firms, ids)
    n_fams = links.groupby("firm").docdb_family_id.nunique().reindex(firms, fill_value=0)
    scored = [f for f in firms if n_fams[f] >= min_families]
    not_scored = [f for f in firms if f not in scored]
    rrf_c = len(scored)                              # tutorial 40: c = number of firms ranked
    print(f"\nWindow {start}-{end}: {len(window_fams):,} sector families; "
          f"{links.docdb_family_id.nunique():,} of them owned by the {len(firms)} screened firms")
    if not_scored:
        print(f"Not scored (fewer than {min_families} families in the window, tutorial 40 MIN_FAMILIES): "
              + ", ".join(f"{f} ({n_fams[f]})" for f in not_scored) + ". They keep a future score (Step 4).")

    # ---------------------------------------------------------------- the four indicators, family by family
    national = pi.national_members(members[members.docdb_family_id.isin(ids)])
    fam_values = pd.DataFrame(index=pd.Index(ids, name="docdb_family_id"))
    for years in sorted({3, 5, 7, w}):
        fwd = pi.forward_citations(window_fams, citations, years, last)
        fam_values[f"fwd{years}"] = fwd.values
        fam_values[f"fwd{years}_norm"] = pi.normalise_by_cohort(fwd, window_fams.priority_year).values
    fam_values["success_raw"] = pi.family_success(pi.success_members(national)).reindex(ids)
    fam_values["success_rel"] = pi.normalise_by_cohort(fam_values.success_raw, window_fams.priority_year).values
    fam_values["offices"] = pi.offices_per_family(national, ids)
    fam_values["quadrilateral"] = pi.quadrilateral(national, ids)
    success_col = "success_rel" if CFG.get("success_relative_to_year", False) else "success_raw"

    # ---------------------------------------------------------------- per firm
    table = firm_indicators(links, firms, fam_values, len(window_fams), w, success_col, k)
    table["present_status"] = np.where(table.index.isin(scored), "scored",
                                       f"not scored: fewer than {min_families} families in {start}-{end}")
    if cpc is not None:     # influence compared within CPC subclass x priority year (kickoff suggestion), as a check
        fwd5 = fam_values["fwd5"]
        prio = window_fams.set_index("docdb_family_id").priority_year
        fam_values["fwd5_norm_cpc_year"] = pi.normalise_by_subclass_and_year(
            fwd5, prio, cpc, int(CFG.get("cpc_cohort_min_families", 5)))
        values = fam_values.fwd5_norm_cpc_year
        own = pi.per_firm(links, values, firms)
        count = pi.per_firm(links, values.notna().astype(float), firms, how="sum")
        table["influence_5y_cpc_year"] = pi.shrink(own, count, float(values.mean()), k)
    # firms that file almost everything together (Hyundai and Kia)
    table = table.join(pi.shared_portfolio(links, firms, float(CFG.get("shared_portfolio_threshold", 0.8))))
    # refinements and checks, shown next to the score (tutorial 40: 5.2, 6.1, 6.2, 7.3)
    for years in sorted({3, 5, 7} - {w}):
        table[f"influence_{years}y"] = pi.per_firm(links, fam_values[f"fwd{years}_norm"], firms)
        table[f"share_families_complete_{years}y"] = pi.per_firm(links, fam_values[f"fwd{years}"].notna().astype(float), firms)
    table["success_raw_share"] = pi.per_firm(links, fam_values.success_raw, firms)
    table["success_ep_only"], table["ep_applications"] = pi.ep_success(national, links, firms, CFG["min_ep_applications"])
    table["quadrilateral_share"] = pi.per_firm(links, fam_values.quadrilateral, firms)
    table["first_year_in_window"] = links.merge(window_fams, on="docdb_family_id").groupby("firm").priority_year.min().reindex(firms)
    table["step2_reason"] = table.index.map(shortlist.set_index("clean_name").screening_reason)
    table["role"] = np.where(table.index == CFG["client"], "client (benchmark)", "candidate")

    # ---------------------------------------------------------------- one ranking, of the scored firms only
    basics = table.loc[scored, pi.INDICATORS]
    table["score"] = pi.combine(basics, weights, method, rrf_c)
    table["rank"] = pi.final_rank(table.score.dropna()).reindex(table.index).astype("Int64")
    for indicator, position in pi.positions(basics).astype(int).items():
        table[f"position_{indicator}"] = position.reindex(table.index).astype("Int64")
    table = table.sort_values(["rank", "families_in_window"], ascending=[True, False], na_position="last")
    ranks, corr = pi.robustness(basics, weights, method, rrf_c)
    if w != 5 or success_col != "success_raw":    # the tutorial's strict version as one more check
        strict = basics.assign(influence=table.get("influence_5y", basics.influence).reindex(basics.index),
                               success=table.success_raw_share.reindex(basics.index))
        label = "strict: 5-year citations, raw grant share"
        ranks[label] = pi.final_rank(pi.combine(strict, weights, method, rrf_c))
        corr[label] = ranks[label].corr(ranks["ours"], method="spearman")
    if "influence_5y_cpc_year" in table:
        label = "influence: 5-year citations, CPC subclass x year"
        ranks[label] = pi.final_rank(pi.combine(basics.assign(influence=table.influence_5y_cpc_year.reindex(basics.index)),
                                                weights, method, rrf_c))
        corr[label] = ranks[label].corr(ranks["ours"], method="spearman")
    if k > 0:                                     # without the small-portfolio adjustment
        raw = basics.assign(**{c: table[f"{c}_unadjusted"].reindex(basics.index)
                               for c in ("influence", "success", "globalization")})
        label = "no small-portfolio adjustment"
        ranks[label] = pi.final_rank(pi.combine(raw, weights, method, rrf_c))
        corr[label] = ranks[label].corr(ranks["ours"], method="spearman")
    # broad reference pool: the same score computed among ALL companies with enough families in the window,
    # so that the set of screened firms cannot move a firm's position
    pool_counts = family_applicants[family_applicants.family_id.isin(ids)].groupby("applicant").family_id.nunique()
    pool = sorted(set(pool_counts.index[pool_counts >= min_families]) & companies | set(scored))
    pool_links = pi.firm_links(family_applicants, pool, ids)
    pool_table = firm_indicators(pool_links, pool, fam_values, len(window_fams), w, success_col, k)
    pool_score = pi.combine(pool_table[pi.INDICATORS], weights, method, len(pool))
    table["rank_among_all_companies"] = pi.final_rank(pool_score).reindex(table.index).astype("Int64")
    label = f"reference pool: all {len(pool)} companies with >= {min_families} families"
    ranks[label] = pi.final_rank(pool_score.reindex(scored))
    corr[label] = ranks[label].corr(ranks["ours"], method="spearman")
    ranks = ranks.loc[[f for f in table.index if f in scored]]
    top5 = [f for f in ranks.index if (ranks.loc[f] <= 5).all()]

    save_csv(table, "present_score.csv")
    save_csv(ranks, "robustness_ranks.csv")
    save_csv(corr.to_frame(), "robustness_correlations.csv")
    save_csv(fam_values.join(window_fams.set_index("docdb_family_id")).sort_index(), "family_indicators.csv")
    charts(table.loc[ranks.index], basics, weights, method, rrf_c, window)
    run = {"created_utc": datetime.now(timezone.utc).isoformat(), "window": [int(start), int(end)],
           "firms_screened": firms, "firms_scored": scored, "not_scored_too_few_families": not_scored,
           "client": CFG["client"], "method": method, "rrf_c": rrf_c, "weights": weights,
           "citation_window": w, "last_citation_year": last, "success": success_col,
           "success_rule": "DE application ignored when the family has an EP application",
           "min_families": min_families, "small_portfolio_k": k,
           "shared_portfolios": {f: table.loc[f, "shares_portfolio_with"] for f in table.index
                                 if table.loc[f, "shares_portfolio_with"]},
           "cpc_subclass_year_check": "influence_5y_cpc_year" in table,
           "reference_pool_companies": len(pool),
           "families_in_window": int(len(window_fams)),
           "extract": {key: extract_manifest[key] for key in ("created_utc", "environment", "rows")},
           "config_sha256": sha256(CONFIG_PATH), "always_top5_across_weightings": top5}
    (STEP3_DIR / "score_manifest.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    report(table, corr, top5, window, method, not_scored)


# Chart labels only: long names shortened so they are not cut off (the data keep the full names)
DISPLAY_NAMES = {"BOZHON PRECISION INDUSTRY TECHNOLOGY": "BOZHON PRECISION",
                 "CHINA SOUTHERN POWER GRID": "CHINA SOUTHERN GRID"}


def short(name, n=24):
    """Readable chart label: title case, but short words (BYD, LG, BMW, FAW, CN) stay in capitals."""
    words = [w if len(w.strip("()")) <= 3 or w in {"CATL", "NIO", "BYD", "BMW", "FAW", "LG", "GE", "ABB", "TDK"} else w.title() for w in DISPLAY_NAMES.get(str(name), str(name)).split()]
    return " ".join(words)[:n]


def charts(table, basics, weights, method, rrf_c, window):
    """02: what makes each score; 03: leaderboard of positions (tutorial 40, section 8)."""
    order = table.index[::-1]                                     # best at the top
    parts = pi.contributions(basics, weights, method, rrf_c).loc[order]
    labels = [short(f) + ("  (client)" if f == CFG["client"] else "") for f in order]
    fig, ax = plt.subplots(figsize=(11, 0.38 * len(order) + 1.6))
    left = np.zeros(len(order))
    for k in sorted(weights, key=weights.get, reverse=True):
        ax.barh(labels, parts[k].values, left=left, color=COLOURS[k], label=f"{k} ({weights[k]:.0%})")
        left += parts[k].values
    for y, x in enumerate(left):
        ax.text(x, y, f" {x:.0f}", va="center", fontsize=8, color=GREY)
    scale = "100 = first on every indicator" if method == "rrf" else "100 = average firm"
    ax.set(xlabel=f"present score ({method.upper()}, {scale})",
           title=f"Present score of the screened firms, priority years {window[0]}-{window[1]}")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    for tick in ax.get_yticklabels():
        if "(client)" in tick.get_text():
            tick.set_color(ORANGE)
    save_figure(fig, "02_present_score.png")

    pos = pi.positions(basics).loc[table.index]
    shown = basics.loc[table.index].rank(ascending=False, method="first", na_option="bottom")
    fig, ax = plt.subplots(figsize=(13, 0.42 * len(pos) + 1.4))
    palette = plt.get_cmap("tab20")
    for i, f in enumerate(pos.index):
        colour = palette(i % 20)
        ax.plot(range(4), shown.loc[f, pi.INDICATORS], color=colour, lw=1, alpha=0.6, zorder=1)
        for j, k in enumerate(pi.INDICATORS):
            ax.text(j, shown.loc[f, k], short(f, 18), ha="center", va="center", fontsize=7, zorder=2,
                    color="white" if f == CFG["client"] else NAVY,
                    bbox=dict(boxstyle="round,pad=0.25", fc=ORANGE if f == CFG["client"] else colour, ec="none"))
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(len(pos) + 0.6, 0.4)
    ax.set_xticks(range(4), [k.capitalize() for k in pi.INDICATORS], fontsize=11)
    ax.xaxis.tick_top()
    ax.set_ylabel("position (1 = best)")
    ax.spines[:].set_visible(False)
    ax.set_title("Leaderboard: the position of each firm on each indicator", pad=26)
    save_figure(fig, "03_leaderboard.png")


def report(table, corr, top5, window, method, not_scored):
    """The summary to copy back into the chat."""
    view = table[["rank", "role", "families_in_window", "volume", "influence", "success", "globalization", "score"]].copy()
    view["volume"] = (100 * view.volume).round(2)
    view[["influence", "success", "globalization", "score"]] = view[["influence", "success", "globalization", "score"]].round(2)
    view.index = [short(f, 30) for f in view.index]
    print(f"\n=== PRESENT SCORE · window {window[0]}-{window[1]} · method {method} ===")
    print("volume in % of the sector's families; influence and success: 1 = average family of the same year;"
          " globalization: offices per family")
    print(view.to_string())
    if not_scored:
        print(f"\nNot scored (too few families in the window): {', '.join(not_scored)}. Step 4 still scores their"
              " newest families; Step 5 shows them beside the quadrant.")
    print("\nRobustness: Spearman correlation of each alternative ranking with ours (1 = same order)")
    print(corr.round(2).to_string())
    print("\nFirms in the top 5 under EVERY weighting:", ", ".join(top5) if top5 else "none")
    shared = table[table.shares_portfolio_with.astype(bool)] if "shares_portfolio_with" in table else table.iloc[:0]
    for f, row in shared.iterrows():
        print(f"SHARED PORTFOLIO: {f} co-owns {row.max_shared_family_share:.0%} of its families with "
              f"{row.shares_portfolio_with}: on the quadrant they are largely the same patents.")
    print("\nStep 3 done. Outputs in", STEP3_DIR)


def main():
    parser = argparse.ArgumentParser(description="Step 3 · present score (tutorial 40)")
    parser.add_argument("command", choices=("extract", "score"))
    parser.add_argument("--start", type=int, help="first priority year of the window (overrides the config)")
    parser.add_argument("--end", type=int, help="last priority year of the window (overrides the config)")
    args = parser.parse_args()
    if args.command == "extract":
        extract()
        return
    if (args.start is None) != (args.end is None):
        parser.error("give both --start and --end, or neither")
    window = (args.start, args.end) if args.start is not None else CFG.get("window")
    if not window:
        parser.error("no window yet: set 'window' in config/present_score.yaml, or pass --start and --end")
    score(tuple(int(y) for y in window))


if __name__ == "__main__":
    main()
