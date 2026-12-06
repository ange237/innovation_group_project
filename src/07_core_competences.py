"""Step 6 · Core competences of the recommended firm, next to the second move and the client.

Kickoff, Deck Step 6 ("Explain: core competences"): breadth of CPC classes and application domains;
specialisation (revealed technological advantage, Patel & Pavitt, 1997); citation centrality; persistence over
time. Settings: config/core_competences.yaml. Method: docs/step6_method_notes.md.

Run from the project root after Step 4 (it reuses the Step 3 and Step 4 caches; no database needed):

    python src/07_core_competences.py
"""
import importlib
import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

import competence as cc
import future_indicators as fi
from settings import OUTPUT_DIR, ROOT

STEP6_DIR = OUTPUT_DIR / "step6"
CFG = yaml.safe_load((ROOT / "config" / "core_competences.yaml").read_text(encoding="utf-8"))["core_competences"]
NAVY, ORANGE, TEAL, GREY, LIGHT = "#14213D", "#C96A1B", "#0E7C7B", "#4A5A6A", "#D9E1E8"


# Chart labels only: long names shortened so they are not cut off (the data keep the full names)
DISPLAY_NAMES = {"BOZHON PRECISION INDUSTRY TECHNOLOGY": "BOZHON PRECISION",
                 "CHINA SOUTHERN POWER GRID": "CHINA SOUTHERN GRID"}


def short(name, n=26):
    words = [w if len(w.strip("()")) <= 3 or w in {"CATL", "NIO", "BYD", "BMW", "FAW", "LG", "GE", "ABB", "TDK"} else w.title() for w in DISPLAY_NAMES.get(str(name), str(name)).split()]
    return " ".join(words)[:n]


def save(df, name, index=True):
    df.to_csv(STEP6_DIR / name, index=index)
    print("table saved: ", STEP6_DIR / name)


def main():
    STEP6_DIR.mkdir(parents=True, exist_ok=True)
    step4 = importlib.import_module("05_future_score")
    data, families, citations, family_applicants, firms_table, sources = step4.load_inputs()
    firms = list(firms_table.index)
    pick, second, client = CFG["pick"], CFG["second"], CFG["client"]
    focus = [pick, second, client]
    unknown = [f for f in focus if f not in firms]
    if unknown:
        raise ValueError(f"config: not among the scored firms: {unknown}")
    labels, domains = CFG["labels"], CFG["domains"]

    print("\n=== 1. Families, technologies and citations ===")
    families = families[families.priority_year <= step4.LAST_COMPLETE_YEAR]
    ids = pd.Index(families.docdb_family_id.astype("int64"), name="docdb_family_id")
    prio = families.set_index("docdb_family_id").priority_year.astype(int)
    feat = pd.DataFrame({"priority_year": prio.reindex(ids).to_numpy()}, index=ids)
    rule = step4.CFG.get("winner_comparison", "year")
    feat, _, _ = step4.add_targets(feat, data, citations, families, rule)
    group = feat.priority_year.astype(str) + (" " + feat.first_office if rule == "year_and_office" else "")
    feat["fwd_relative"] = feat.fwd_t1 / feat.fwd_t1.groupby(group).transform("mean").replace(0, np.nan)

    links = (family_applicants.loc[family_applicants.applicant.isin(firms), ["family_id", "applicant"]]
             .rename(columns={"family_id": "docdb_family_id", "applicant": "firm"}).drop_duplicates())
    links["docdb_family_id"] = links.docdb_family_id.astype("int64")
    cpc = fi.cpc_table(data["cpc"])
    prefixes = tuple(step4.CFG["hot_subfields"]["prefixes"])
    sub = (cpc[cpc.symbol.str.startswith(prefixes)][["docdb_family_id", "symbol"]]
           .rename(columns={"symbol": "subfield"}).drop_duplicates())
    sub["year"] = sub.docdb_family_id.map(prio)
    recent = sub[sub.year.between(*CFG["recent_years"])]
    recent_ids = feat.index[feat.priority_year.between(*CFG["recent_years"])]

    print("\n=== 2. Specialisation, breadth, centrality, persistence ===")
    rta, counts = cc.specialisation(recent, links, firms, int(CFG["min_families"]))
    width = cc.breadth(cpc[cpc.docdb_family_id.isin(recent_ids)], links, firms, list(domains))
    central = cc.centrality(feat, links, firms, CFG["outcome_years"])
    steady = cc.persistence(links, prio, firms, CFG["active_years"])
    profile = width.join(central).join(steady)
    profile["specialised_subfields"] = (rta > 1).sum(axis=1)
    for col in ("subclasses_per_family", "winner_share", "relative_citations", "active_years", "specialised_subfields"):
        profile[f"rank_{col}"] = profile[col].rank(ascending=False, method="min")
    gaps_path = OUTPUT_DIR / "step4" / "client_gaps.csv"
    if gaps_path.is_file():
        profile = profile.join(pd.read_csv(gaps_path, index_col="firm")[["overlap_with_client", "in_client_gaps"]])
    profile.index.name = "firm"

    focus_rta = rta.loc[focus].T
    focus_rta.columns = ["pick", "second", "client"]
    focus_counts = counts.loc[focus].T.add_suffix("_families")
    focus_counts.columns = ["pick_families", "second_families", "client_families"]
    focus_table = focus_rta.join(focus_counts)
    focus_table.insert(0, "label", [labels.get(s, s) for s in focus_table.index])
    focus_table = focus_table.dropna(subset=["pick", "second"], how="all").sort_values("pick", ascending=False)
    strengths = {f: cc.persistent_strengths(recent, links, f, CFG["halves"], int(CFG["min_families"])) for f in focus}
    tops = {f: cc.top_subclasses(cpc[cpc.docdb_family_id.isin(recent_ids)], links, f) for f in focus}

    save(profile.round(3), "firm_profiles.csv")
    save(rta.round(3), "specialisation_rta.csv")
    save(counts, "specialisation_counts.csv")
    save(focus_table.round(3), "focus_specialisation.csv")
    for f in focus:
        save(strengths[f].round(3), f"persistence_{short(f, 20).replace(' ', '_').lower()}.csv")
    by_year = (links[links.firm.isin(focus)].assign(year=lambda d: d.docdb_family_id.map(prio))
               .query(f"{CFG['active_years'][0]} <= year <= {CFG['active_years'][1]}")
               .groupby(["year", "firm"]).docdb_family_id.nunique().unstack(fill_value=0).reindex(columns=focus))
    save(by_year, "families_per_year.csv")
    charts(focus_table, by_year, focus, labels)
    (STEP6_DIR / "competence_manifest.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(), "config": CFG, "winner_rule": rule,
        "inputs": sources}, indent=2, default=str), encoding="utf-8")
    report(profile, focus_table, strengths, tops, focus, domains, labels)


def charts(focus_table, by_year, focus, labels):
    t = focus_table.dropna(subset=["pick", "second", "client"], how="all").copy()
    t["best"] = t[["pick", "second"]].max(axis=1)
    t = t.sort_values("best", ascending=False).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(t) + 1.5))
    ys = np.arange(len(t))
    for col, colour, marker, name in [("client", ORANGE, "*", short(focus[2])), ("second", TEAL, "o", short(focus[1])),
                                      ("pick", NAVY, "o", short(focus[0]))]:
        ax.scatter(t[col].clip(lower=0.05), ys, s=160 if marker == "*" else 80, color=colour, marker=marker,
                   label=name, zorder=3)
    ax.axvline(1, color=GREY, ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 8, 16], ["0.1", "0.25", "0.5", "1", "2", "4", "8", "16"])
    ax.set_yticks(ys, [f"{labels.get(s, s)}  ({s})" for s in t.index], fontsize=8)
    ax.set(xlabel=f"specialisation (RTA, log scale; 1 = like the sector), {CFG['recent_years'][0]}-{CFG['recent_years'][1]}",
           title=f"Where each firm is specialised (blank = fewer than {CFG['min_families']} families)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(STEP6_DIR / "01_specialisation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figure saved:", STEP6_DIR / "01_specialisation.png")

    fig, ax = plt.subplots(figsize=(10, 3.6))
    for firm, colour in zip(focus, [NAVY, TEAL, ORANGE]):
        ax.plot(by_year.index, by_year[firm], marker="o", color=colour, label=short(firm))
    ax.set(xlabel="priority year", ylabel="new families", title="Filing over time: persistence")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.savefig(STEP6_DIR / "02_persistence.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figure saved:", STEP6_DIR / "02_persistence.png")


def report(profile, focus_table, strengths, tops, focus, domains, labels):
    pd.set_option("display.width", 220)
    cols = ["families", "subclasses_per_family", "distinct_subclasses", "winner_share", "relative_citations",
            "active_years", "first_year", "longest_run", "specialised_subfields"]
    cols += [c for c in ("in_client_gaps", "overlap_with_client") if c in profile.columns]
    print(f"\n=== FIRM PROFILES (families {CFG['recent_years'][0]}-{CFG['recent_years'][1]}; citations "
          f"{CFG['outcome_years'][0]}-{CFG['outcome_years'][1]}; rank among {len(profile)} in brackets) ===")
    view = profile[cols].copy()
    for col in ("subclasses_per_family", "winner_share", "relative_citations", "active_years", "specialised_subfields"):
        view[col] = [f"{v:.2f} ({int(r)})" if pd.notna(v) else "" for v, r in zip(profile[col], profile[f"rank_{col}"])]
    view.index = [short(f, 30) for f in view.index]
    print(view.to_string())
    print("\nwinner_share = share of the firm's families among the top 20% by 3-year citations of their year and office")
    print("relative_citations = 3-year citations / average of the same year and office (1 = average)")

    print("\n=== SPECIALISATION OF THE PICK, THE SECOND MOVE AND TOYOTA (RTA > 1 = specialised) ===")
    print(f"pick = {focus[0]}, second = {focus[1]}, client = {focus[2]}")
    shown = focus_table.copy()
    print(shown.round(2).head(20).to_string())
    for f in focus:
        s = strengths[f]
        keep = s[s.persistent]
        print(f"\n{short(f, 40)}: specialised in BOTH halves in {len(keep)} subfield(s): "
              + (", ".join(f"{labels.get(i, i)} ({i})" for i in keep.index) or "none"))
        print("  most frequent subclasses: " + ", ".join(f"{c} {domains.get(c, '')} {v:.0%}".replace("  ", " ")
                                                      for c, v in tops[f].items()))
    print("\nStep 6 profile done. Outputs in", STEP6_DIR)


if __name__ == "__main__":
    main()
