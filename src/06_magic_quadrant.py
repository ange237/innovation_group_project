"""Step 5 · Magic Quadrant of the scored firms.

Vertical axis: present score (Step 3, ability to execute). Horizontal axis: future score (Step 4,
completeness of vision). Follows tutorial_5/50_predicting_future_value.ipynb, section 8, and the kickoff
(bubble size = number of families). Settings: config/magic_quadrant.yaml. Method: docs/step5_method_notes.md.

Run from the project root, after Step 3 (score) and Step 4 (score and fairness). No database needed:

    python src/06_magic_quadrant.py
"""
import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

import quadrant as q
from settings import OUTPUT_DIR, ROOT

STEP5_DIR = OUTPUT_DIR / "step5"
CFG = yaml.safe_load((ROOT / "config" / "magic_quadrant.yaml").read_text(encoding="utf-8"))["magic_quadrant"]
NAVY, ORANGE, TEAL, GREY, MID, LIGHT = "#14213D", "#C96A1B", "#0E7C7B", "#4A5A6A", "#8A9AAB", "#D9E1E8"


ACRONYMS = {"CATL", "NIO", "BYD", "BMW", "FAW", "LG", "GE", "ABB", "TDK"}


# Chart labels only: long names shortened so they are not cut off (the data keep the full names)
DISPLAY_NAMES = {"BOZHON PRECISION INDUSTRY TECHNOLOGY": "BOZHON PRECISION",
                 "CHINA SOUTHERN POWER GRID": "CHINA SOUTHERN GRID"}


def short(name, n=22):
    words = [w if len(w.strip("()")) <= 3 or w in ACRONYMS else w.title() for w in DISPLAY_NAMES.get(str(name), str(name)).split()]
    return " ".join(words)[:n]


def read(key, required=True):
    path = ROOT / CFG[key]
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"{CFG[key]} not found: run the earlier step first (see the docstring).")
        print(f"note: {CFG[key]} not found, that version is left out of the stability check")
        return None
    return pd.read_csv(path, index_col=0)


def main():
    STEP5_DIR.mkdir(parents=True, exist_ok=True)
    client = CFG["client"]
    present = read("present_file")
    present_ranks = read("present_alternatives_file")
    future = read("future_file")
    alternative = read("future_alternative_file", required=False)
    gaps = read("gaps_file", required=False)
    firms = list(present.index)
    missing = [f for f in firms if f not in future.index]
    if missing:
        raise ValueError(f"Firms of Step 3 missing from Step 4: {missing}: rerun Step 4 score.")
    unknown = [f for f in CFG["acquirable"] if f not in firms]
    if unknown:
        raise ValueError(f"config acquirable: not among the scored firms: {unknown}")

    table = pd.DataFrame({"present_score": present.score, "future_score": future.future_score.reindex(firms),
                          "newest_families": future[CFG["bubble"]].reindex(firms).astype(int)})
    table["group"], future_median, present_median = q.quadrant_group(table.future_score, table.present_score, client)

    present_versions = -present_ranks.reindex(firms)                 # ranks: 1 = best, so negate (higher = better)
    future_versions = pd.DataFrame({"official": table.future_score,
                                    "recipe": future.future_score_recipe.reindex(firms)})
    if alternative is not None:
        future_versions["same-year rule"] = alternative.future_score_alternative.reindex(firms)
    share, by_version = q.stability(present_versions, future_versions, client, table.group)
    table["stability"] = share
    table["borderline"] = table.stability < float(CFG["stable_share"])     # False for the client and future-only firms
    table["buyable"] = table.index.isin(CFG["acquirable"])
    table["reading"] = [q.label(g, b) for g, b in zip(table.group, table.buyable)]
    for group in q.GROUPS:
        table[f"share_{group.lower().replace(' ', '_')}"] = by_version.eq(group).mean(axis=1)
    if gaps is not None:
        table = table.join(gaps[["overlap_with_client", "in_client_gaps", "top_gap_subfields"]], how="left")
    # two firms that file almost everything together (Kia/Hyundai) are flagged on the chart
    shared = present.get("shares_portfolio_with", pd.Series("", index=present.index)).fillna("")
    table["shares_portfolio_with"] = shared.reindex(table.index).fillna("")
    order = {g: i for i, g in enumerate(["client"] + q.GROUPS + [q.FUTURE_ONLY])}
    table = table.sort_values(["group", "future_score"], key=lambda s: s.map(order) if s.name == "group" else -s)
    table.index.name = "firm"

    table.round(3).to_csv(STEP5_DIR / "magic_quadrant.csv")
    by_version.to_csv(STEP5_DIR / "group_by_version.csv")
    print("table saved: ", STEP5_DIR / "magic_quadrant.csv")
    print("table saved: ", STEP5_DIR / "group_by_version.csv")
    draw(table, future_median, present_median, client)
    (STEP5_DIR / "quadrant_manifest.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(), "config": CFG,
        "medians": {"future": round(float(future_median), 2), "present": round(float(present_median), 2)},
        "future_only": list(table.index[table.group.eq(q.FUTURE_ONLY)]),
        "versions": {"present": list(present_versions.columns), "future": list(future_versions.columns)},
        "pairs": int(by_version.shape[1]),
        "groups": table.group.value_counts().to_dict()}, indent=2, default=str), encoding="utf-8")
    report(table, future_median, present_median, by_version.shape[1])


def draw(table, fm, pm, client):
    """The quadrant; firms without a present score are shown in a strip below, on the same future axis."""
    placed = table[table.group.ne(q.FUTURE_ONLY)]
    future_only = table[table.group.eq(q.FUTURE_ONLY)]
    if len(future_only):
        fig, (ax, strip) = plt.subplots(2, 1, figsize=(12, 9.4), sharex=True,
                                        gridspec_kw={"height_ratios": [8.2, 1.2], "hspace": 0.08})
    else:
        fig, ax = plt.subplots(figsize=(12, 8.2))
    x, y = table.future_score, placed.present_score
    pad_x, pad_y = (x.max() - x.min()) * 0.1, (y.max() - y.min()) * 0.12
    ax.set_xlim(x.min() - pad_x, x.max() + pad_x * 2.4)
    ax.set_ylim(y.min() - pad_y, y.max() + pad_y)
    ax.axvline(fm, color=GREY, lw=0.9)
    ax.axhline(pm, color=GREY, lw=0.9)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    for text, xx, yy, ha, va in [("CHALLENGERS", x0, y1, "left", "top"), ("LEADERS", x1, y1, "right", "top"),
                                 ("NICHE PLAYERS", x0, y0, "left", "bottom"), ("VISIONARIES", x1, y0, "right", "bottom")]:
        ax.text(xx, yy, f"  {text}  ", ha=ha, va=va, fontsize=11, color=MID, weight="bold")
    biggest = table.newest_families.max()
    size = lambda n: 40 + 1400 * n / biggest                     # bubble AREA proportional to new inventions
    for f, r in placed.iterrows():
        if f == client:
            ax.scatter(r.future_score, r.present_score, s=420, marker="*", color=ORANGE, zorder=4)
            continue
        colour = TEAL if r.buyable else NAVY
        ax.scatter(r.future_score, r.present_score, s=size(r.newest_families), zorder=3, linewidths=1.6,
                   facecolor="none" if r.borderline else colour, edgecolor=colour, alpha=0.9 if not r.borderline else 1)
    fig.canvas.draw()
    to_pt = 72 / fig.dpi
    pts = [tuple(v * to_pt for v in ax.transData.transform((r.future_score, r.present_score))) for _, r in placed.iterrows()]
    names = [short(f) + (" (client)" if f == client else "") + (f" · {r.reading}" if r.reading else "")
             + (f" (≈ {short(r.shares_portfolio_with, 14)})" if r.get("shares_portfolio_with", "") else "")
             for f, r in placed.iterrows()]
    widths = [len(n) * 5.0 for n in names]
    radii = [np.sqrt(420 if f == client else size(r.newest_families)) / 2 for f, r in placed.iterrows()]
    bubbles = [(px - rad, py - rad, px + rad, py + rad) for (px, py), rad in zip(pts, radii)]
    offsets = q.place_labels(pts, widths, [10] * len(names), avoid=bubbles, radius=radii)
    for (f, r), name, (dx, dy) in zip(placed.iterrows(), names, offsets):
        colour = ORANGE if f == client else (TEAL if r.buyable else NAVY)
        ax.annotate(name, (r.future_score, r.present_score), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8, color=colour, ha="left" if dx >= 0 else "right", va="bottom")
    handles = [plt.scatter([], [], s=120, color=NAVY, label="partner-only (large or state-owned)"),
               plt.scatter([], [], s=120, color=TEAL, label="Toyota could buy or take a stake"),
               plt.scatter([], [], s=120, facecolor="none", edgecolor=NAVY, linewidths=1.6,
                           label=f"borderline: same group in < {CFG['stable_share']:.0%} of versions"),
               plt.scatter([], [], s=260, marker="*", color=ORANGE, label="Toyota (client, not in the medians)")]
    for n in (50, 250, 500):
        handles.append(plt.scatter([], [], s=size(n), facecolor="none", edgecolor=MID, label=f"{n} new inventions"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), labelspacing=2.6,
              borderpad=1.2, handletextpad=1.6)
    n_candidates = int(((placed.index != client)).sum())
    ax.set(ylabel="Ability to execute · present score (Step 3)",
           title=f"Magic Quadrant of EV charging firms for Toyota (lines = medians of the {n_candidates} candidates)")
    xlabel = "Completeness of vision · future score (Step 4, 100 = average firm)"
    if len(future_only):
        strip.axvline(fm, color=GREY, lw=0.9)
        strip.set_ylim(-1, 1)
        strip.set_yticks([])
        for f, r in future_only.iterrows():
            colour = TEAL if r.buyable else NAVY
            strip.scatter(r.future_score, 0, s=size(r.newest_families), facecolor="none", edgecolor=colour,
                          linewidths=1.6, linestyle="--", zorder=3)
        # close future scores: spread the labels to the left, right and above, each tied to its bubble
        spots = [(-34, 10, "right"), (34, 10, "left"), (0, -22, "center"), (-34, -22, "right"), (34, -22, "left")]
        for i, (f, r) in enumerate(future_only.sort_values("future_score").iterrows()):
            dx, dy, ha = spots[i % len(spots)]
            strip.annotate(short(f), (r.future_score, 0), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                           color=TEAL if r.buyable else NAVY, ha=ha, va="center",
                           arrowprops=dict(arrowstyle="-", color=MID, lw=0.6))
        strip.set_ylabel("no present\nscore", rotation=0, ha="right", va="center", fontsize=8, color=GREY)
        strip.set_xlabel(xlabel + "\nBelow: emerging firms with too few inventions in the Step 3 window for a present "
                         "score; placed by their future score only")
    else:
        ax.set_xlabel(xlabel)
    fig.savefig(STEP5_DIR / "01_magic_quadrant.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figure saved:", STEP5_DIR / "01_magic_quadrant.png")


def report(table, fm, pm, pairs):
    pd.set_option("display.width", 220)
    print(f"\n=== MAGIC QUADRANT · lines at the medians of the candidates: future {fm:.1f}, present {pm:.1f} ===")
    cols = ["group", "reading", "present_score", "future_score", "newest_families", "stability", "borderline", "buyable"]
    cols += [c for c in ("in_client_gaps", "overlap_with_client") if c in table.columns]
    view = table[cols].copy()
    view.index = [short(f, 30) for f in view.index]
    print(view.round(2).to_string())
    print(f"\nstability = share of the {pairs} versions (Step 3 alternative weightings x Step 4 official, recipe and "
          "same-year rule) in which the firm keeps its group")
    print("in_client_gaps = share of the firm's new inventions in subfields where Toyota is below the sector (Step 4)")
    print("\nFirms per group:", table.group.value_counts().to_dict())
    print("Borderline firms:", ", ".join(short(f) for f in table.index[table.borderline]) or "none")
    future_only = table.index[table.group.eq(q.FUTURE_ONLY)]
    if len(future_only):
        print("Future only (no present score, shown below the quadrant):", ", ".join(short(f) for f in future_only))
    print("\nStep 5 done. Outputs in", STEP5_DIR)


if __name__ == "__main__":
    main()
