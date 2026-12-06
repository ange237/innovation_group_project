"""Step 5 · Magic Quadrant: groups, stability and labels (pure pandas, tested in tests/test_magic_quadrant.py).

Follows tutorial_5/50_predicting_future_value.ipynb, section 8 ("The quadrant tomorrow"): the lines are the
medians of the candidate firms (the client excluded); a Visionary is a possible acquisition target only
if it is small enough to buy, otherwise, like a Challenger, a possible partner.
"""
import numpy as np
import pandas as pd

GROUPS = ["Leader", "Challenger", "Visionary", "Niche player"]
FUTURE_ONLY = "future only"     # no present score: too few families in the Step 3 window


def quadrant_group(future, present, client=None):
    """Group of each firm, split at the medians of the candidates (the client excluded, then labelled 'client').

    A firm without a present score (fewer families in the Step 3 window than its minimum) is not placed:
    its group is FUTURE_ONLY and it does not enter the medians.
    """
    placed = future.notna() & present.notna()
    candidates = (future.index != client) & placed
    fm, pm = future[candidates].median(), present[candidates].median()
    high_future, high_present = future > fm, present > pm
    group = pd.Series(np.select([high_present & high_future, high_present, high_future],
                                ["Leader", "Challenger", "Visionary"], "Niche player"), index=future.index)
    group[~placed] = FUTURE_ONLY
    if client in group.index:
        group[client] = "client"
    return group, fm, pm


def stability(present_versions, future_versions, client, official):
    """Share of (present version x future version) pairs in which each firm keeps its official group.

    present_versions, future_versions: one column per version, higher = better (ranks must be negated).
    Returns the share per firm (missing for the client and for future-only firms) and the group of every
    firm under every pair.
    """
    groups = {}
    for p in present_versions.columns:
        for f in future_versions.columns:
            groups[f"{p} | {f}"] = quadrant_group(future_versions[f], present_versions[p], client)[0]
    table = pd.DataFrame(groups)
    share = table.eq(official, axis=0).mean(axis=1)
    share[(share.index == client) | official.eq(FUTURE_ONLY).reindex(share.index, fill_value=False)] = np.nan
    return share, table


def label(group, buyable):
    """The tutorial's reading for the client: buy small Visionaries, partner with big ones and with Challengers."""
    if group == "Visionary":
        return "acquisition target?" if buyable else "partner?"
    if group == "Challenger":
        return "partner?"
    return ""


def place_labels(points, width, height, avoid=(), radius=None):
    """Greedy label placement in display units: for each point, the first offset whose box overlaps no
    box already placed (nor any box in `avoid`, e.g. the bubbles); otherwise the offset with the least overlap.

    points: list of (x, y) display coordinates (y up); width/height: label box sizes; radius: bubble radius
    of each point, so the label starts just outside its own bubble. Returns offsets (dx, dy).
    """
    radius = radius or [4] * len(points)
    placed, out = list(avoid), []

    def box(x, y, dx, dy, w, h):
        left = x + dx if dx >= 0 else x + dx - w
        return (left, y + dy, left + w, y + dy + h)

    def overlap(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

    for (x, y), w, h, r in zip(points, width, height, radius):
        g = r + 3
        tries = [(g, 1), (g, -h), (-g, 1), (-g, -h), (g * 0.7, g * 0.7), (-g * 0.7, g * 0.7),
                 (g * 0.7, -g * 0.7 - h), (-g * 0.7, -g * 0.7 - h), (g, h + 4), (g, -2 * h - 4)]
        best, best_cost = tries[0], None
        for dx, dy in tries:
            b = box(x, y, dx, dy, w, h)
            cost = sum(overlap(b, other) for other in placed)
            if best_cost is None or cost < best_cost:
                best, best_cost = (dx, dy), cost
            if cost == 0:
                break
        placed.append(box(x, y, best[0], best[1], w, h))
        out.append(best)
    return out
