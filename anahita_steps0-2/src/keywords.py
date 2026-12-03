"""Keyword check for the sector query (Step 0): which words separate EV charging from its neighbours?

Kick-off, Step 0: start from the CPC codes, then add keywords "to catch what the classes miss".
A good keyword is FREQUENT in the families of the charging classes (B60L 53, B60L 55) and RARE
in the neighbouring technologies (other electric-vehicle, battery and power-supply patents),
because those neighbours are where false positives come from.

We compare the two groups of texts with the log-odds ratio with an uninformative Dirichlet
prior (Monroe, Colaresi & Quinn, 2008, "Fightin' words", Political Analysis 16(4)): the z-score
says how much more typical a phrase is of one group than of the other. Each family counts once
(document frequency), so long abstracts do not weigh more.

No database connection here, so everything can be tested offline.
"""
import re
from collections import Counter

import numpy as np
import pandas as pd

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "into", "is", "it",
    "its", "of", "on", "or", "such", "that", "the", "their", "then", "this", "to", "which", "with", "when",
    "can", "may", "so", "than", "between", "via", "each", "other", "more", "one", "two", "first", "second",
    "third", "least", "plurality", "said", "wherein", "thereof", "therein", "whereby", "comprising",
    "comprises", "including", "includes", "provided", "providing", "configured", "invention", "present",
    "disclosed", "disclosure", "embodiment", "method", "methods", "system", "systems", "device", "devices",
    "apparatus", "unit", "units", "based", "used", "using", "according", "also", "same", "further",
}


def family_texts(rows):
    """One lower-case English title + abstract per family, from rows (docdb_family_id, appln_title, appln_abstract)."""
    def first_text(values):
        values = values.dropna().astype(str)
        values = values[values.str.strip() != ""]
        return values.iloc[0] if len(values) else ""
    grouped = rows.groupby("docdb_family_id").agg(title=("appln_title", first_text),
                                                  abstract=("appln_abstract", first_text))
    text = (grouped["title"] + " " + grouped["abstract"]).str.lower().str.strip()
    return text[text != ""]


def tokens(text):
    "Lower-case words made of letters and digits (hyphens and punctuation become spaces)."
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams_of(text, n_min=2, n_max=3):
    "The distinct phrases of n_min to n_max words in a text, without stopwords at the start or the end."
    words = tokens(text)
    found = set()
    for n in range(n_min, n_max + 1):
        for i in range(len(words) - n + 1):
            gram = words[i:i + n]
            if gram[0] in STOPWORDS or gram[-1] in STOPWORDS or any(w.isdigit() for w in gram):
                continue
            found.add(" ".join(gram))
    return found


def document_frequency(texts, n_min=2, n_max=3):
    "Number of texts (families) that contain each phrase at least once."
    df = Counter()
    for text in texts:
        df.update(ngrams_of(text, n_min, n_max))
    return df


def log_odds_z(a, n_a, b, n_b, alpha=0.5):
    """z-score of the log-odds ratio of a phrase in group A (a of n_a texts) against group B (b of n_b).

    Positive and large: the phrase is typical of A. With the prior alpha, phrases seen a few
    times only do not get extreme scores.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    log_odds = np.log((a + alpha) / (n_a - a + alpha)) - np.log((b + alpha) / (n_b - b + alpha))
    variance = 1 / (a + alpha) + 1 / (n_a - a + alpha) + 1 / (b + alpha) + 1 / (n_b - b + alpha)
    return log_odds / np.sqrt(variance)


def _scores(name, a, n_a, b, n_b):
    return {"phrase": name,
            "share of charging families (%)": 100 * a / n_a,
            "share of neighbour families (%)": 100 * b / n_b,
            "lift": np.nan if a == 0 else ((a / n_a) / (b / n_b) if b else np.inf),
            "z (log-odds)": float(log_odds_z(a, n_a, b, n_b))}


def check_keywords(keywords, charging_texts, neighbour_texts):
    """The current keywords, matched exactly as the SQL query does (case-insensitive substring)."""
    rows = []
    for kw in keywords:
        k = kw.lower()
        a = int(charging_texts.str.contains(k, regex=False).sum())
        b = int(neighbour_texts.str.contains(k, regex=False).sum())
        rows.append(_scores(kw, a, len(charging_texts), b, len(neighbour_texts)))
    return pd.DataFrame(rows).set_index("phrase")


def distinctive_phrases(charging_texts, neighbour_texts, keywords=(), min_share=0.01, top=40):
    """Phrases (2-3 words) most typical of the charging families against their neighbours.

    min_share: a phrase must appear in at least this share of the charging families.
    'covered' tells whether one of the current keywords already contains the phrase or vice versa.
    """
    n_a, n_b = len(charging_texts), len(neighbour_texts)
    df_a = document_frequency(charging_texts)
    df_b = document_frequency(neighbour_texts)
    rows = [_scores(p, a, n_a, df_b.get(p, 0), n_b) for p, a in df_a.items() if a >= min_share * n_a]
    if not rows:
        return pd.DataFrame(columns=["share of charging families (%)", "share of neighbour families (%)",
                                     "lift", "z (log-odds)", "covered by a current keyword"])
    table = pd.DataFrame(rows).set_index("phrase").sort_values("z (log-odds)", ascending=False).head(top)
    current = [" ".join(tokens(k)) for k in keywords]
    table["covered by a current keyword"] = [
        next((k for k in current if p in k or k in p), "") for p in table.index]
    return table
