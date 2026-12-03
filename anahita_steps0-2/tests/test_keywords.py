"""Offline tests of the keyword check.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from keywords import check_keywords, distinctive_phrases, family_texts, log_odds_z, ngrams_of   # noqa: E402

CHARGING = pd.Series([
    "charging station for an electric vehicle with a charging cable",
    "wireless charging of an electric vehicle by inductive power transfer",
    "electric vehicle charging station with payment",
    "vehicle-to-grid control of the charging station",
])
NEIGHBOURS = pd.Series([
    "battery cell with a cathode and an electrolyte",
    "motor control of an electric vehicle drive",
    "battery charging circuit for a mobile phone",
    "power converter for an electric vehicle motor",
])


class TestKeywords(unittest.TestCase):
    def test_family_texts_keeps_one_english_text_per_family(self):
        rows = pd.DataFrame({"docdb_family_id": [1, 1, 2], "appln_title": ["Charger", None, None],
                             "appln_abstract": [None, "An EV charger", None]})
        texts = family_texts(rows)
        self.assertEqual(texts.loc[1], "charger an ev charger")
        self.assertNotIn(2, texts.index)                     # no English text at all

    def test_ngrams_skip_stopwords_at_the_edges(self):
        grams = ngrams_of("the charging station of the vehicle")
        self.assertIn("charging station", grams)
        self.assertNotIn("the charging", grams)
        self.assertNotIn("station of", grams)

    def test_log_odds_sign(self):
        self.assertGreater(log_odds_z(30, 100, 1, 100), 0)  # typical of the first group
        self.assertLess(log_odds_z(1, 100, 30, 100), 0)

    def test_current_keywords_matched_like_sql(self):
        table = check_keywords(["charging station", "electric vehicle"], CHARGING, NEIGHBOURS)
        self.assertAlmostEqual(table.loc["charging station", "share of charging families (%)"], 75.0)
        self.assertAlmostEqual(table.loc["charging station", "share of neighbour families (%)"], 0.0)
        # "electric vehicle" is common on both sides: low lift, a source of false positives
        self.assertLess(table.loc["electric vehicle", "lift"], 2)

    def test_distinctive_phrases_rank_charging_terms_first(self):
        table = distinctive_phrases(CHARGING, NEIGHBOURS, keywords=["EV charging station"], min_share=0.25, top=5)
        self.assertEqual(table.index[0], "charging station")
        self.assertEqual(table.loc["charging station", "covered by a current keyword"], "ev charging station")


if __name__ == "__main__":
    unittest.main()
