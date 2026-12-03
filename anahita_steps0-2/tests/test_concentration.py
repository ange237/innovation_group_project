"""Offline tests of the Step 2 measures, on the toy sectors of tutorial 11 and small hand-checked cases.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from concentration import (   # noqa: E402
    concentration_windows, entry_exit_table, fastest_subfields, gini, six_measures, subfield, subfield_growth,
)


class TestSixMeasures(unittest.TestCase):
    def test_ten_equal_firms(self):
        # tutorial 11: HH = 1/10, numbers-equivalent 10, CV and Gini 0, no Lotka line
        m = six_measures([5] * 10)
        self.assertAlmostEqual(m["HH"], 0.1)
        self.assertAlmostEqual(m["1/HH"], 10)
        self.assertAlmostEqual(m["CV"], 0)
        self.assertAlmostEqual(m["Gini"], 0)
        self.assertTrue(np.isnan(m["Lotka L"]))

    def test_one_giant_and_nine_small(self):
        # tutorial 11: the four largest hold 94% and the Gini is close to 0.8
        m = six_measures([91] + [1] * 9)
        self.assertAlmostEqual(m["CR4 (%)"], 94.0)
        self.assertAlmostEqual(m["Gini"], 0.81, places=2)

    def test_lotka_slope_is_negative_for_a_lotka_like_sector(self):
        firms = [1] * 16 + [2] * 4 + [3] * 2 + [4] * 1       # roughly f(n) = 16 / n^2
        self.assertLess(six_measures(firms)["Lotka L"], -1.5)

    def test_gini_of_two_firms(self):
        self.assertAlmostEqual(gini([0, 10]), 0.5)


class TestConsolidation(unittest.TestCase):
    def test_windows_end_on_the_last_complete_year(self):
        links = pd.DataFrame({"unit_id": range(10), "year": [2000, 2001, 2002, 2016, 2017, 2018, 2019, 2020, 2021, 2022],
                              "applicant": list("AABBCCDDEE")})
        w = concentration_windows(links, 2000, 2022, 3)
        self.assertEqual(w.index[-1], "2020-2022")
        self.assertEqual(w.index[0], "2002-2004")          # 2000-2001 do not fill a whole window
        self.assertAlmostEqual(w.loc["2020-2022", "HH"], (1 / 3) ** 2 + (2 / 3) ** 2)


class TestEntryExit(unittest.TestCase):
    def test_new_applicants_and_disappearance(self):
        links = pd.DataFrame({
            "unit_id":   [1, 2, 3, 4, 5],
            "year":      [2010, 2010, 2011, 2011, 2012],
            "applicant": ["A", "B", "A", "C", "C"],
        })
        first_ever = pd.Series({"A": 1995, "B": 2010, "C": 2005})
        t = entry_exit_table(links, first_ever, last_complete_year=2022)
        self.assertEqual(t.loc[2011, "new_to_the_sector"], 1)        # C
        self.assertEqual(t.loc[2010, "new_to_patenting"], 1)         # B never patented before 2010
        self.assertEqual(t.loc[2011, "new_to_patenting"], 0)         # C patented in 2005, outside the sector
        self.assertAlmostEqual(t.loc[2010, "rate of disappearance (%)"], 50.0)   # B never files again
        self.assertAlmostEqual(t.loc[2011, "entrants' share of families (%)"], 50.0)


class TestSubfields(unittest.TestCase):
    def test_subfield_keeps_two_digits(self):
        self.assertEqual(subfield("B60L53/1234"), "B60L53/12")
        self.assertEqual(subfield("B60L55/00"), "B60L55/00")

    def test_growth_between_two_periods(self):
        cpc = pd.DataFrame({
            "unit_id": [1, 2, 3, 4, 5, 6, 7],
            "year":    [2014, 2015, 2019, 2020, 2021, 2016, 2020],
            "cpc":     ["B60L53/122", "B60L53/124", "B60L53/12", "B60L53/122", "B60L53/80", "B60L 55/00".replace(" ", ""), "H02J7/00"],
        })
        table, past, recent = subfield_growth(cpc, ("B60L53/", "B60L 55/00"), 2022, years=5)
        self.assertEqual((past, recent), ((2013, 2017), (2018, 2022)))
        self.assertAlmostEqual(table.loc["B60L53/12", "growth (%)"], 0.0)       # 2 families before, 2 after
        self.assertTrue(np.isnan(table.loc["B60L53/80", "growth (%)"]))         # new subfield: growth undefined
        self.assertNotIn("H02J7/00", table.index)                               # outside the sector codes
        self.assertIn("B60L53/12", fastest_subfields(table).index)


if __name__ == "__main__":
    unittest.main()
