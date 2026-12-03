"""Offline tests of the analysis helpers, on small hand-checked tables.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from helpers import complete_years, pool_other, share_over_time, share_table   # noqa: E402
from settings import LAST_COMPLETE_YEAR, YEAR_MAX, YEAR_MIN                     # noqa: E402


class TestSettings(unittest.TestCase):
    def test_last_complete_year(self):
        # 2025 minus 3 truncated years
        self.assertEqual(LAST_COMPLETE_YEAR, 2022)
        self.assertEqual((YEAR_MIN, YEAR_MAX), (2000, 2025))


class TestCompleteYears(unittest.TestCase):
    def test_drops_truncated_years(self):
        df = pd.DataFrame({"year": [2021, 2022, 2023, 2025], "n": [1, 2, 3, 4]})
        self.assertEqual(complete_years(df)["year"].tolist(), [2021, 2022])


class TestPoolOther(unittest.TestCase):
    def test_keeps_top_n_on_complete_years_only(self):
        df = pd.DataFrame({
            "ctry": ["DE", "JP", "KR", "CN"],
            "year": [2010, 2010, 2010, 2024],    # CN only in an incomplete year
            "n_frac": [5.0, 3.0, 1.0, 100.0],
        })
        out = pool_other(df, "ctry", n=2)
        self.assertEqual(set(out["ctry"]), {"DE", "JP", "Other"})
        # nothing is lost: pooling only relabels
        self.assertAlmostEqual(out["n_frac"].sum(), df["n_frac"].sum())
        self.assertAlmostEqual(out.loc[out["ctry"] == "Other", "n_frac"].sum(), 101.0)


class TestShareTable(unittest.TestCase):
    def test_columns_sum_to_100_and_other_is_last(self):
        counts = pd.DataFrame({"family": [6.0, 3.0, 1.0], "application": [2.0, 2.0, 4.0]},
                              index=["Other", "B60L", "H02J"])
        shares = share_table(counts)
        self.assertEqual(shares.index.tolist(), ["B60L", "H02J", "Other", "Total"])
        self.assertAlmostEqual(shares.loc["Total", "family"], 100.0)
        self.assertAlmostEqual(shares.loc["Total", "application"], 100.0)
        self.assertAlmostEqual(shares.loc["B60L", "family"], 30.0)


class TestShareOverTime(unittest.TestCase):
    def test_every_year_sums_to_100(self):
        df = pd.DataFrame({
            "subclass": ["B60L", "Y02T", "B60L", "Other"],
            "year": [2010, 2010, 2011, 2011],
            "n_frac": [1.0, 3.0, 2.0, 2.0],
        })
        wide = share_over_time(df, "subclass")
        for total in wide.sum(axis=1):
            self.assertAlmostEqual(total, 100.0)
        self.assertEqual(wide.columns[-1], "Other")


if __name__ == "__main__":
    unittest.main()
