"""Hand-checked Step 2 indicators; no PATSTAT connection is needed."""
import ast
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def indicators():
    source = (ROOT / "src" / "landscape.py").read_text(encoding="utf-8")
    names = {"lorenz_curve", "gini_from_counts", "concentration_measures",
             "compute_entry_exit", "compute_inactivity", "compute_specialization",
             "subfield_growth_table", "classify_incumbents_entrants", "sector_participation",
             "validate_family_applicants"}
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = dict(np=np, pd=pd, stats=stats, YEAR_MIN=2000, LAST_COMPLETE_YEAR=2022,
              WINDOW=3, SPLIT_YEAR=2015)
    exec(compile(tree, str(ROOT / "src" / "landscape.py"), "exec"), ns)
    return ns


class LandscapeIndicators(unittest.TestCase):
    def test_three_equal_owners_keep_one_family_credit(self):
        f = indicators()
        df = pd.DataFrame({"docdb_family_id": [1, 1, 1], "clean_name": ["A", "B", "C"],
                           "earliest_filing_year": [2010]*3, "fractional_credit": [1/3]*3})
        f["validate_family_applicants"](df)
        with self.assertRaises(ValueError):
            f["validate_family_applicants"](df.assign(fractional_credit=0.3))

    def test_concentration_denominator_is_attributions(self):
        m = indicators()["concentration_measures"]([2, 1, 1, 1, 1])
        self.assertAlmostEqual(m["CR4"], 5/6)
        self.assertAlmostEqual(m["HH"], 8/36)
        self.assertAlmostEqual(m["1/HH"], 4.5)
        self.assertTrue(np.isnan(indicators()["concentration_measures"]([])["CR4"]))

    def test_inactivity_has_no_invented_followup(self):
        df = pd.DataFrame({"clean_name": ["A", "B"], "docdb_family_id": [1, 2],
                           "earliest_filing_year": [2019, 2022]})
        result = indicators()["compute_inactivity"](df).set_index("year")
        self.assertEqual(result.loc[2019, "inactivity_rate_%"], 100)
        self.assertTrue(np.isnan(result.loc[2022, "inactivity_rate_%"]))

    def test_rta_denominator_includes_unowned_coded_family(self):
        names = pd.DataFrame({"docdb_family_id": [1], "clean_name": ["A"]})
        cpc = pd.DataFrame({"docdb_family_id": [1, 2], "cpc_subgroup": ["X", "Y"]})
        out = indicators()["compute_specialization"](names, cpc)
        self.assertAlmostEqual(out.iloc[0]["RTA"], 2)

    def test_growth_zero_base_has_no_artificial_rate(self):
        df = pd.DataFrame({"docdb_family_id": [1], "cpc_subgroup": ["X"],
                           "earliest_filing_year": [2022]})
        out = indicators()["subfield_growth_table"](df)
        self.assertTrue(np.isnan(out.iloc[0]["growth_%"]))
        self.assertEqual(out.iloc[0]["growth_status"], "new_in_recent_period")


if __name__ == "__main__":
    unittest.main()
