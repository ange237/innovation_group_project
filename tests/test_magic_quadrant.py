"""Step 5 · Magic Quadrant: groups, stability, labels on hand examples, and an end-to-end run on the
numbers of the final run (tests/step5_example_numbers.csv, rounded to one decimal).

Run from the project root:  python -m unittest tests.test_magic_quadrant -v
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import quadrant as q  # noqa: E402


class QuadrantTests(unittest.TestCase):
    FUTURE = pd.Series({"T": 200.0, "A": 120.0, "B": 80.0, "C": 130.0, "D": 70.0})
    PRESENT = pd.Series({"T": 90.0, "A": 80.0, "B": 85.0, "C": 50.0, "D": 40.0})

    def test_groups_at_the_medians_of_the_candidates(self):
        group, fm, pm = q.quadrant_group(self.FUTURE, self.PRESENT, client="T")
        self.assertEqual((fm, pm), (100.0, 65.0))                      # the client is not in the medians
        self.assertEqual(group.to_dict(), {"T": "client", "A": "Leader", "B": "Challenger",
                                           "C": "Visionary", "D": "Niche player"})

    def test_stability_counts_the_versions_that_keep_the_group(self):
        official, _, _ = q.quadrant_group(self.FUTURE, self.PRESENT, client="T")
        present = pd.DataFrame({"ours": self.PRESENT, "same": self.PRESENT})
        future = pd.DataFrame({"official": self.FUTURE, "recipe": self.FUTURE.replace({120.0: 60.0})})
        share, table = q.stability(present, future, "T", official)
        self.assertEqual(table.shape, (5, 4))
        # recipe: A falls to 60, the future median drops to 75, so A becomes a Challenger and B a Leader
        self.assertEqual(share.drop("T").to_dict(), {"A": 0.5, "B": 0.5, "C": 1.0, "D": 1.0})
        self.assertTrue(np.isnan(share["T"]))

    def test_firms_without_a_present_score_are_not_placed(self):
        present = self.PRESENT.copy()
        present["E"] = np.nan
        future = pd.concat([self.FUTURE, pd.Series({"E": 500.0})])
        group, fm, pm = q.quadrant_group(future, present, client="T")
        self.assertEqual(group["E"], q.FUTURE_ONLY)
        self.assertEqual((fm, pm), (100.0, 65.0))                      # E is not in the medians
        share, _ = q.stability(pd.DataFrame({"ours": present}), pd.DataFrame({"official": future}), "T", group)
        self.assertTrue(np.isnan(share["E"]))

    def test_readings_follow_the_tutorial(self):
        self.assertEqual(q.label("Visionary", True), "acquisition target?")
        self.assertEqual(q.label("Visionary", False), "partner?")
        self.assertEqual(q.label("Challenger", True), "partner?")
        self.assertEqual(q.label("Leader", True), "")

    def test_labels_do_not_overlap_when_there_is_room(self):
        offsets = q.place_labels([(100, 100), (100, 100)], [50, 50], [10, 10])
        self.assertNotEqual(offsets[0], offsets[1])


class EndToEndTests(unittest.TestCase):
    def test_quadrant_on_the_real_numbers(self):
        numbers = pd.read_csv(PROJECT / "tests/step5_example_numbers.csv", index_col=0)
        saved = {name: sys.modules.get(name) for name in ("settings", "quadrant", "06_magic_quadrant")}
        try:
            with tempfile.TemporaryDirectory(prefix="team09-step5-") as folder:
                copy = Path(folder) / "project"
                shutil.copytree(PROJECT, copy, ignore=shutil.ignore_patterns("__pycache__", "outputs", ".git"))
                s3, s4 = copy / "outputs/step3", copy / "outputs/step4"
                (s4 / "fairness").mkdir(parents=True)
                s3.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"score": numbers.present}).rename_axis("firm").to_csv(s3 / "present_score.csv")
                rank = numbers.present.rank(ascending=False, method="min")
                swapped = rank.copy()
                swapped[["GEELY", "AULTON"]] = \
                    swapped[["AULTON", "GEELY"]].to_numpy()
                rank, swapped = rank.dropna(), swapped.dropna()           # Step 3 ranks only the firms it scores
                pd.DataFrame({"ours": rank, "equal weights": swapped}).rename_axis("firm").to_csv(s3 / "robustness_ranks.csv")
                pd.DataFrame({"future_score": numbers.fut, "future_score_recipe": numbers.rec,
                              "newest_families": numbers.newest.astype(int)}).rename_axis("firm").to_csv(s4 / "future_score.csv")
                pd.DataFrame({"future_score_alternative": numbers.alt}).rename_axis("firm").to_csv(
                    s4 / "fairness/fairness_compare.csv")
                pd.DataFrame({"overlap_with_client": numbers.overlap, "in_client_gaps": numbers.gaps,
                              "top_gap_subfields": ""}).rename_axis("firm").to_csv(s4 / "client_gaps.csv")
                for name in saved:
                    sys.modules.pop(name, None)
                sys.path.insert(0, str(copy / "src"))
                import importlib
                step5 = importlib.import_module("06_magic_quadrant")
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    step5.main()
                sys.path.remove(str(copy / "src"))
                result = pd.read_csv(copy / "outputs/step5/magic_quadrant.csv", index_col="firm")
                self.assertEqual(len(result), 28)
                self.assertEqual(result.loc["TOYOTA MOTOR", "group"], "client")
                self.assertEqual(result.loc["STATE GRID (CN)", "group"], "Visionary")
                self.assertEqual(result.loc["STATE GRID (CN)", "reading"], "partner?")
                self.assertEqual(result.loc["FORD MOTOR", "group"], "Leader")
                self.assertEqual(result.loc["MERCEDES-BENZ GROUP", "group"], "Niche player")
                self.assertEqual(result.loc["AULTON", "group"], "Challenger")
                self.assertTrue(result.loc["AULTON", "buyable"])
                # no present score (too few families in the Step 3 window): placed below, not in the medians
                self.assertEqual(set(result.index[result.group.eq("future only")]),
                                 {"CHINA FAW", "RIVIAN", "SUNGROW POWER SUPPLY"})
                self.assertTrue(result.loc["RIVIAN", "stability"] != result.loc["RIVIAN", "stability"])   # NaN
                self.assertIn("shares_portfolio_with", result.columns)
                self.assertEqual(result.group.isin(q.GROUPS).sum(), 24)
                self.assertTrue((copy / "outputs/step5/01_magic_quadrant.png").is_file())
                self.assertIn("MAGIC QUADRANT", out.getvalue())
                if "KEEP_STEP5_OUTPUT" in os.environ:
                    shutil.copytree(copy / "outputs/step5", os.environ["KEEP_STEP5_OUTPUT"], dirs_exist_ok=True)
                    Path(os.environ["KEEP_STEP5_OUTPUT"], "report.txt").write_text(out.getvalue())
        finally:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module


if __name__ == "__main__":
    unittest.main()
