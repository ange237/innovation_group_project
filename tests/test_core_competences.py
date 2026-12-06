"""Step 6 · core competences: hand-computed checks, and an end-to-end run on synthetic Step 3/Step 4 caches.

Run from the project root:  python -m unittest tests.test_core_competences -v
"""
import contextlib
import hashlib
import io
import json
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
sys.path.insert(0, str(PROJECT / "tests"))
import competence as cc  # noqa: E402

SUB = pd.DataFrame({"docdb_family_id": [1, 2, 3, 4, 5, 6, 7, 8],
                    "subfield": ["S1", "S1", "S2", "S2", "S2", "S2", "S1", "S2"],
                    "year": [2015, 2016, 2015, 2019, 2020, 2021, 2020, 2016]})
LINKS = pd.DataFrame({"docdb_family_id": [1, 2, 3, 4, 5, 6, 7], "firm": ["A", "A", "B", "B", "B", "B", "A"]})


class CompetenceTests(unittest.TestCase):
    def test_rta_by_hand(self):
        rta, counts = cc.specialisation(SUB, LINKS, ["A", "B"], min_families=1)
        # sector: S1 3/8, S2 5/8; A: 3 of 3 in S1 -> RTA 1/(3/8) = 2.67; B: 4 of 4 in S2 -> 1/(5/8) = 1.6
        self.assertAlmostEqual(rta.loc["A", "S1"], 8 / 3)
        self.assertAlmostEqual(rta.loc["B", "S2"], 1.6)
        self.assertTrue(np.isnan(rta.loc["A", "S2"]))             # no family there: blank, not 0
        self.assertEqual(counts.loc["B", "S2"], 4)
        rta, _ = cc.specialisation(SUB, LINKS, ["A", "B"], min_families=4)
        self.assertTrue(np.isnan(rta.loc["A", "S1"]))          # 3 families only: left blank

    def test_persistent_strengths_need_both_halves(self):
        out = cc.persistent_strengths(SUB, LINKS, "B", [[2015, 2018], [2019, 2022]], min_families=1)
        self.assertTrue(out.loc["S2", "persistent"])            # B is in S2 in both halves
        out = cc.persistent_strengths(SUB, LINKS, "A", [[2015, 2018], [2019, 2022]], min_families=1)
        self.assertTrue(out.loc["S1", "persistent"])

    def test_breadth_centrality_persistence(self):
        cpc = pd.DataFrame({"docdb_family_id": [1, 1, 2, 3], "symbol": ["B60L53/16", "H02J7/00", "B60L53/16", "Y02T10/70"],
                            "group": ["B60L53", "H02J7", "B60L53", "Y02T10"], "subclass": ["B60L", "H02J", "B60L", "Y02T"],
                            "section": ["B", "H", "B", "Y"], "indexing": [False, False, False, False]})
        out = cc.breadth(cpc, LINKS, ["A", "B"], ["H02J"])
        self.assertAlmostEqual(out.loc["A", "subclasses_per_family"], 1.5)   # family 1: two, family 2: one
        self.assertAlmostEqual(out.loc["A", "share_H02J"], 0.5)
        feat = pd.DataFrame({"priority_year": [2015, 2016, 2015, 2019], "y": [1.0, 0.0, 1.0, np.nan],
                             "fwd_relative": [2.0, 0.0, 1.5, np.nan]}, index=[1, 2, 3, 4])
        c = cc.centrality(feat, LINKS, ["A", "B"], [2008, 2020])
        self.assertEqual(c.loc["A", "winner_share"], 0.5)
        self.assertEqual(c.loc["B", "families_with_outcome"], 1)
        p = cc.persistence(LINKS, SUB.set_index("docdb_family_id").year, ["A", "B"], [2010, 2022])
        self.assertEqual(p.loc["A", "active_years"], 3)        # 2015, 2016, 2020
        self.assertEqual(p.loc["A", "longest_run"], 2)
        self.assertEqual(p.loc["B", "first_year"], 2015)


class EndToEndTests(unittest.TestCase):
    """Builds the Step 3 and Step 4 caches from the synthetic sector of test_future_score, then runs Step 6."""

    def test_profile_runs_on_cached_data(self):
        from test_future_score import synthetic_sector
        s = synthetic_sector()
        saved = {n: sys.modules.get(n) for n in ("settings", "competence", "future_indicators", "05_future_score",
                                                 "07_core_competences", "patstat_queries")}
        try:
            with tempfile.TemporaryDirectory(prefix="team09-step6-") as folder:
                copy = Path(folder) / "project"
                shutil.copytree(PROJECT, copy, ignore=shutil.ignore_patterns("__pycache__", "outputs", ".git"))
                sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()   # noqa: E731
                sources = {p: sha(copy / p) for p in ("config/sector.yaml", "src/patstat_queries.py", "src/settings.py")}
                (copy / "outputs/step0").mkdir(parents=True)
                handoff = copy / "outputs/step0/sector_family_applicants.csv"
                pd.DataFrame(s["applicants"], columns=["family_id", "year", "applicant", "share"]).to_csv(handoff, index=False)
                (copy / "outputs/step0/handoff_manifest.json").write_text(json.dumps({"applicants_sha256": sha(handoff)}))
                c3 = copy / "outputs/step3/cache"
                c3.mkdir(parents=True)
                pd.DataFrame(s["families"], columns=["docdb_family_id", "priority_year", "first_publn_year"]).to_pickle(c3 / "families.pkl")
                pd.DataFrame(s["fam_cits"], columns=["citing_family", "cited_family", "citing_year"]).to_pickle(c3 / "citations.pkl")
                (c3 / "extract_manifest.json").write_text(json.dumps({"created_utc": "test", "source_sha256": sources,
                    "cache_sha256": {f"{n}.pkl": sha(c3 / f"{n}.pkl") for n in ("families", "citations")}}))
                c4 = copy / "outputs/step4/cache"
                c4.mkdir(parents=True)
                apps = pd.DataFrame([(a[0], a[1], a[5], str(a[10]), str(a[11])) for a in s["apps"]],
                                    columns=["appln_id", "docdb_family_id", "appln_auth", "appln_filing_date", "earliest_publn_date"])
                family_of = apps.set_index("appln_id").docdb_family_id
                cpc = pd.DataFrame([(family_of.get(a), c) for a, c in s["cpc"] if a in family_of.index],
                                   columns=["docdb_family_id", "cpc_class_symbol"]).drop_duplicates()
                tables = {"apps": apps, "cpc": cpc, "persons": pd.DataFrame(columns=["appln_id"]),
                          "bw_pat": pd.DataFrame(columns=["appln_id"]), "bw_npl": pd.DataFrame(columns=["appln_id"]),
                          "cited_cpc": pd.DataFrame(columns=["cited_pat_publn_id"])}
                for n, t in tables.items():
                    t.to_pickle(c4 / f"{n}.pkl")
                (c4 / "extract_manifest.json").write_text(json.dumps({"created_utc": "test", "model_years_from": 2008,
                    "source_sha256": sources, "cache_sha256": {f"{n}.pkl": sha(c4 / f"{n}.pkl") for n in tables}}))
                pd.DataFrame({"firm": s["firms"], "role": ["client (benchmark)"] + ["candidate"] * 4,
                              "score": [90, 80, 70, 60, 50]}).to_csv(copy / "outputs/step3/present_score.csv", index=False)
                import yaml
                cfg_path = copy / "config/core_competences.yaml"
                cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                cfg["core_competences"].update(pick="FIRM A", second="FIRM B", min_families=1)
                cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

                fake = {n: __import__("types").ModuleType(n) for n in ("epo", "epo.tipdata", "epo.tipdata.patstat")}
                for name in saved:
                    sys.modules.pop(name, None)
                sys.modules.update(fake)
                sys.path.insert(0, str(copy / "src"))
                import importlib
                step6 = importlib.import_module("07_core_competences")
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    step6.main()
                sys.path.remove(str(copy / "src"))
                for n in fake:
                    sys.modules.pop(n, None)
                result = copy / "outputs/step6"
                profile = pd.read_csv(result / "firm_profiles.csv", index_col="firm")
                self.assertEqual(len(profile), 5)
                self.assertTrue(profile.winner_share.between(0, 1).all())
                for name in ("01_specialisation.png", "02_persistence.png", "focus_specialisation.csv",
                             "families_per_year.csv", "competence_manifest.json"):
                    self.assertTrue((result / name).is_file(), name)
                self.assertIn("FIRM PROFILES", out.getvalue())
                if "KEEP_STEP6_OUTPUT" in os.environ:
                    shutil.copytree(result, os.environ["KEEP_STEP6_OUTPUT"], dirs_exist_ok=True)
                    Path(os.environ["KEEP_STEP6_OUTPUT"], "report.txt").write_text(out.getvalue())
        finally:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module


if __name__ == "__main__":
    unittest.main()
