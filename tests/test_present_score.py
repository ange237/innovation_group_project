"""Step 3 · present score: indicator checks on hand-computed examples, and an end-to-end
run of 'extract' and 'score' against a small local PATSTAT (SQLite), as in test_pipeline.py.

Run from the project root:  python -m unittest tests.test_present_score -v
"""
import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import present_indicators as pi  # noqa: E402


# ---------------------------------------------------------------- a five-family example, computed by hand
#  F1 2012: EP(Y) US(Y) CN(N) WO          owner A           cited by 1 family within 5 years (+1 after 7 years)
#  F2 2012: CN(Y)                         owner B           cited by 1
#  F3 2013: EP(N) JP(Y) US(Y) CN(Y) ES-T  owners A, TOYOTA  cited by 2
#  F4 2013: KR(Y)                         owner B           not cited
#  F5 2013: DE(N)                         another applicant not cited
FAMILIES = pd.DataFrame({"docdb_family_id": [1, 2, 3, 4, 5],
                         "priority_year": [2012, 2012, 2013, 2013, 2013],
                         "first_publn_year": [2013, 2014, 2014, 2015, 2015]})
MEMBERS = pd.DataFrame([
    (11, 1, "EP", "A", "Y"), (12, 1, "US", "A", "Y"), (13, 1, "CN", "A", "N"), (14, 1, "WO", "W", "N"),
    (21, 2, "CN", "A", "Y"),
    (31, 3, "EP", "A", "N"), (32, 3, "JP", "A", "Y"), (33, 3, "US", "B", "Y"), (34, 3, "CN", "A", "Y"),
    (35, 3, "ES", "T", "Y"),
    (41, 4, "KR", "A", "Y"),
    (51, 5, "DE", "A", "N"),
], columns=["appln_id", "docdb_family_id", "appln_auth", "appln_kind", "granted"])
CITATIONS = pd.DataFrame({"citing_family": [100, 101, 102, 103, 104, 1],
                          "cited_family": [1, 1, 3, 3, 2, 1],
                          "citing_year": [2015, 2020, 2016, 2017, 2016, 2013]})
APPLICANTS = pd.DataFrame({"family_id": [1, 2, 3, 3, 4, 5, 6],
                           "year": [2012, 2012, 2013, 2013, 2013, 2013, 2020],
                           "applicant": ["FIRM A", "FIRM B", "FIRM A", "TOYOTA MOTOR", "FIRM B", "SOMEONE", "FIRM A"]})
FIRMS = ["FIRM A", "FIRM B", "TOYOTA MOTOR"]
WEIGHTS = {"influence": 0.30, "globalization": 0.30, "volume": 0.20, "success": 0.20}


class IndicatorTests(unittest.TestCase):
    def setUp(self):
        self.links = pi.firm_links(APPLICANTS, FIRMS, FAMILIES.docdb_family_id)
        self.national = pi.national_members(MEMBERS)

    def test_links_use_full_counting_inside_the_window(self):
        self.assertEqual(len(self.links), 5)                       # family 6 (2020) is outside
        self.assertEqual(set(self.links[self.links.docdb_family_id.eq(3)].firm), {"FIRM A", "TOYOTA MOTOR"})

    def test_volume_is_a_share_of_all_window_families(self):
        v = pi.volume(self.links, len(FAMILIES), FIRMS)
        self.assertEqual(v.round(3).to_dict(), {"FIRM A": 0.4, "FIRM B": 0.4, "TOYOTA MOTOR": 0.2})

    def test_forward_citations_drop_self_citations_and_late_citations(self):
        fwd = pi.forward_citations(FAMILIES, CITATIONS, 5, 2025)
        self.assertEqual(fwd.to_dict(), {1: 1.0, 2: 1.0, 3: 2.0, 4: 0.0, 5: 0.0})
        self.assertEqual(pi.forward_citations(FAMILIES, CITATIONS, 7, 2025)[1], 2.0)

    def test_incomplete_citation_window_is_missing_not_zero(self):
        fwd = pi.forward_citations(FAMILIES, CITATIONS, 5, 2019)  # families published after 2014 not complete
        self.assertTrue(np.isnan(fwd[4]) and np.isnan(fwd[5]))
        self.assertEqual(fwd[1], 1.0)

    def test_normalisation_by_priority_year(self):
        fwd = pi.forward_citations(FAMILIES, CITATIONS, 5, 2025)
        norm = pi.normalise_by_cohort(fwd, FAMILIES.priority_year)
        self.assertEqual(norm.round(6).to_dict(), {1: 1.0, 2: 1.0, 3: 3.0, 4: 0.0, 5: 0.0})
        influence = pi.per_firm(self.links, norm, FIRMS)
        self.assertEqual(influence.round(6).to_dict(), {"FIRM A": 2.0, "FIRM B": 0.5, "TOYOTA MOTOR": 3.0})

    def test_national_members_exclude_pct_requests_and_ep_translations(self):
        self.assertNotIn("WO", set(self.national.appln_auth))
        self.assertNotIn(35, set(self.national.appln_id))

    def test_success_and_globalization(self):
        ids = FAMILIES.docdb_family_id
        success = pi.per_firm(self.links, pi.family_success(self.national).reindex(ids), FIRMS)
        self.assertAlmostEqual(success["FIRM A"], (2 / 3 + 3 / 4) / 2)
        self.assertEqual(success["FIRM B"], 1.0)
        offices = pi.per_firm(self.links, pi.offices_per_family(self.national, ids), FIRMS)
        self.assertEqual(offices.to_dict(), {"FIRM A": 3.5, "FIRM B": 1.0, "TOYOTA MOTOR": 4.0})
        quad = pi.per_firm(self.links, pi.quadrilateral(self.national, ids), FIRMS)
        self.assertEqual(quad.to_dict(), {"FIRM A": 0.5, "FIRM B": 0.0, "TOYOTA MOTOR": 1.0})

    def test_german_application_ignored_when_the_family_has_an_ep_application(self):
        members = pd.DataFrame([(1, 7, "EP", "A", "Y"), (2, 7, "DE", "A", "N"), (3, 8, "DE", "A", "N")],
                               columns=["appln_id", "docdb_family_id", "appln_auth", "appln_kind", "granted"])
        success = pi.family_success(pi.success_members(pi.national_members(members)))
        self.assertEqual(success[7], 1.0)       # DE dropped: the EP covers Germany
        self.assertEqual(success[8], 0.0)       # DE alone still counts

    def test_small_portfolios_are_pulled_toward_the_average(self):
        means = pd.Series({"big": 3.0, "small": 3.0, "none": np.nan})
        counts = pd.Series({"big": 990.0, "small": 10.0, "none": 0.0})
        out = pi.shrink(means, counts, target=1.0, k=10)
        self.assertAlmostEqual(out["big"], (990 * 3 + 10) / 1000)
        self.assertAlmostEqual(out["small"], 2.0)          # half own value, half average
        self.assertAlmostEqual(out["none"], 1.0)           # no evidence: the average
        self.assertTrue(pi.shrink(means, counts, 1.0, 0).equals(means))

    def test_influence_within_cpc_subclass_and_year(self):
        values = pd.Series({1: 4.0, 2: 2.0, 3: 0.0, 4: 6.0, 5: np.nan})
        year = pd.Series({1: 2012, 2: 2012, 3: 2012, 4: 2012, 5: 2012})
        cpc = pd.DataFrame({"docdb_family_id": [1, 2, 3, 1, 4, 5],
                            "subclass": ["B60L", "B60L", "B60L", "H02J", "H02J", "B60L"]})
        out = pi.normalise_by_subclass_and_year(values, year, cpc, min_cohort=2)
        # B60L 2012 mean = 2 (families 1,2,3); H02J 2012 mean = 5 (families 1,4)
        self.assertAlmostEqual(out[1], (4 / 2 + 4 / 5) / 2)
        self.assertAlmostEqual(out[2], 1.0)
        self.assertAlmostEqual(out[3], 0.0)
        self.assertAlmostEqual(out[4], 6 / 5)
        self.assertTrue(np.isnan(out[5]))                   # missing stays missing
        small = pi.normalise_by_subclass_and_year(values, year, cpc, min_cohort=3)
        self.assertAlmostEqual(small[1], 2.0)                # H02J cohort (2 families) not used
        self.assertTrue(np.isnan(small[4]))

    def test_shared_portfolio_flags_kia_and_hyundai(self):
        links = pd.DataFrame({"docdb_family_id": [1, 2, 3, 1, 2, 3, 4, 5, 9],
                              "firm": ["KIA"] * 3 + ["HYUNDAI MOTOR"] * 5 + ["OTHER"]})
        out = pi.shared_portfolio(links, ["KIA", "HYUNDAI MOTOR", "OTHER"])
        self.assertEqual(out.loc["KIA", "shares_portfolio_with"], "HYUNDAI MOTOR")   # 3 of 3
        self.assertAlmostEqual(out.loc["KIA", "max_shared_family_share"], 1.0)
        self.assertEqual(out.loc["HYUNDAI MOTOR", "shares_portfolio_with"], "")      # 3 of 5 < 80%
        self.assertEqual(out.loc["OTHER", "shares_portfolio_with"], "")

    def test_ep_only_success_needs_enough_applications(self):
        rate, count = pi.ep_success(self.national, self.links, FIRMS, min_applications=2)
        self.assertEqual(rate["FIRM A"], 0.5)                     # EP of F1 granted, EP of F3 not
        self.assertTrue(np.isnan(rate["FIRM B"]))
        self.assertEqual(count["FIRM A"], 2)

    def test_rrf_by_hand(self):
        table = pd.DataFrame({"volume": [0.4, 0.4, 0.2], "influence": [2.0, 0.5, 3.0],
                              "success": [0.708, 1.0, 0.75], "globalization": [3.5, 1.0, 4.0]}, index=FIRMS)
        scores = pi.combine(table, WEIGHTS, "rrf", rrf_c=3)
        # points (c+1)/(c+position): 1st = 1, 2nd = 0.8, 3rd = 0.667; volume tie: both 1st
        self.assertAlmostEqual(scores["FIRM A"], 100 * (0.2 * 1 + 0.3 * 0.8 + 0.2 * 4 / 6 + 0.3 * 0.8))
        self.assertAlmostEqual(scores["FIRM B"], 80.0)
        self.assertAlmostEqual(scores["TOYOTA MOTOR"], 100 * (0.2 * 4 / 6 + 0.3 + 0.2 * 0.8 + 0.3))
        self.assertEqual(pi.final_rank(scores).to_dict(), {"FIRM A": 2, "FIRM B": 3, "TOYOTA MOTOR": 1})
        self.assertAlmostEqual(pi.contributions(table, WEIGHTS, "rrf", 3).sum(axis=1)["FIRM B"], 80.0)

    def test_mean_method_is_100_for_the_average_firm(self):
        table = pd.DataFrame({k: [1.0, 2.0, 3.0] for k in pi.INDICATORS}, index=FIRMS)
        self.assertAlmostEqual(pi.combine(table, WEIGHTS, "mean", 3)["FIRM B"], 100.0)

    def test_robustness_includes_every_scheme(self):
        table = pd.DataFrame({"volume": [0.4, 0.4, 0.2], "influence": [2.0, 0.5, 3.0],
                              "success": [0.708, 1.0, 0.75], "globalization": [3.5, 1.0, 4.0]}, index=FIRMS)
        ranks, corr = pi.robustness(table, WEIGHTS, "rrf", 3)
        self.assertIn("without influence", ranks.columns)
        self.assertIn("ours, mean method", corr.index)
        self.assertEqual(ranks["ours"].to_dict(), {"FIRM A": 2, "FIRM B": 3, "TOYOTA MOTOR": 1})

    def test_window_suggestion_stops_before_the_drop(self):
        table = pd.DataFrame({"priority_year": range(2010, 2023),
                              "families_with_a_grant_pct": [60, 61, 60, 62, 61, 60, 59, 58, 56, 50, 40, 25, 10]})
        self.assertEqual(pi.suggest_window_end(table), 2018)

    def test_window_check_table(self):
        table = pi.window_check_table(FAMILIES, MEMBERS, CITATIONS, 5, 2025).set_index("priority_year")
        self.assertEqual(table.loc[2012, "families"], 2)
        self.assertAlmostEqual(table.loc[2013, "families_with_a_grant_pct"], 200 / 3)
        self.assertAlmostEqual(table.loc[2012, "ep_applications_granted_pct"], 100.0)


class EndToEndTests(unittest.TestCase):
    """extract + score on a local SQLite PATSTAT with the same five families."""

    def test_extract_and_score(self):
        from sqlalchemy import Column, Float, Integer, String, create_engine
        from sqlalchemy.orm import declarative_base, sessionmaker

        Base = declarative_base()

        class App(Base):
            __tablename__ = "tls201_appln"
            appln_id = Column(Integer, primary_key=True)
            docdb_family_id = Column(Integer)
            earliest_filing_year = Column(Integer)
            earliest_publn_year = Column(Integer)
            appln_filing_year = Column(Integer)
            appln_auth = Column(String)
            appln_kind = Column(String)
            ipr_type = Column(String)
            granted = Column(String)
            docdb_family_size = Column(Integer)

        class CPC(Base):
            __tablename__ = "tls224_appln_cpc"
            id = Column(Integer, primary_key=True)
            appln_id = Column(Integer)
            cpc_class_symbol = Column(String)

        class Title(Base):
            __tablename__ = "tls202_appln_title"
            appln_id = Column(Integer, primary_key=True)
            appln_title = Column(String)

        class Abstract(Base):
            __tablename__ = "tls203_appln_abstr"
            appln_id = Column(Integer, primary_key=True)
            appln_abstract = Column(String)

        class FamCitation(Base):
            __tablename__ = "tls228_docdb_fam_citn"
            id = Column(Integer, primary_key=True)
            docdb_family_id = Column(Integer)
            cited_docdb_family_id = Column(Integer)

        class Unused(Base):
            __tablename__ = "unused"
            id = Column(Integer, primary_key=True)
            weight = Column(Float)

        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        db = sessionmaker(bind=engine)()
        publn = FAMILIES.set_index("docdb_family_id").first_publn_year
        prio = FAMILIES.set_index("docdb_family_id").priority_year
        for row in MEMBERS.itertuples():
            db.add(App(appln_id=row.appln_id, docdb_family_id=row.docdb_family_id,
                       earliest_filing_year=int(prio[row.docdb_family_id]),
                       earliest_publn_year=int(publn[row.docdb_family_id]), appln_filing_year=2014,
                       appln_auth=row.appln_auth, appln_kind=row.appln_kind, ipr_type="PI",
                       granted=row.granted, docdb_family_size=1))
            db.add(CPC(appln_id=row.appln_id, cpc_class_symbol="B60L  53/12"))
        db.add(App(appln_id=99, docdb_family_id=1, earliest_filing_year=2012, earliest_publn_year=9999,
                   appln_filing_year=2014, appln_auth="US", appln_kind="A", ipr_type="UM", granted="N"))
        for i, row in enumerate(CITATIONS.itertuples()):
            if row.citing_family >= 100:   # citing families outside the sector, with their publication year
                db.add(App(appln_id=1000 + i, docdb_family_id=row.citing_family, earliest_filing_year=2014,
                           earliest_publn_year=row.citing_year, appln_filing_year=2014, appln_auth="US",
                           appln_kind="A", ipr_type="PI", granted="N"))
            db.add(FamCitation(docdb_family_id=row.citing_family, cited_docdb_family_id=row.cited_family))
        db.commit()

        class LocalPatstat:
            def __init__(self, env="TEST"):
                self.env = env

            def orm(self):
                return db

            def df(self, query):
                return pd.read_sql(query.statement, engine)

        modules = {name: types.ModuleType(name) for name in (
            "epo", "epo.tipdata", "epo.tipdata.patstat", "epo.tipdata.patstat.database",
            "epo.tipdata.patstat.database.models")}
        modules["epo.tipdata.patstat"].PatstatClient = LocalPatstat
        models = modules["epo.tipdata.patstat.database.models"]
        for name, model in dict(TLS201_APPLN=App, TLS224_APPLN_CPC=CPC, TLS202_APPLN_TITLE=Title,
                                TLS203_APPLN_ABSTR=Abstract, TLS228_DOCDB_FAM_CITN=FamCitation,
                                TLS206_PERSON=Unused, TLS207_PERS_APPLN=Unused,
                                TLS230_APPLN_TECHN_FIELD=Unused, TLS901_TECHN_FIELD_IPC=Unused).items():
            setattr(models, name, model)
        project_modules = ("settings", "patstat_queries", "present_indicators", "04_present_score", "helpers")
        saved = {name: sys.modules.get(name) for name in (*modules, *project_modules)}
        try:
            with tempfile.TemporaryDirectory(prefix="team09-step3-") as folder:
                copy = Path(folder) / "project"
                shutil.copytree(PROJECT, copy, ignore=shutil.ignore_patterns("__pycache__", "outputs", ".git"))
                (copy / "outputs/step0").mkdir(parents=True)
                (copy / "outputs/step2").mkdir(parents=True)
                handoff = copy / "outputs/step0/sector_family_applicants.csv"
                APPLICANTS.assign(share=1.0).to_csv(handoff, index=False)
                (copy / "outputs/step0/handoff_manifest.json").write_text(json.dumps(
                    {"applicants_sha256": hashlib.sha256(handoff.read_bytes()).hexdigest()}))
                pd.DataFrame({"clean_name": FIRMS, "screening_reason": ["a", "b", "c"]}).to_csv(
                    copy / "outputs/step2/q4_player_screening.csv", index=False)
                pd.DataFrame({"clean_name": FIRMS + ["SOMEONE"], "is_recorded_company": [True, True, True, False]}).to_csv(
                    copy / "outputs/step2/q2_applicant_summary.csv", index=False)
                (copy / "outputs/step2/step2_run_manifest.json").write_text(json.dumps(
                    {"screen": {"present_window": [2012, 2013]}}))
                import yaml
                config = copy / "config/present_score.yaml"
                settings = yaml.safe_load(config.read_text(encoding="utf-8"))
                settings["present_score"].update(window=[2012, 2013], min_ep_applications=2,
                                                 min_families=2, small_portfolio_k=0)
                config.write_text(yaml.safe_dump(settings), encoding="utf-8")

                modules_backup = {}
                sys.modules.update(modules)
                for name in project_modules:
                    modules_backup[name] = sys.modules.pop(name, None)
                sys.path.insert(0, str(copy / "src"))
                import importlib
                step3 = importlib.import_module("04_present_score")
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    old_argv = sys.argv
                    try:
                        sys.argv = ["04_present_score.py", "extract"]
                        step3.main()
                        sys.argv = ["04_present_score.py", "score"]
                        step3.main()
                    finally:
                        sys.argv = old_argv
                sys.path.remove(str(copy / "src"))

                cached = pd.read_pickle(copy / "outputs/step3/cache/families.pkl")
                self.assertEqual(sorted(cached.docdb_family_id), [1, 2, 3, 4, 5])
                self.assertEqual(cached.set_index("docdb_family_id").first_publn_year[1], 2013)
                result = pd.read_csv(copy / "outputs/step3/present_score.csv", index_col="firm")
                self.assertAlmostEqual(result.loc["FIRM A", "influence"], 2.0)
                self.assertAlmostEqual(result.loc["TOYOTA MOTOR", "globalization"], 4.0)
                self.assertAlmostEqual(result.loc["FIRM B", "volume"], 0.4)
                self.assertAlmostEqual(result.loc["FIRM A", "success_ep_only"], 0.5)
                # success relative to the same priority year: 2012 mean 5/6, 2013 mean 7/12
                self.assertAlmostEqual(result.loc["FIRM A", "success_raw_share"], (2 / 3 + 3 / 4) / 2)
                self.assertAlmostEqual(result.loc["FIRM B", "success"], (1 / (5 / 6) + 1 / (7 / 12)) / 2)
                self.assertAlmostEqual(result.loc["FIRM A", "success"], ((2 / 3) / (5 / 6) + (3 / 4) / (7 / 12)) / 2)
                ranks = pd.read_csv(copy / "outputs/step3/robustness_ranks.csv", index_col=0)
                self.assertIn("strict: 5-year citations, raw grant share", ranks.columns)
                self.assertIn("influence: 5-year citations, CPC subclass x year", ranks.columns)
                self.assertTrue((copy / "outputs/step3/cache/cpc.pkl").is_file())
                self.assertIn("shares_portfolio_with", result.columns)
                self.assertEqual(result.loc["TOYOTA MOTOR", "role"], "client (benchmark)")
                # Toyota has 1 family in the window, below min_families = 2: indicators shown, but not scored
                self.assertTrue(result.loc["TOYOTA MOTOR", "present_status"].startswith("not scored"))
                self.assertTrue(np.isnan(result.loc["TOYOTA MOTOR", "score"]))
                self.assertEqual(result["rank"].dropna().astype(int).to_dict(), {"FIRM A": 1, "FIRM B": 2})
                self.assertEqual(list(ranks.index), ["FIRM A", "FIRM B"])
                self.assertIn("reference pool: all 2 companies with >= 2 families", ranks.columns)
                for name in ("01_window_check.png", "02_present_score.png", "03_leaderboard.png",
                             "window_check.csv", "robustness_ranks.csv", "score_manifest.json"):
                    self.assertTrue((copy / "outputs/step3" / name).is_file(), name)
                self.assertIn("PRESENT SCORE", out.getvalue())
        finally:   # put back only what this test replaced (clearing everything breaks scipy's lazy imports)
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
            db.close()
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
