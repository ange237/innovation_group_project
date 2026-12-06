"""Exercise the project handoff and Step 2 against a local, synthetic PATSTAT schema."""
from __future__ import annotations

import contextlib
import io
import json
import random
import re
import shutil
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent



class ProjectFlowTests(unittest.TestCase):
    def test_step1_handoff_and_complete_step2_preserve_the_step1_universe(self):
        self.assertTrue(PROJECT.is_dir(), "The project has not been built yet")
        import numpy as np
        import pandas as pd
        from sqlalchemy import Column, Date, Float, Integer, String, create_engine, event, text
        from sqlalchemy.orm import declarative_base, sessionmaker

        Base = declarative_base()

        class App(Base):
            __tablename__ = "tls201_appln"
            appln_id = Column(Integer, primary_key=True)
            docdb_family_id = Column(Integer)
            earliest_filing_year = Column(Integer)
            earliest_publn_year = Column(Integer)
            appln_filing_year = Column(Integer)
            appln_filing_date = Column(Date)
            appln_auth = Column(String)
            appln_nr = Column(String)
            appln_kind = Column(String)
            ipr_type = Column(String)
            granted = Column(String)
            docdb_family_size = Column(Integer)

        class CPC(Base):
            __tablename__ = "tls224_appln_cpc"
            id = Column(Integer, primary_key=True)
            appln_id = Column(Integer)
            cpc_class_symbol = Column(String)

        class Person(Base):
            __tablename__ = "tls206_person"
            person_id = Column(Integer, primary_key=True)
            person_name = Column(String)
            psn_name = Column(String)
            han_name = Column(String)
            psn_sector = Column(String)
            person_ctry_code = Column(String)

        class Link(Base):
            __tablename__ = "tls207_pers_appln"
            id = Column(Integer, primary_key=True)
            appln_id = Column(Integer)
            person_id = Column(Integer)
            applt_seq_nr = Column(Integer)
            invt_seq_nr = Column(Integer)

        class Title(Base):
            __tablename__ = "tls202_appln_title"
            appln_id = Column(Integer, primary_key=True)
            appln_title = Column(String)
            appln_title_lg = Column(String)

        class Abstract(Base):
            __tablename__ = "tls203_appln_abstr"
            appln_id = Column(Integer, primary_key=True)
            appln_abstract = Column(String)
            appln_abstract_lg = Column(String)

        class TechnField(Base):
            __tablename__ = "tls230_appln_techn_field"
            id = Column(Integer, primary_key=True)
            appln_id = Column(Integer)
            techn_field_nr = Column(Integer)
            weight = Column(Float)

        class FieldNames(Base):
            __tablename__ = "tls901_techn_field_ipc"
            id = Column(Integer, primary_key=True)
            techn_field_nr = Column(Integer)
            techn_field = Column(String)
            techn_sector = Column(String)

        engine = create_engine("sqlite:///:memory:")

        @event.listens_for(engine, "connect")
        def add_sql_functions(connection, connection_record):
            connection.create_function("rand", 0, random.random)
            connection.create_function("CONCAT", -1, lambda *xs: "".join("" if x is None else str(x) for x in xs))
            connection.create_function("REGEXP_REPLACE", 3, lambda value, pattern, replacement: re.sub(pattern, replacement, value))

        Base.metadata.create_all(engine)
        db = sessionmaker(bind=engine)()
        from datetime import date

        # These rows distinguish the submitted Step 1 from the previous Key_search.
        fixtures = [
            (1, 1, 2013, "PI", "B60L 53/12", "Solar charging station for electric vehicles", "en"),
            (2, 1, 2013, "PI", None, "Shared charging management", "en"),
            (3, 2, 2018, "PI", None, "Vehicle charging system with smart scheduling", "en"),
            (4, 3, 2019, "PI", "H02J 7/00", "Mobile phone battery charger", "en"),
            (5, 4, 2019, "PI", "B60L 53/80", "Battery swapping mechanism", "en"),
            (6, 5, 2020, "PI", "B60L 55/10", "Vehicle power transfer", "en"),
            (7, 6, 2020, "PI", "B60L 55/00", "Vehicle electrical equipment", "en"),
            (8, 7, 2020, "PI", None, "Vehicle-to-grid controller", "en"),
            (9, 8, 2021, "PI", "B60L 53/12", "Charging system for wind turbines", "en"),
            (10, 9, 2018, "PI", "H02S 10/00", "Photovoltaic power", "en"),
            (11, 10, 2015, "PI", "F03D 1/00", "Wind turbine", "en"),
            (12, 11, 2020, "UM", "B60L 53/12", "Utility model", "en"),
            (13, 12, 2013, "PI", "B60L 53/12", "Charging system without applicant", "en"),
            (14, 13, 2025, "PI", "B60L 53/12", "Recent charging system", "en"),
            (15, 14, 2019, "PI", None, "Vehicle charging system", "de"),
            (16, 15, 1999, "PI", "B60L 53/12", "Old vehicle charging family", "en"),
            (17, 1, 2026, "PI", None, "Late member of an eligible family", "en"),
            (18, 15, 2020, "PI", "B60L 53/12", "Recent member of an old family", "en"),
            (19, 16, 2000, "PI", "B60L53/12", "Electric vehicle charging", "en"),
            (20, 17, 2010, "PI", "B60L53/80", "Electric vehicle charging", "en"),
            (21, 18, 2022, "PI", "B60L53/12", "Electric vehicle charging", "en"),
        ]
        for aid, family, year, kind, cpc, title, language in fixtures:
            db.add(App(appln_id=aid, docdb_family_id=family, earliest_filing_year=year,
                       earliest_publn_year=year + 1, appln_filing_year=year,
                       appln_filing_date=date(year, 1, 1), appln_auth=("EP", "US", "CN", "JP", "KR", "DE", "WO")[(aid-1)%7], appln_nr=str(aid),
                       appln_kind="W1" if aid % 7 == 0 else "A1", ipr_type=kind, granted="Y", docdb_family_size=2))
            if cpc:
                db.add(CPC(id=aid, appln_id=aid, cpc_class_symbol=cpc))
            db.add(Title(appln_id=aid, appln_title=title, appln_title_lg=language))
            db.add(Abstract(appln_id=aid, appln_abstract=title + " with advanced electrical conversion technology.", appln_abstract_lg=language))
            if family != 12:
                db.add(Person(person_id=aid, person_name=f"Firm {aid} Ltd", psn_name=f"Firm {aid}",
                              psn_sector="UNIVERSITY" if aid == 2 else "COMPANY", person_ctry_code="IT"))
                db.add(Link(id=aid, appln_id=aid, person_id=aid, applt_seq_nr=1, invt_seq_nr=0))
                db.add(Link(id=aid + 100, appln_id=aid, person_id=aid, applt_seq_nr=0, invt_seq_nr=1))
            db.add(TechnField(id=aid, appln_id=aid, techn_field_nr=1, weight=1.0))
        db.add(CPC(id=100, appln_id=9, cpc_class_symbol="F03D 1/00"))
        db.add(FieldNames(id=1, techn_field_nr=1, techn_field="Electrical machinery", techn_sector="Electrical engineering"))
        db.commit()

        class LocalPatstat:
            def __init__(self, env="TEST"):
                self.env = env

            def orm(self):
                return db

            def df(self, query):
                return pd.read_sql(query.statement if hasattr(query, "statement") else query, engine)

            def sql_query(self, query, use_legacy_sql=False):
                return pd.read_sql(text(query), engine).to_dict("records")

        modules = {name: types.ModuleType(name) for name in (
            "epo", "epo.tipdata", "epo.tipdata.patstat", "epo.tipdata.patstat.database",
            "epo.tipdata.patstat.database.models")}
        modules["epo.tipdata.patstat"].PatstatClient = LocalPatstat
        model_module = modules["epo.tipdata.patstat.database.models"]
        for name, model in dict(TLS201_APPLN=App, TLS224_APPLN_CPC=CPC, TLS206_PERSON=Person,
                                TLS207_PERS_APPLN=Link, TLS202_APPLN_TITLE=Title,
                                TLS203_APPLN_ABSTR=Abstract, TLS230_APPLN_TECHN_FIELD=TechnField,
                                TLS901_TECHN_FIELD_IPC=FieldNames).items():
            setattr(model_module, name, model)
        old_modules = dict(sys.modules)
        sys.modules.update(modules)
        project_modules = ("settings", "helpers", "harmonise", "patstat_queries", "01_extract", "02_clean", "landscape")
        for name in project_modules:
            sys.modules.pop(name, None)
        try:
            with tempfile.TemporaryDirectory(prefix="team09-flow-") as folder:
                copied = Path(folder) / "team09_step0_step2"
                shutil.copytree(PROJECT, copied, ignore=shutil.ignore_patterns("__pycache__", "outputs"))
                sys.path.insert(0, str(copied / "src"))
                import importlib
                extract = importlib.import_module("01_extract")
                clean = importlib.import_module("02_clean")
                landscape = importlib.import_module("landscape")
                queries = importlib.import_module("patstat_queries")
                sql = str(queries.sector_family_ids().statement).upper()
                self.assertIn("UNION ALL", sql)
                with contextlib.redirect_stdout(io.StringIO()):
                    original_argv = sys.argv
                    try:
                        sys.argv = ["01_extract.py"]
                        extract.main()
                        clean.main()
                        exported = pd.read_csv(copied / "outputs/step0/sector_family_applicants.csv")
                        three = exported[exported.family_id.eq(1)]
                        self.assertEqual(len(three), 3)
                        self.assertAlmostEqual(three.share.sum(), 1)
                        sys.argv = ["landscape.py"]
                        landscape.main()
                    finally:
                        sys.argv = original_argv
                volume = pd.read_csv(copied / "outputs/step1/volume_per_year.csv")
                complete = volume[volume.level.eq("application") & volume.scope.eq("EV Charging Systems") & volume.series.eq("all")]
                # Application 18 is dated 2020 although its family originated before 2000.
                self.assertGreaterEqual(int(complete.loc[complete.year.eq(2020), "n"].sum()), 3)
                self.assertNotIn(15, exported.family_id.values)
                self.assertIn(2025, exported.year.values)
                growth = pd.read_csv(copied / "outputs/step1/growth_by_base_year.csv")
                self.assertIn(2010, growth["base year"].values)
                annual = pd.read_csv(copied / "outputs/step2/q1_concentration_annual.csv")
                self.assertEqual(annual.year.max(), 2025)
                self.assertTrue(annual.loc[annual.year.gt(2022), "incomplete"].all())
                for filename in ("01_volume_per_year.png", "02_volume_three_datings.png", "03_growth_vs_all_patents.png",
                                 "04_cpc_mix_over_time.png", "05_wipo_sectors.png", "06_filing_offices_over_time.png",
                                 "07_applicant_countries_over_time.png"):
                    self.assertTrue((copied / "outputs/step1" / filename).is_file(), filename)
                for filename in ("cpc_subclass_shares.csv", "country_shares.csv", "wipo_sector_shares.csv"):
                    self.assertTrue((copied / "outputs/step1" / filename).is_file())
                self.assertTrue((copied / "outputs/step2/q3_specialization_rta.csv").is_file())
                pest = pd.read_csv(copied / "outputs/step2/pest/pest_matrix.csv")
                self.assertEqual(set(pest.pillar), {"Political", "Economic", "Social", "Technological"})
                self.assertTrue((copied / "outputs/step2/pest/iea_01_ev_demand.png").is_file())
                self.assertIn("official_policy_evidence_requires_interpretation", set(pest.evidence_status))
                for filename in ("policy_allocations.csv", "public_support_by_country.csv", "electricity_prices_all.csv",
                                 "electricity_prices_selected.csv", "social_time_series.csv", "pest_05_public_support.png",
                                 "pest_06_electricity_prices.png", "pest_07_social_trends.png"):
                    self.assertTrue((copied / "outputs/step2/pest" / filename).is_file(), filename)
                self.assertEqual(len(pd.read_csv(copied / "outputs/step2/pest/social_time_series.csv")), 42)
                self.assertIn("S_US_EV_CONSIDER", set(pest.factor_id))
                # Reviewed associations must be counted separately from automatic proposals.
                self.assertFalse((copied / "outputs/step2/sdg_review_template.csv").exists())
                with contextlib.redirect_stdout(io.StringIO()):
                    landscape.section_sdg(landscape.load_step0_applicants())
                template = pd.read_csv(copied / "outputs/step2/sdg_review_template.csv")
                self.assertFalse(template.empty)
                reviewed = template.head(1).copy()
                reviewed["decision"] = "accepted"
                reviewed["target"] = "7.2"
                reviewed.to_csv(copied / "config/sdg_review.csv", index=False)
                with contextlib.redirect_stdout(io.StringIO()):
                    landscape.section_sdg(landscape.load_step0_applicants())
                accepted = pd.read_csv(copied / "outputs/step2/sdg_accepted_associations.csv")
                self.assertEqual(len(accepted), 1)
                # A config change cannot silently reuse names selected in another environment.
                config = copied / "config/sector.yaml"
                config.write_text(config.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    landscape.load_step0_applicants()
                sys.path.remove(str(copied / "src"))
        finally:
            for name in project_modules + tuple(modules):
                if name in old_modules:
                    sys.modules[name] = old_modules[name]
                else:
                    sys.modules.pop(name, None)
            db.close()
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
