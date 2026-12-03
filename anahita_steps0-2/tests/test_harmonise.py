"""Offline tests of the applicant name rules, using real PSN names seen on PROD.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harmonise import (applicant_counts, clean_with_dictionary, family_applicants, harmonise,  # noqa: E402
                       harmonised_name, to_group)


class TestGroupRules(unittest.TestCase):
    def check(self, name, expected, business_groups=False):
        self.assertEqual(to_group(name, business_groups), expected, name)

    def test_renamed_firms_and_ip_arms(self):
        self.check("DAIMLER AG", "MERCEDES-BENZ GROUP")
        self.check("FORD GLOBAL TECHNOLOGIES, LLC", "FORD MOTOR")
        self.check("GM GLOBAL TECHNOLOGY OPEREATIONS LLC", "GENERAL MOTORS")
        self.check("LSIS COMPANY", "LS ELECTRIC")
        self.check("PSA AUTOMOBILES", "STELLANTIS")

    def test_majority_owned_subsidiaries(self):
        self.check("AUDI", "VOLKSWAGEN GROUP")
        self.check("PORSCHE", "VOLKSWAGEN GROUP")
        self.check("DALIAN POWER SUPPLY COMPANY, STATE GRID LIAONING ELECTRIC POWER COMPANY", "STATE GRID (CN)")
        self.check("WUHAN BRANCH OF CHINA ELECTRIC POWER RESEARCH INSTITUTE", "STATE GRID (CN)")
        self.check("TOYOTA MOTOR EUROPE", "TOYOTA MOTOR")
        self.check("VOLVO CAR CORPORATION", "GEELY")

    def test_joint_ventures_stay_separate(self):
        for name in ("SAIC GENERAL MOTORS CORPORATION", "BEIJING HYUNDAI MOTOR COMPANY",
                     "FAW TOYOTA MOTOR CO., LTD.", "GAC TOYOTA MOTOR COMPANY",
                     "BEIJING FOTON DAIMLER AUTOMOTIVE COMPANY", "JIANGSU YUEDA KIA MOTORS CO., LTD."):
            self.check(name, name)

    def test_lookalike_names_are_not_merged(self):
        self.check("NOKIA OYJ", "NOKIA OYJ")                                  # contains "KIA"
        self.check("GUANGDONG KIA SEMICONDUCTOR TECHNOLOGY COMPANY",
                   "GUANGDONG KIA SEMICONDUCTOR TECHNOLOGY COMPANY")            # unrelated firm
        self.check("DAIMLER TRUCK AG", "DAIMLER TRUCK AG")                      # separate since 2021
        self.check("VOLVO TRUCK CORPORATION", "AB VOLVO")                        # AB Volvo, not Geely

    def test_business_groups_only_when_switched_on(self):
        self.check("KIA CORPORATION", "KIA", business_groups=False)
        self.check("KIA CORPORATION", "HYUNDAI MOTOR GROUP", business_groups=True)
        self.check("DENSO CORPORATION", "DENSO", business_groups=False)
        self.check("DENSO CORPORATION", "TOYOTA GROUP", business_groups=True)


class TestLegalFormCleaning(unittest.TestCase):
    def test_dotted_legal_forms(self):
        self.assertEqual(clean_with_dictionary("RENAULT S.A.S."), "RENAULT")
        self.assertEqual(clean_with_dictionary("ENEL X S.R.L."), "ENEL X")          # not "ENEL XSRL"
        self.assertEqual(clean_with_dictionary("TDK JOINT STOCK AGENCY"), "TDK")

    def test_other_alphabets_are_kept(self):
        self.assertEqual(clean_with_dictionary("ABB电动交通有限公司"), "ABB电动交通")  # Chinese legal form removed
        self.assertEqual(clean_with_dictionary("RWE股份公司"), "RWE")
        self.assertEqual(clean_with_dictionary("ELEKTROZUBEHÖR GMBH"), "ELEKTROZUBEHOER")
        self.assertNotEqual(clean_with_dictionary("현대자동차주식회사"), "")          # not erased

    def test_full_width_and_double_names(self):
        self.assertEqual(clean_with_dictionary("ワイトリシティ コーポレーションＷＩＴＲＩＣＩＴＹ ＣＯＲＰＯＲＡＴＩＯＮ"), "WITRICITY")
        self.assertEqual(clean_with_dictionary("ＴＤＫ株式会社"), "TDK")
        self.assertEqual(clean_with_dictionary("株式会社ＦＵＪＩ"), "FUJI")
        self.assertEqual(clean_with_dictionary("メタ システム エス ピー エー ＭＥＴＡ ＳＹＳＴＥＭ Ｓ Ｐ Ａ"), "META SYSTEM")
        self.assertEqual(clean_with_dictionary("丰田自动车株式会社 JP"), "丰田自动车株式会社 JP")  # 2-letter tail is not a name
        self.assertEqual(clean_with_dictionary("ブルートラムＢＬＵＥＴＲＡＭ"), "BLUETRAM")
        self.assertEqual(clean_with_dictionary("卡特彼勒SARL"), "卡特彼勒SARL")        # only a legal form
        self.assertEqual(clean_with_dictionary("株式会社日立建机TIERRA"), "日立建机TIERRA")  # one glued word


class TestRulesAddedInDecember(unittest.TestCase):
    """Rules added after the harmonisation check on the PROD names (docs/HARMONISATION_CHECK.md)."""
    def check(self, name, expected):
        self.assertEqual(harmonised_name(name), expected, name)

    def test_spellings_and_renames(self):
        self.check("AULTON NEW ENERGY AUTOMOBILE TECHNAOLOGY", "AULTON")
        self.check("NEXTEV USA", "NIO")
        self.check("WEILAI AUTOMOBILE TECHNOLOGY ANHUI", "NIO")
        self.check("TESLA MOTORS", "TESLA")
        self.check("BMW BAYERISCHE MOTOREN WERKE", "BMW")

    def test_subsidiaries(self):
        self.check("HUAWEI DIGITAL POWER TECHNOLOGIES", "HUAWEI")
        self.check("NINGDE CONTEMPORARY AMPEREX TECHNOLOGY", "CATL")
        self.check("ABB E MOBILITY B V", "ABB")
        self.check("NARI TECHNOLOGY", "STATE GRID (CN)")
        self.check("DONGFENG LIUZHOU MOTOR", "DONGFENG MOTOR")
        self.check("RENAULT TRUCKS", "AB VOLVO")                                    # Renault Trucks is AB Volvo's

    def test_names_in_chinese(self):
        self.check("奥迪股份公司", "VOLKSWAGEN GROUP")                                # Audi
        self.check("保时捷股份公司", "VOLKSWAGEN GROUP")                              # Porsche
        self.check("宝马股份公司", "BMW")
        self.check("福特全球技术公司", "FORD MOTOR")
        self.check("上海蔚來汽車有限公司", "NIO")
        self.check("奥動新能源汽車科技有限公司ＡＵＬＴＯＮ ＮＥＷ ＥＮＥＲＧＹ ＡＵＴＯＭＯＴＩＶＥ ＴＥＣＨＮＯＬＯＧＹ ＧＲＯＵＰ", "AULTON")

    def test_things_that_must_not_merge(self):
        for name in ("HONDA MASAKATSU", "BOSCH ANDREAS",                            # inventors, not firms
                     "NANTONG HUAWEI POWER EQUIPMENT", "SIEMENS ENERGY",             # unrelated / spun off
                     "ABB POWER GRIDS SWITZERLAND",                                  # Hitachi Energy since 2022
                     "BEIJING ENERGY TECHNOLOGY BRANCH OF GUODIAN NARI TECHNOLOGY",  # Guodian, not State Grid
                     "CHANGAN MINSHENG APLL LOGISTICS", "MITSUBISHI ELECTRIC"):
            self.check(name, clean_with_dictionary(name))
        self.check("光明充电装置欧洲有限公司", "光明充电装置欧洲")                     # 充电装置 = "charging device", not Denso

    def test_joint_ventures_stay_separate(self):
        for name in ("GAC WEILAI NEW ENERGY VEHICLE TECHNOLOGY", "BYD TOYOTA ELECTRIC VEHICLE TECHNOLOGY",
                     "DONGFENG MOTOR CO LTD DONGFENG NISSAN MOTOR", "SAIC GM WULING AUTOMOBILE",
                     "FAW TOYOTA MOTOR", "一汽丰田汽车有限公司"):
            self.assertEqual(harmonised_name(name), clean_with_dictionary(name), name)


class TestFractionalCounting(unittest.TestCase):
    def raw(self):
        # family 1: Ford under two records + Toyota; family 2: Audi alone; family 3: incomplete year
        return pd.DataFrame({
            "family_id":   [1, 1, 1, 2, 3],
            "year":        [2015, 2015, 2015, 2016, 2024],
            "person_id":   [10, 11, 12, 13, 14],
            "person_name": ["FORD GLOBAL TECHNOLOGIES LLC", "Ford Motor Co", "TOYOTA JIDOSHA KK", "AUDI AG", "BYD"],
            "psn_name":    ["FORD GLOBAL TECHNOLOGIES", "FORD MOTOR COMPANY", None, "AUDI", "BYD COMPANY"],
            "psn_sector":  ["COMPANY"] * 5,
            "han_name":    [""] * 5,
        })

    def test_same_firm_counts_once_per_family(self):
        fam_app = family_applicants(harmonise(self.raw()))
        family1 = fam_app[fam_app["family_id"] == 1].set_index("applicant")["share"]
        self.assertEqual(sorted(family1.index), ["FORD MOTOR", "TOYOTA MOTOR"])   # raw-name fallback for Toyota
        self.assertAlmostEqual(family1["FORD MOTOR"], 0.5)
        # every family sums to exactly 1
        for total in fam_app.groupby("family_id")["share"].sum():
            self.assertAlmostEqual(total, 1.0)

    def test_counts_use_complete_years_only(self):
        counts = applicant_counts(harmonise(self.raw()), "applicant")
        self.assertAlmostEqual(counts["VOLKSWAGEN GROUP"], 1.0)
        self.assertNotIn("BYD COMPANY", counts.index)   # 2024 is incomplete
        self.assertAlmostEqual(counts.sum(), 2.0)       # two complete-year families


if __name__ == "__main__":
    unittest.main()


class TestLegalFormsAndGold(unittest.TestCase):
    def test_method_a_examples_from_tutorial_11(self):
        from harmonise import clean_with_dictionary
        self.assertEqual(clean_with_dictionary("TOYOTA JIDOSHA KABUSHIKI KAISHA"), "TOYOTA JIDOSHA")
        self.assertEqual(clean_with_dictionary("KABUSHIKI KAISHA TOSHIBA"), "TOSHIBA")
        self.assertEqual(clean_with_dictionary("Siemens Aktiengesellschaft"), "SIEMENS")

    def test_group_rules_still_work_after_method_a(self):
        from harmonise import harmonised_name
        self.assertEqual(harmonised_name("FORD GLOBAL TECHNOLOGIES, LLC"), "FORD MOTOR")
        self.assertEqual(harmonised_name("Mercedes-Benz Group AG"), "MERCEDES-BENZ GROUP")
        self.assertEqual(harmonised_name("FAW-Toyota Motor Co., Ltd."), "FAW TOYOTA MOTOR")       # joint venture
        self.assertEqual(harmonised_name("HONDA MOTOR CO LTD"), harmonised_name("Honda Motor Company"))
        self.assertEqual(harmonised_name("NOKIA OYJ"), "NOKIA")

    def test_gold_standard_precision_recall(self):
        from harmonise import evaluate_on_gold, precision_recall_f1
        # tutorial 11 example: all four NOKIA names merged -> precision 0.5, recall 1
        r = precision_recall_f1(["n", "n", "n", "t"], ["x", "x", "x", "x"])
        self.assertAlmostEqual(r["precision"], 0.5)
        self.assertAlmostEqual(r["recall"], 1.0)
        gold = pd.DataFrame({"comp": ["HONDA MOTOR CO LTD", "Honda Motor Company", "AUDI AG", "VOLKSWAGEN AG"],
                             "Group": [1, 1, 2, 2]})
        table = evaluate_on_gold(gold)
        self.assertAlmostEqual(table.loc["method A + our group rules", "F1"], 1.0)

    def test_applicant_type_and_main_country(self):
        from harmonise import applicant_info
        h = pd.DataFrame({"family_id": [1, 2, 3, 4], "applicant": ["X", "X", "X", "U"],
                          "psn_sector": ["COMPANY", "COMPANY", "", "UNIVERSITY"], "ctry": ["JP", "JP", "US", ""]})
        info = applicant_info(h)
        self.assertEqual(info.loc["X", "type"], "firm")
        self.assertEqual(info.loc["X", "country"], "JP")
        self.assertEqual(info.loc["U", "type"], "university")
