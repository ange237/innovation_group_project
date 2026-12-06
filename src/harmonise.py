"""Applicant name harmonisation (Step 0 cleaning, section 10 of the notebook).

1. PATSTAT's PSN name (EPO standardised) as the base, raw name as fallback.
2. Method A of tutorial 11: remove legal forms (CO, LTD, KK, AG...) and punctuation.
3. Our own rules on top: merge renamed firms, IP-holding arms and
   majority-owned subsidiaries. Groups are defined as they exist today
   (Daimler -> Mercedes-Benz Group, PSA -> Stellantis), because the client would
   acquire or partner with today's company.
4. Joint ventures (typically 50/50 in China) are never merged into either parent.

Step 0 author: Anahita Karami (name rules, and their check on the PROD names in
docs/HARMONISATION_CHECK.md). Names in non-Latin alphabets are kept and the country
coverage per applicant is reported thanks to Mirco Orlandi's version.

Final version: Anahita's and Mirco's rules above, plus
- Unicode NFKC normalisation, so full-width letters (ＴＤＫ, ＡＵＬＴＯＮ) read as TDK, AULTON;
- Japanese/Korean legal forms (株式会社, 有限会社, 주식회사) removed like the Chinese ones;
- LG Chem's charging and battery filings under the label LG ENERGY SOLUTION (see its rule);
- merges checked on the PROD names: Aulton + Shanghai Dianba (321 of Dianba's 331 families
  are co-filed with Aulton), China Southern Power Grid + its provincial grids, WiTricity, GE,
  Noodoe, Rivian, Sungrow, Bozhon, Mahle and NIO's subsidiaries.

No database connection here, so the rules can be tested offline.
"""
import re
import unicodedata
from math import comb

import pandas as pd

from helpers import complete_years

# ---------------------------------------------------------------- method A (tutorial 11, section 2.2)
# Legal-form words to remove (extend the set for the countries of your sector)
LEGAL_FORMS = {
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "LLC", "LP", "PLC",
    "GMBH", "AG", "KG", "MBH", "SE", "SA", "SAS", "SPA", "SRL", "BV", "NV", "AB", "AS", "ASA", "OY", "OYJ",
    "KK", "KABUSHIKI", "KAISHA", "LTDA", "PTY", "THE", "AKTIENGESELLSCHAFT", "GESELLSCHAFT", "AKTIEN",
}
# Legal forms written as several words: English translations of "kabushiki kaisha" / "gufen gongsi"
LEGAL_PHRASES = ("JOINT STOCK AGENCY", "JOINT STOCK COMPANY", "JOINT STOCK")
# Chinese legal forms are written without spaces, glued to the end of the name
CHINESE_LEGAL_FORMS = re.compile(r"(股份有限公司|有限责任公司|有限公司|股份公司|公司|株式会社|有限会社|주식회사)$")
# Japanese and Korean legal forms can also come first: 株式会社LG化学 -> LG化学
EAST_ASIAN_LEGAL_PREFIX = re.compile(r"^(株式会社|有限会社|주식회사)")
GERMAN_LETTERS = {"Ä": "AE", "Ö": "OE", "Ü": "UE", "ß": "SS"}


def clean_with_dictionary(name):
    """Upper-case, drop punctuation, and drop legal-form words at the start and at the end.

    Letters of any alphabet are kept (Chinese, Korean, Japanese names are not erased;
    this improvement comes from Mirco Orlandi's version). German umlauts are written out
    (ZUBEHÖR = ZUBEHOER), and legal forms written with dots (S.A.S., S.R.L.) are
    recognised: after the dots are removed, single letters are joined again (S A S -> SAS).
    """
    text = unicodedata.normalize("NFKC", str(name)).upper()   # full-width ＴＤＫ -> TDK
    for letter, spelled in GERMAN_LETTERS.items():
        text = text.replace(letter, spelled)
    words = re.sub(r"[^\w\s]", " ", text).replace("_", " ").split()
    words = _join_single_letters(words)
    changed = True
    while changed and words:
        changed = False
        text = " ".join(words)
        for phrase in LEGAL_PHRASES:                 # "TDK JOINT STOCK AGENCY" -> "TDK"
            if text.endswith(" " + phrase):
                words = text[: -len(phrase) - 1].split()
                changed = True
                break
        if words and CHINESE_LEGAL_FORMS.search(words[-1]):   # "ABB电动交通有限公司" -> "ABB电动交通"
            words[-1] = CHINESE_LEGAL_FORMS.sub("", words[-1])
            if not words[-1]:
                words.pop()
            changed = True
        while words and words[-1] in LEGAL_FORMS:    # e.g. "TOYOTA JIDOSHA KABUSHIKI KAISHA" -> "TOYOTA JIDOSHA"
            words.pop()
            changed = True
    while words and words[0] in LEGAL_FORMS:         # e.g. "KABUSHIKI KAISHA TOSHIBA" -> "TOSHIBA"
        words.pop(0)
    if words and EAST_ASIAN_LEGAL_PREFIX.search(words[0]):   # "株式会社LG化学" -> "LG化学"
        words[0] = EAST_ASIAN_LEGAL_PREFIX.sub("", words[0])
        if not words[0]:
            words.pop(0)
    return " ".join(words)


def _join_single_letters(words):
    """Join single letters that spell a legal form: ['RENAULT','S','A','S'] -> ['RENAULT','SAS'].

    Only the letters that form a known legal form are joined, so 'ENEL X S R L'
    becomes 'ENEL X SRL' (and then 'ENEL X'), never 'ENEL XSRL'.
    """
    out, run = [], []
    for w in words + [""]:
        if len(w) == 1 and "A" <= w <= "Z":
            run.append(w)
            continue
        for start in range(len(run) - 1):            # longest ending that is a legal form
            if "".join(run[start:]) in LEGAL_FORMS:
                run = run[:start] + ["".join(run[start:])]
                break
        out.extend(run)
        run = []
        if w:
            out.append(w)
    return out


def applicant_type(psn_sector):
    "Translate the PATSTAT psn_sector into the types used in the deck (tutorial 11, section 2.3)."
    s = str(psn_sector).upper()
    if "UNIVERSITY" in s:
        return "university"
    if "COMPANY" in s:
        return "firm"
    if "GOV" in s:
        return "government / non-profit"
    if "HOSPITAL" in s:
        return "hospital"
    if "INDIVIDUAL" in s:
        return "individual"
    return "unknown"

GROUP_RULES = {
    # --- rules of the first version (Step 0, November 2026)
    "STATE GRID (CN)":     [r"\bSTATE GRID\b", r"\bCHINA ELECTRIC POWER RESEARCH INST",   # wholly owned provincial companies and institutes
                            r"(?<!GUODIAN )\bNARI\b",                            # NARI Group: State Grid's research and equipment arm (Guodian NARI is not)
                            "国家电网", "国网"],
    "TOYOTA MOTOR":        [r"\bTOYOTA MOTOR\b", r"\bTOYOTA JIDOSHA\b", "丰田自动车", "トヨタ自動車"],          # English / Japanese name, regional subsidiaries
    "TOYOTA INDUSTRIES":   [r"\bTOYOTA INDUSTRIES\b", r"\bTOYOTA JIDOSHOKKI\b", "丰田自动织机", "豊田自動織機"],
    "DENSO":               [r"\bDENSO\b", "^电装", "デンソー"],         # anchored: 充电装置 means "charging device"
    "AISIN":               [r"\bAISIN\b", "^爱信"],
    "HYUNDAI MOTOR":       [r"\bHYUNDAI MOTOR\b", "现代自动车", "现代汽车", "현대자동차"],
    "KIA":                 [r"^KIA\b", "^起亚", "^기아"],                                            # name must START with KIA
    "HYUNDAI MOBIS":       [r"\bHYUNDAI MOBIS\b"],
    "MERCEDES-BENZ GROUP": [r"\bDAIMLER\b(?! TRUCK)", r"\bMERCEDES[- ]BENZ\b(?! TURK)",
                            "戴姆勒(?!卡车)", "梅赛德斯"],  # Daimler Truck and Mercedes-Benz Turk are separate since 2021
    "VOLKSWAGEN GROUP":    [r"\bVOLKSWAGEN\b", r"\bAUDI\b", r"\bPORSCHE\b", "^大众汽车", "^奥迪", "保时捷", "波尔希"],      # VW owns ~100% of Audi, ~75% of Porsche AG
    "STELLANTIS":          [r"\bSTELLANTIS\b", r"\bPSA AUTOMOBILES\b", r"\bPEUGEOT\b", r"\bCITROEN\b",
                            r"\bFIAT CHRYSLER\b", r"\bFCA US\b", r"\bOPEL\b", "标致", "雪铁龙"],    # PSA + FCA merged in 2021
    "FORD MOTOR":          [r"\bFORD GLOBAL TECH", r"\bFORD MOTOR\b", "^福特(全球|环球)技术", "^福特汽车"],             # Ford's IP-holding arm
    "GENERAL MOTORS":      [r"\bGM GLOBAL TECH", r"\bGENERAL MOTORS\b", "^通用汽车", "^通用全球科技"],           # GM's IP-holding arm
    "PANASONIC":           [r"\bPANASONIC\b", "^松下", "パナソニック"],                                     # incl. Panasonic Intellectual Property
    "LS ELECTRIC":         [r"\bLSIS\b", r"\bLS ELECTRIC\b", r"\bLS INDUSTRIAL SYSTEMS\b"],  # LSIS renamed LS Electric in 2020
    "BAIC GROUP":          [r"\bBAIC\b", r"\bBEIJING ELECTRIC VEHICLE\b"],         # BJEV is BAIC's EV subsidiary
    "GEELY":               [r"\bGEELY\b", r"\bVOLVO CAR", "吉利", "沃尔沃汽车"],                         # Volvo Cars (not AB Volvo trucks) is Geely-owned

    # --- added after the harmonisation check of December 2026 (docs/HARMONISATION_CHECK.md)
    # spelling variants and renamed firms
    "AULTON":              [r"^AULTON\b", r"AULTON NEW ENERGY", "奥動|奥动",           # 4 spellings of the same battery-swap company
                            r"\bSHANGHAI DIANBA NEW ENERGY\b", "電巴新能源|电巴新能源"],  # Shanghai Dianba: 321 of its 331 families co-filed with Aulton
    "NIO":                 [r"^NIO\b", r"\bNEXTEV\b", r"^WEILAI (AUTOMOBILE|AUTO|POWER)\b", "蔚来", "蔚來",
                            r"^(SHANGHAI|WUHAN|ANHUI|HEFEI|BEIJING|NANJING) NIO\b"],  # NIO's subsidiaries; NextEV renamed NIO in 2016; Weilai = NIO in Chinese
    "TESLA":               [r"^TESLA\b", "^特斯拉"],                                          # Tesla Motors renamed Tesla in 2017
    "BMW":                 [r"^BMW\b", r"\bBAYERISCHE MOTOREN WERKE\b", "宝马"],          # incl. BMW Brilliance (BMW 75% since 2022)
    # wholly or majority-owned subsidiaries
    "BYD":                 [r"\bBYD\b", "比亚迪"],                                          # BYD Auto, BYD Semiconductor, BYD battery plants
    "HONDA MOTOR":         [r"^HONDA (MOTOR|RESEARCH|ACCESS|AUTOMOBILE|R ?D|GIKEN)\b", "本田技研", "^本田汽车"],  # not inventors named Honda
    "NISSAN MOTOR":        [r"^NISSAN\b", "日产自动车", "^日产汽车", "日産自動車"],
    "RENAULT":             [r"^RENAULT\b(?! (TRUCKS|V I)\b)"],                   # Renault Trucks belongs to AB Volvo                                        # incl. Renault Korea (ex Renault Samsung), majority Renault
    "ROBERT BOSCH":        [r"^ROBERT BOSCH\b", r"^BOSCH (AUTOMOTIVE|GLOBAL|POWER|REXROTH|CHARGING)\b", r"^BSH BOSCH\b",
                            "博世"],                                             # BSH: 100% Bosch since 2015; not inventors named Bosch
    "SIEMENS":             [r"^SIEMENS\b(?! (ENERGY|GAMESA))", "^西门子(?!能源)"],  # Siemens Energy (and its Gamesa) spun off in 2020
    "ABB":                 [r"^ABB(?![A-Z])(?! POWER GRIDS)"],                      # ABB Power Grids is Hitachi Energy since 2022; not ABBOTT
    "VALEO":               [r"^VALEO\b", "^法雷奥"],                                          # Valeo bought Siemens' half of Valeo Siemens eAutomotive in 2022
    "PHOENIX CONTACT":     [r"^PHOENIX CONTACT\b"],
    "DELTA ELECTRONICS":   [r"^DELTA ELECTRONICS\b"],
    "HUAWEI":              [r"^HUAWEI\b(?! ELECTRIC)", "^华为"],                                         # Huawei Digital Power is wholly owned; NANTONG/ZHANGJIAGANG HUAWEI are unrelated
    "CATL":                [r"\bCONTEMPORARY AMPEREX\b", "宁德时代"],                          # incl. Ningde Contemporary Amperex
    "LG ENERGY SOLUTION":  [r"^LG CHEM(ICAL)?\b", r"^LG ENERGY SOLUTION\b", r"^LG NEW ENERGY\b",
                            "^LG化学", "^LG新能源", "^LG화학", "^LG에너지솔루션"],      # LG Chem's battery business and its patents were spun off as LG Energy Solution in Dec 2020 (LG Chem keeps ~82%); one label for both
    "CHINA FAW":           [r"\bFAW\b"],                                          # FAW Jiefang, FAW Benteng
    "DONGFENG MOTOR":      [r"^DONGFENG\b"],                                       # Dongfeng Liuzhou (75%) etc.; its JVs are listed below
    "GAC GROUP":           [r"^GAC\b", r"^GUANGZHOU AUTOMOBILE GROUP\b"],          # GAC Aion (EON/EAN), GAC Energy
    "SAIC MOTOR":          [r"^SAIC MOTOR\b", r"\bSAIC ANYO\b"],                   # Anyo Charging is SAIC's charging company
    "CHANGAN AUTOMOBILE":  [r"\bCHANGAN (AUTOMOBILE|NEW ENERGY|KUAYUE|KAICHENG)\b"],
    "CHERY":               [r"^CHERY\b"],
    "GREAT WALL MOTOR":    [r"^GREAT WALL (MOTOR|AUTOMOBILE)\b"],
    "XPENG":               [r"\bXPENG\b"],
    "XIAOMI":              [r"^XIAOMI\b"],
    "CHINA SOUTHERN POWER GRID": [r"\bSOUTHERN POWER GRID\b", "南方电网",
                            r"\b(GUANGDONG|GUANGXI|YUNNAN|GUIZHOU|HAINAN) POWER GRID",   # its five provincial grids, as for State Grid
                            r"^SHENZHEN POWER SUPPLY BUREAU\b", r"\bCO LTD CSG$",
                            r"^CSG (DIGITAL POWER GRID|POWER GRID TECHNOLOGY|POWER STORAGE|POWER GENERATION)\b"],  # not CSG SPOLKA (Polish), not CSG SMART (ownership unverified)
    "STAR CHARGE (WANBANG)": [r"^WANBANG\b", r"\bJIANGSU WANBANG\b", r"\bSTAR CHARGE\b"],
    "TELD":                [r"\bTELD\b"],
    "XJ GROUP":            [r"^XUJI (ELECTRIC|GROUP)\b", r"^XJ (POWER|GROUP|METERING)\b",
                            r"\b(XUCHANG|BEIJING) XJ\b", r"\bBEIJING XUJI\b"],       # owned by China Electrical Equipment Group since 2021
    # --- checked one by one on the PROD names
    "WITRICITY":           [r"^WITRICITY$", "ワイトリシティ"],                         # Japanese filings of WiTricity Corp. (WITRICITY AI TECH left apart)
    "GE GENERAL ELECTRIC": [r"^GE GENERAL ELECTRIC\b", r"^GENERAL ELECTRIC\b", "^通用电气"],  # 通用电气 = General Electric (not 通用汽车 = GM); not HENAN PINGGAO GENERAL ELECTRIC
    "NOODOE":              [r"^NOODOE\b"],                                          # NOODOE and NOODOE GROUP
    "RIVIAN":              [r"^RIVIAN\b"],                                          # Rivian IP Holdings is Rivian's IP-holding arm
    "SUNGROW POWER SUPPLY": [r"\bSUNGROW\b", "阳光电源"],                         # incl. Sungrow Charging Technology, Hefei/Nanjing units
    "BOZHON PRECISION INDUSTRY TECHNOLOGY": [r"^BOZHON PRECISION\b", "博众精工"],
    "MAHLE INTERNATIONAL": [r"^MAHLE\b"],                                           # incl. Mahle Behr, Mahle Suzhou (not inventor MAHLEIN)
    "AB VOLVO":            [r"^AB VOLVO\b", r"^VOLVO (TRUCK|CONSTRUCTION|PENTA|LASTVAGNAR|AUTONOMOUS|BUS|GROUP)",
                            r"^RENAULT (TRUCKS|V I)\b"],  # trucks, not Volvo Cars
}

# Business groups WITHOUT majority ownership; merged only if use_business_groups is true
BUSINESS_GROUPS = {
    "HYUNDAI MOTOR GROUP": ["HYUNDAI MOTOR", "KIA", "HYUNDAI MOBIS"],
    "TOYOTA GROUP":        ["TOYOTA MOTOR", "TOYOTA INDUSTRIES", "DENSO", "AISIN"],
}

JOINT_VENTURES = [   # kept as separate applicants, never merged into a parent
    r"\bSAIC[- ]GENERAL MOTORS\b", r"\bSAIC[- ]VOLKSWAGEN\b", r"\bSAIC[- ]GM WULING\b", r"\bFAW[- ]VOLKSWAGEN\b",
    r"\bFAW[- ]TOYOTA\b", r"\bFAW[- ]MAZDA\b", r"\bGAC[- ](TOYOTA|HONDA|NIO|FIAT|MITSUBISHI)\b",
    r"\bGUANGQI HONDA\b", r"\bBEIJING HYUNDAI\b", r"\bYUEDA KIA\b",
    r"\bFOTON DAIMLER\b", r"\bBEIJING BENZ\b", r"\bBYD[- ](TOYOTA|DAIMLER)\b",
    r"\bDONGFENG[- ](NISSAN|HONDA|PEUGEOT|CITROEN|RENAULT|YUEDA)\b", r"\bCHANGAN[- ](FORD|MAZDA)\b",
    r"\bGAC WEILAI\b",                                                              # GAC-NIO in Chinese
    "北京现代", "悦达起亚", "上汽通用", "上汽大众", "一汽大众", "一汽丰田", "广汽丰田", "广汽本田",
    "东风日产", "东风本田", "广汽蔚来", "北京奔驰",                                    # the same joint ventures in Chinese
]

ALL_GROUPS = set(GROUP_RULES) | set(BUSINESS_GROUPS)


def to_group(name, use_business_groups=False):
    """Harmonised applicant for one (PSN) name: its group, or the name itself."""
    if any(re.search(p, name) for p in JOINT_VENTURES):
        return name
    for group, patterns in GROUP_RULES.items():
        if any(re.search(p, name) for p in patterns):
            if use_business_groups:
                for big_group, members in BUSINESS_GROUPS.items():
                    if group in members:
                        return big_group
            return group
    return name


def clean_names(applicants_raw):
    """Upper-case and strip the name columns; missing names become ''."""
    out = applicants_raw.copy()
    for col in ("person_name", "psn_name", "psn_sector", "han_name", "ctry"):
        if col in out:
            out[col] = out[col].fillna("").astype(str).str.strip().str.upper()
    return out


def harmonised_name(name, use_business_groups=False, legal_forms=True):
    """One PATSTAT name -> harmonised applicant: (method A) then our group rules."""
    base = clean_with_dictionary(name) if legal_forms else name
    return to_group(base, use_business_groups)


def harmonise(applicants_raw, use_business_groups=False, legal_forms=True):
    """Add the column 'applicant': PSN name (raw name if PSN is missing), legal forms removed, group rules."""
    out = clean_names(applicants_raw)
    base_name = out["psn_name"].where(out["psn_name"] != "", out["person_name"])
    name_map = {n: harmonised_name(n, use_business_groups, legal_forms) for n in base_name.unique()}
    out["applicant"] = base_name.map(name_map)
    return out


def applicant_info(harmonised):
    """One row per applicant: its type and its country (the most frequent known one, tutorial 11)."""
    df = harmonised[harmonised["applicant"] != ""]
    types = df.assign(type=df["psn_sector"].map(applicant_type)).groupby("applicant")["type"].agg(
        lambda t: t.value_counts().index[0])
    known = df[df["ctry"] != ""].drop_duplicates(["family_id", "applicant", "ctry"])
    country = known.groupby("applicant")["ctry"].agg(lambda c: c.value_counts().index[0])
    result = pd.DataFrame({"type": types, "country": country}).rename_axis("applicant")
    # how many of the applicant's families have a known country (added by Mirco Orlandi)
    total = df.groupby("applicant")["family_id"].nunique()
    known_n = known.groupby("applicant")["family_id"].nunique()
    result["country_known_families"] = known_n.reindex(result.index, fill_value=0).astype(int)
    result["country_family_coverage_pct"] = 100 * result["country_known_families"] / total.reindex(result.index)
    return result


def applicant_psn_ids(harmonised):
    """The PATSTAT psn_ids behind each harmonised applicant (to find its first patent ever)."""
    ids = harmonised.loc[harmonised["applicant"] != "", ["applicant", "psn_id"]].dropna()
    ids = ids[pd.to_numeric(ids["psn_id"], errors="coerce") > 0]
    return ids.astype({"psn_id": "int64"}).drop_duplicates()


# ---------------------------------------------------------------- gold standard (tutorial 11, section 2.4)

def pairs_inside(group_sizes):
    "Number of pairs of names inside groups of the given sizes: n(n-1)/2 for each group."
    return sum(comb(int(n), 2) for n in group_sizes)


def precision_recall_f1(gold_groups, predicted_groups):
    "Pairwise precision, recall and F1 of a predicted grouping against the gold groups."
    df = pd.DataFrame({"gold": list(gold_groups), "pred": list(predicted_groups)})
    tp = pairs_inside(df.groupby(["gold", "pred"]).size())         # merged by you and in the gold standard
    tp_fp = pairs_inside(df.groupby("pred").size())                # all the pairs you merged
    tp_fn = pairs_inside(df.groupby("gold").size())                # all the pairs that belong together
    precision = tp / tp_fp if tp_fp else 1.0
    recall = tp / tp_fn if tp_fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"groups found": df["pred"].nunique(), "precision": precision, "recall": recall, "F1": f1}


def evaluate_on_gold(gold):
    """Compare three harmonisation methods on the hand-labelled names (columns comp, Group)."""
    names = gold["comp"].astype(str).str.strip().str.upper()
    methods = {
        "PATSTAT name as it is": names,
        "method A (legal forms removed)": names.map(clean_with_dictionary),
        "method A + our group rules": names.map(harmonised_name),
    }
    table = pd.DataFrame({m: precision_recall_f1(gold["Group"], pred) for m, pred in methods.items()}).T
    table.insert(0, "true organisations", gold["Group"].nunique())
    return table


def applicant_counts(df, name_col):
    """Fractional family counts per applicant (complete years only).

    Each family is split equally among its DISTINCT names, so one firm filing
    under two person records in the same family still counts once.
    """
    d = complete_years(df)[["family_id", name_col]]
    d = d[d[name_col] != ""].drop_duplicates()
    d = d.assign(share=1 / d.groupby("family_id")[name_col].transform("count"))
    return d.groupby(name_col)["share"].sum().sort_values(ascending=False)


def name_version_comparison(applicants_raw):
    """How much each name version merges (section 10.2): distinct names and top-10 share."""
    rows = []
    for col in ("person_name", "psn_name", "han_name"):
        c = applicant_counts(applicants_raw, col)
        rows.append({"name_version": col,
                     "rows_with_name (%)": (applicants_raw[col] != "").mean() * 100,
                     "distinct_names": len(c),
                     "top10_share (%)": c.head(10).sum() / c.sum() * 100 if c.sum() else float("nan")})
    return pd.DataFrame(rows)


def family_applicants(harmonised):
    """One row per family and harmonised applicant, with its fractional share of the family.

    This is the cleaned table used by Step 2 (concentration, entrants).
    """
    fam_app = harmonised.loc[harmonised["applicant"] != "", ["family_id", "year", "applicant"]].drop_duplicates()
    return fam_app.assign(share=1 / fam_app.groupby("family_id")["applicant"].transform("count"))


def top_applicants(harmonised, n=30):
    """Top-n harmonised applicants over the complete years (section 10.4)."""
    fam_app = family_applicants(harmonised)
    complete = complete_years(fam_app)
    merged_names = (harmonised[harmonised["psn_name"] != ""]
                    .groupby("applicant")["psn_name"].nunique().rename("PSN names merged"))
    applicant_type = (harmonised.groupby("applicant")["psn_sector"]
                      .agg(lambda s: s[s != ""].mode().iat[0] if (s != "").any() else "").rename("type"))
    top = (complete.groupby("applicant")["share"].sum().rename("families (fractional)")
           .sort_values(ascending=False).head(n).to_frame()
           .join(merged_names).join(applicant_type))
    top["share of named families (%)"] = top["families (fractional)"] / complete["share"].sum() * 100
    return top


def merge_report(harmonised):
    """Every PSN name merged into a group, so the rules can be checked by eye."""
    merged = harmonised.loc[harmonised["applicant"].isin(ALL_GROUPS), ["applicant", "psn_name"]]
    return merged.drop_duplicates().sort_values(["applicant", "psn_name"])


def joint_ventures_found(harmonised):
    """PSN names recognised as joint ventures and therefore kept separate."""
    names = harmonised["psn_name"].where(harmonised["psn_name"] != "", harmonised["person_name"]).unique()
    return sorted(n for n in names if any(re.search(p, clean_with_dictionary(n)) for p in JOINT_VENTURES))
