"""Step 4 · Future score of the firms screened in Step 2 (with their Step 3 present score).

Follows Prof. Ascione's tutorial_5/50_predicting_future_value.ipynb, adapted to EV charging:
signals measured on each patent family at its first publication, a recipe (weights learned
from the past) and four machine-learning models. The method is CHOSEN on the validation years
2013-2015, then TESTED once on 2016-2019 families whose outcome is known, and finally scores
each firm's 2020-2022 families.
Settings: config/future_score.yaml. Method: docs/step4_method_notes.md.

Run from the project root, after Step 3 (04_present_score.py extract and score):

    python src/05_future_score.py extract
        PATSTAT queries (database named in config/sector.yaml, PROD for final numbers):
        applications with dates, CPC codes, inventors/applicants, cited patents and papers.
        Saves them in outputs/step4/cache/. Reuses the Step 3 cache for families and citations.

    python src/05_future_score.py score
        No database needed: signals, validation and test, future score, charts and the report to copy back.

    python src/05_future_score.py fairness
        After 'score'. Same method, but a family is a "winner" only against families of the same year AND
        the same first patent office. Shows whether the ranking is an office habit. Outputs in outputs/step4/fairness/.
"""
import argparse
import hashlib
import warnings
import json
import platform
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")   # scripts run in a terminal: save figures to files, no windows

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import future_indicators as fi
from settings import ENV, IPR_TYPE, LAST_COMPLETE_YEAR, OUTPUT_DIR, ROOT, STEP0_DIR

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:          # the tutorial's fallback: boosted trees from scikit-learn
    HAS_XGB = False

STEP3_DIR = OUTPUT_DIR / "step3"
STEP4_DIR = OUTPUT_DIR / "step4"
CACHE_DIR = STEP4_DIR / "cache"
CONFIG_PATH = ROOT / "config" / "future_score.yaml"
CFG = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["future_score"]
SECTOR_SOURCES = ["config/sector.yaml", "src/patstat_queries.py", "src/settings.py"]
CACHE_TABLES = ("apps", "cpc", "persons", "bw_pat", "bw_npl", "cited_cpc")

NAVY, ORANGE, BLUE, GREY, MID, LIGHT = "#002B49", "#EF7B00", "#4F7CA3", "#4A5A6A", "#8A9AAB", "#D9E1E8"
LINES = [NAVY, BLUE, "#2E8B57", "#8B3A62", ORANGE, GREY, MID]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(df, name, index=True):
    df.to_csv(STEP4_DIR / name, index=index)
    print("table saved: ", STEP4_DIR / name)


def save_figure(fig, name):
    fig.savefig(STEP4_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figure saved:", STEP4_DIR / name)


# Chart labels only: long names shortened so they are not cut off (the data keep the full names)
DISPLAY_NAMES = {"BOZHON PRECISION INDUSTRY TECHNOLOGY": "BOZHON PRECISION",
                 "CHINA SOUTHERN POWER GRID": "CHINA SOUTHERN GRID"}


def short(name, n=24):
    """Readable chart label: title case, but short words (BYD, LG, BMW, FAW) stay in capitals."""
    words = [w if len(w.strip("()")) <= 3 or w in {"CATL", "NIO", "BYD", "BMW", "FAW", "LG", "GE", "ABB", "TDK"} else w.title() for w in DISPLAY_NAMES.get(str(name), str(name)).split()]
    return " ".join(words)[:n]


# ================================================================ extract (PATSTAT)

def extract():
    """Six queries on the sector families up to the last complete year; cached for 'score'."""
    from sqlalchemy import and_, case, distinct, func, or_
    from epo.tipdata.patstat.database.models import (TLS201_APPLN, TLS206_PERSON, TLS207_PERS_APPLN,
                                                      TLS211_PAT_PUBLN, TLS212_CITATION, TLS224_APPLN_CPC)
    from patstat_queries import SECTOR_SCOPES, db, patstat

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    scope = next(s for s in SECTOR_SCOPES if s.level == "family").sq
    start = int(CFG["train_years"][0])
    all_ids = db.query(scope.c.unit_id).filter(scope.c.year <= LAST_COMPLETE_YEAR).subquery().select()
    model_ids = (db.query(scope.c.unit_id).filter(scope.c.year.between(start, LAST_COMPLETE_YEAR))
                 .subquery().select())
    model_apps = (db.query(TLS201_APPLN.appln_id)
                  .filter(TLS201_APPLN.docdb_family_id.in_(model_ids), TLS201_APPLN.ipr_type == IPR_TYPE)
                  .subquery().select())
    at_publication = TLS212_CITATION.citn_origin.notin_(["EXA", "OPP"])   # examination/opposition come years later
    tables = {}

    print("\n=== 1/6 Applications with filing and first-publication dates (TLS201) ===")
    q = (db.query(TLS201_APPLN.appln_id, TLS201_APPLN.docdb_family_id, TLS201_APPLN.appln_auth,
                  TLS201_APPLN.appln_filing_date, TLS201_APPLN.earliest_publn_date)
         .filter(TLS201_APPLN.docdb_family_id.in_(all_ids), TLS201_APPLN.ipr_type == IPR_TYPE))
    tables["apps"] = patstat.df(q).drop_duplicates("appln_id")
    print(f"{len(tables['apps']):,} applications of {tables['apps'].docdb_family_id.nunique():,} families")

    print("\n=== 2/6 CPC codes of each family (TLS224) ===")
    q = (db.query(TLS201_APPLN.docdb_family_id, TLS224_APPLN_CPC.cpc_class_symbol)
         .join(TLS224_APPLN_CPC, TLS224_APPLN_CPC.appln_id == TLS201_APPLN.appln_id)
         .filter(TLS201_APPLN.docdb_family_id.in_(all_ids), TLS201_APPLN.ipr_type == IPR_TYPE)
         .distinct())
    tables["cpc"] = patstat.df(q)
    print(f"{len(tables['cpc']):,} (family, CPC code) rows")

    print(f"\n=== 3/6 Inventors and applicants of each application, families {start}-{LAST_COMPLETE_YEAR} "
          "(TLS207, TLS206) ===")
    academic = and_(TLS207_PERS_APPLN.applt_seq_nr > 0,
                    or_(TLS206_PERSON.psn_sector.like("%UNIVERSITY%"), TLS206_PERSON.psn_sector.like("%GOV NON-PROFIT%")))
    q = (db.query(TLS207_PERS_APPLN.appln_id,
                  func.count(distinct(case((TLS207_PERS_APPLN.invt_seq_nr > 0, TLS207_PERS_APPLN.person_id),
                                           else_=None))).label("n_inventors"),
                  func.count(distinct(case((TLS207_PERS_APPLN.applt_seq_nr > 0, TLS207_PERS_APPLN.person_id),
                                           else_=None))).label("n_applicants"),
                  func.max(case((academic, 1), else_=0)).label("academic"))
         .join(TLS206_PERSON, TLS206_PERSON.person_id == TLS207_PERS_APPLN.person_id)
         .filter(TLS207_PERS_APPLN.appln_id.in_(model_apps))
         .group_by(TLS207_PERS_APPLN.appln_id))
    tables["persons"] = patstat.df(q)
    print(f"{len(tables['persons']):,} applications with people")

    print("\n=== 4/6 Patents cited at publication (TLS211, TLS212; no EXA/OPP) ===")
    q = (db.query(TLS211_PAT_PUBLN.appln_id, TLS212_CITATION.cited_pat_publn_id)
         .join(TLS212_CITATION, TLS212_CITATION.pat_publn_id == TLS211_PAT_PUBLN.pat_publn_id)
         .filter(TLS211_PAT_PUBLN.appln_id.in_(model_apps), TLS212_CITATION.cited_pat_publn_id > 0, at_publication)
         .distinct())
    tables["bw_pat"] = patstat.df(q)
    print(f"{len(tables['bw_pat']):,} (application, cited patent) pairs")

    print("\n=== 5/6 Non-patent documents cited at publication ===")
    q = (db.query(TLS211_PAT_PUBLN.appln_id, TLS212_CITATION.cited_npl_publn_id)
         .join(TLS212_CITATION, TLS212_CITATION.pat_publn_id == TLS211_PAT_PUBLN.pat_publn_id)
         .filter(TLS211_PAT_PUBLN.appln_id.in_(model_apps), TLS212_CITATION.cited_pat_publn_id == 0, at_publication)
         .distinct())
    npl = patstat.df(q)
    tables["bw_npl"] = npl[npl.cited_npl_publn_id.astype(str).str.strip().ne("0")]
    print(f"{len(tables['bw_npl']):,} (application, cited document) pairs")

    print("\n=== 6/6 CPC subclasses of the cited patents (for originality) ===")
    cited_ids = (db.query(TLS212_CITATION.cited_pat_publn_id)
                 .join(TLS211_PAT_PUBLN, TLS212_CITATION.pat_publn_id == TLS211_PAT_PUBLN.pat_publn_id)
                 .filter(TLS211_PAT_PUBLN.appln_id.in_(model_apps), TLS212_CITATION.cited_pat_publn_id > 0,
                         at_publication)
                 .distinct().subquery().select())
    q = (db.query(TLS211_PAT_PUBLN.pat_publn_id.label("cited_pat_publn_id"),
                  func.substr(func.replace(TLS224_APPLN_CPC.cpc_class_symbol, " ", ""), 1, 4).label("subclass"))
         .join(TLS224_APPLN_CPC, TLS224_APPLN_CPC.appln_id == TLS211_PAT_PUBLN.appln_id)
         .filter(TLS211_PAT_PUBLN.pat_publn_id.in_(cited_ids))
         .distinct())
    tables["cited_cpc"] = patstat.df(q)
    print(f"{tables['cited_cpc'].cited_pat_publn_id.nunique():,} cited patents with a CPC code")

    for name, table in tables.items():
        table.to_pickle(CACHE_DIR / f"{name}.pkl")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "environment": ENV,
                "last_complete_year": LAST_COMPLETE_YEAR, "model_years_from": start,
                "rows": {n: len(t) for n, t in tables.items()},
                "source_sha256": {p: sha256(ROOT / p) for p in SECTOR_SOURCES},
                "cache_sha256": {f"{n}.pkl": sha256(CACHE_DIR / f"{n}.pkl") for n in tables}}
    (CACHE_DIR / "extract_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nExtract done. Now run:  python src/05_future_score.py score")


# ================================================================ inputs of 'score'

def check_cache(folder, step, tables):
    manifest_path = folder / "extract_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No {step} extract found: run the {step} 'extract' first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative in SECTOR_SOURCES:
        if sha256(ROOT / relative) != manifest["source_sha256"][relative]:
            raise ValueError(f"{relative} changed after the {step} extract: rerun the {step} 'extract'.")
    for name in tables:
        if sha256(folder / f"{name}.pkl") != manifest["cache_sha256"][f"{name}.pkl"]:
            raise ValueError(f"{folder.name}/{name}.pkl changed after the {step} extract: rerun it.")
    return manifest, {name: pd.read_pickle(folder / f"{name}.pkl") for name in tables}


def load_inputs():
    manifest4, data = check_cache(CACHE_DIR, "Step 4", CACHE_TABLES)
    manifest3, step3 = check_cache(STEP3_DIR / "cache", "Step 3", ("families", "citations"))
    if int(CFG["train_years"][0]) < manifest4["model_years_from"]:
        raise ValueError("train_years now start before the extract: rerun 'python src/05_future_score.py extract'.")

    handoff = STEP0_DIR / "sector_family_applicants.csv"
    handoff_manifest = json.loads((STEP0_DIR / "handoff_manifest.json").read_text(encoding="utf-8"))
    if sha256(handoff) != handoff_manifest["applicants_sha256"]:
        raise ValueError("outputs/step0/sector_family_applicants.csv changed after 02_clean.py: rerun Step 0.")
    family_applicants = pd.read_csv(handoff)

    firms_path = ROOT / CFG["firms_file"]
    if not firms_path.is_file():
        raise FileNotFoundError(f"{CFG['firms_file']} not found: run Step 3 (04_present_score.py score) first.")
    firms_table = pd.read_csv(firms_path, index_col="firm")
    unknown = [f for f in firms_table.index if f not in set(family_applicants.applicant)]
    if unknown:
        raise ValueError(f"Not found among the Step 0 applicant names: {unknown}")
    sources = {"step4_extract": manifest4["created_utc"], "step3_extract": manifest3["created_utc"],
               "sector_family_applicants_sha256": handoff_manifest["applicants_sha256"],
               "firms_file_sha256": sha256(firms_path)}
    return data, step3["families"], step3["citations"], family_applicants, firms_table, sources


def check_years(groups, horizon, last_citation_year):
    if groups["newest"][1] > LAST_COMPLETE_YEAR:
        raise ValueError(f"newest_years must end by {LAST_COMPLETE_YEAR}, the last complete year.")
    if groups["test"][1] + horizon > last_citation_year:
        raise ValueError(f"test years end too late: their {horizon}-year citations are not complete by "
                         f"{last_citation_year}.")
    ordered = [groups[g] for g in ("history", "train", "test", "newest")]
    if any(a[1] + 1 != b[0] for a, b in zip(ordered, ordered[1:])) or any(a > b for a, b in ordered):
        raise ValueError("history, train, test and newest years must follow each other without gaps or overlaps.")
    v0, v1 = (int(v) for v in CFG["validation_years"])
    if not groups["train"][0] < v0 <= v1 == groups["train"][1]:
        raise ValueError("validation_years must be the last years of train_years, leaving earlier years to learn on.")


RULES = {"year": "same priority year", "year_and_office": "same priority year and first patent office"}


def add_targets(feat, data, citations, families, rule):
    """Citations within the horizon, first office, and the winner flag under `rule` (y) and under both rules."""
    horizon, last_cit, top = int(CFG["horizon"]), int(CFG["last_citation_year"]), CFG["top_share"]
    if rule not in RULES:
        raise ValueError(f"winner_comparison must be one of {list(RULES)}")
    fwd = fi.forward_from_priority(families[families.docdb_family_id.isin(feat.index)], citations, horizon, last_cit)
    feat["fwd_t1"] = fwd.reindex(feat.index)
    feat["first_office"] = (fi.first_office(fi.parse_dates(data["apps"]), list(CFG["fairness_offices"]))
                            .reindex(feat.index).fillna("other"))
    keys = {"year": feat.priority_year, "year_and_office": feat.priority_year.astype(str) + " " + feat.first_office}
    tables = {}
    for name, key in keys.items():
        feat[f"y_{name}"], tables[name] = fi.winners(feat.fwd_t1, key, top)
    feat["y"] = feat[f"y_{rule}"]
    by_year = feat.groupby("priority_year").agg(families=("fwd_t1", "size"), winners_pct=("y", lambda v: 100 * v.mean()))
    if rule == "year":
        by_year["threshold"] = tables["year"].threshold
    return feat, by_year, tables[rule]


# ================================================================ signals of every family (tutorial 50, section 4)

def build_signals(data, families, groups):
    hot = CFG["hot_subfields"]
    # Sorted by family id: PATSTAT returns rows in no fixed order, and tree models (and the SVM sample)
    # depend on row order, so without sorting two extracts of the same data gave slightly different scores.
    families = families[families.priority_year <= groups["newest"][1]].sort_values("docdb_family_id")
    ids = pd.Index(families.docdb_family_id.astype("int64"), name="docdb_family_id")
    prio = families.set_index("docdb_family_id").priority_year.astype(int)
    feat = pd.DataFrame({"priority_year": prio.reindex(ids).to_numpy()}, index=ids)
    feat["role"] = feat.priority_year.map(lambda y: fi.role_of(y, groups))

    apps = fi.parse_dates(data["apps"])
    eligible = fi.filed_by_first_publication(apps)
    feat = feat.join(fi.family_at_publication(eligible, ids))
    feat = feat.join(fi.team(data["persons"], eligible, ids))
    backward, family_cited = fi.backward(data["bw_pat"], data["bw_npl"], eligible, ids)
    feat = feat.join(backward)
    feat["originality"] = fi.originality(family_cited, data["cited_cpc"], ids)
    cpc = fi.cpc_table(data["cpc"])
    feat = feat.join(fi.breadth(cpc, ids))
    pairs = fi.group_pairs(cpc, prio)
    feat = feat.join(fi.new_pairs(pairs, ids))
    feat = feat.join(fi.subfield_signals(cpc, prio, hot["prefixes"], hot["period"], hot["min_base"],
                                         hot["young_within"]))
    model_years = feat.role != "history"     # people and citations were extracted from the first train year
    for col in ("n_inventors", "n_applicants", "academic", "backward_pat", "backward_npl", "originality"):
        feat.loc[~model_years, col] = np.nan
    return feat, cpc, pairs


# ================================================================ the backtest (tutorial 50, section 6)

def make_models(y_train):
    rs = CFG["random_state"]
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "SVM": CalibratedClassifierCV(make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")), cv=3),
        "Random forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=5, class_weight="balanced",
                                                random_state=rs, n_jobs=-1),
        "Boosted trees": (XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                        scale_pos_weight=pos_weight, eval_metric="logloss", random_state=rs)
                          if HAS_XGB else
                          HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                                         class_weight="balanced", random_state=rs)),
    }


def fit(name, model, X, y):
    """The SVM learns on a random sample of at most svm_max_train families (it is slow on large samples)."""
    limit = int(CFG["svm_max_train"])
    if name == "SVM" and len(X) > limit:
        X = X.sample(limit, random_state=CFG["random_state"])
        y = y.loc[X.index]
    return model.fit(X, y)


def recipe_from(logit, X, features):
    scaler, lr = logit[0], logit[-1]
    weights, table = fi.recipe_weights(lr.coef_[0], scaler.transform(X), features)
    return weights, table, X.mean()


def evaluate(rankings, y, kinds):
    base_rate = y.mean()
    k = max(10, int(0.10 * len(y)))
    rows = {}
    for name, score in rankings.items():
        p_at_k, r_at_k = fi.at_k(y, score, k)
        rows[name] = {"kind": kinds[name], "average_precision": average_precision_score(y, score),
                      "roc_auc": roc_auc_score(y, score), f"precision_at_{k}": p_at_k, f"recall_at_{k}": r_at_k}
    table = pd.DataFrame(rows).T
    table.loc["Random ranking"] = ["random", base_rate, 0.5, base_rate, k / len(y)]
    for col in table.columns[1:]:
        table[col] = table[col].astype(float)
    table["lift"] = table.average_precision / base_rate
    return table.sort_values("average_precision", ascending=False), k


def rank_all(models, recipe_from_logit, X_part, features, X_fit):
    """Predicted chance of every model and the recipe score, for the families in X_part."""
    proba = {name: model.predict_proba(X_part)[:, 1] for name, model in models.items()}
    weights, _, means = recipe_from(recipe_from_logit, X_fit, features)
    return proba, fi.recipe_score(X_part, weights, means).to_numpy()


def train_models(X_fit, y_fit, label):
    models = make_models(y_fit)
    for name, model in models.items():
        print(f"  training {name} on {len(X_fit):,} families ({label}) ...", flush=True)
        fit(name, model, X_fit, y_fit)
    return models


def backtest(feat, features):
    """Choose on the validation years, then test once on the test years (tutorial 50, section 6).

    1. Validation: the four models and the recipe learn on the train years before validation_years and
       are compared on validation_years. The best model, and model-or-recipe, are chosen HERE.
    2. Test: the same methods learn on all train years and are measured on test_years. The test years
       are only reported: nothing is chosen on them.
    """
    labelled = feat[feat.role.isin(["train", "test"]) & feat.y.notna()]
    train, test = labelled[labelled.role == "train"], labelled[labelled.role == "test"]
    v0, v1 = (int(v) for v in CFG["validation_years"])
    fit_part, val_part = train[train.priority_year < v0], train[train.priority_year.between(v0, v1)]
    # originality missing = 0, as in the tutorial. Rounded to 10 decimals: sums done in another row order differ
    # in the 16th decimal, and tree models would split differently on such invisible differences.
    X = feat[features].fillna(0).astype(float).round(10)
    parts = {"fit": fit_part, "validation": val_part, "train": train, "test": test}
    ys = {k: v.y.astype(int) for k, v in parts.items()}
    if any(y.nunique() < 2 for y in ys.values()):
        raise ValueError("Some group of years has no winners (or only winners): check the years in the config.")
    noise = lambda n: np.random.default_rng(CFG["random_state"]).uniform(0, 1e-6, n)   # breaks ties at random
    office_rate = lambda base, part: (part.first_office.map(base.groupby("first_office").y.mean())
                                      .fillna(base.y.mean()).to_numpy())
    recipe_name = "Recipe (weights learned on the earlier years)"

    def tables(models, base, part, X_part, label):
        proba, recipe = rank_all(models, models["Logistic regression"], X_part, features, X.loc[base.index])
        rankings = {**proba, recipe_name: recipe}
        kinds = {**{n: "model" for n in proba}, recipe_name: "recipe"}
        for name, col in [("Baseline: countries at first publication", "family_size_pub"),
                          ("Baseline: originality alone", "originality")]:
            rankings[name] = X_part[col].to_numpy() + noise(len(part))
            kinds[name] = "baseline"
        rankings["Baseline: winner rate of the first office"] = office_rate(base, part) + noise(len(part))
        kinds["Baseline: winner rate of the first office"] = "baseline"
        metrics, k = evaluate(rankings, ys[label], kinds)
        return proba, rankings, metrics, k

    print(f"  validation: learn on {CFG['train_years'][0]}-{v0 - 1}, compare on {v0}-{v1}")
    val_models = train_models(X.loc[fit_part.index], ys["fit"], f"{CFG['train_years'][0]}-{v0 - 1}")
    _, _, val_metrics, _ = tables(val_models, fit_part, val_part, X.loc[val_part.index], "validation")
    best_model = val_metrics[val_metrics.kind == "model"].average_precision.idxmax()
    ap_model = val_metrics.loc[best_model, "average_precision"]
    ap_recipe = val_metrics.loc[recipe_name, "average_precision"]
    choice = CFG.get("choose", "auto")
    winner = choice if choice in ("model", "recipe") else ("recipe" if ap_recipe > ap_model else "model")

    print(f"  test: learn on {CFG['train_years'][0]}-{CFG['train_years'][1]}, measure on "
          f"{CFG['test_years'][0]}-{CFG['test_years'][1]} (nothing is chosen here)")
    models = train_models(X.loc[train.index], ys["train"], f"{CFG['train_years'][0]}-{CFG['train_years'][1]}")
    X_test = X.loc[test.index]
    proba, rankings, metrics, k = tables(models, train, test, X_test, "test")
    return dict(models=models, proba=proba, rankings=rankings, metrics=metrics, val_metrics=val_metrics, k=k,
                best_model=best_model, recipe_name=recipe_name, winner=winner, X=X, X_test=X_test,
                y_test=ys["test"], labelled=labelled, test=test)


def metrics_by_office(bt, feat):
    """Does the chosen method rank families WITHIN each first patent office?

    With the year x office winner rule each office has about the same share of winners, so a method that
    only learned 'which office cites more' would score an AUC of about 0.5 inside every office.
    """
    chosen = bt["proba"][bt["best_model"]] if bt["winner"] == "model" else bt["rankings"][bt["recipe_name"]]
    t = pd.DataFrame({"office": feat.loc[bt["X_test"].index, "first_office"].to_numpy(),
                      "y": bt["y_test"].to_numpy(), "score": chosen})
    rows = []
    for office, g in t.groupby("office"):
        ok = g.y.nunique() == 2
        rows.append({"first_office": office, "families": len(g), "winners_pct": 100 * g.y.mean(),
                     "roc_auc": roc_auc_score(g.y, g.score) if ok else np.nan,
                     "average_precision": average_precision_score(g.y, g.score) if ok else np.nan,
                     "lift": average_precision_score(g.y, g.score) / g.y.mean() if ok else np.nan})
    return pd.DataFrame(rows).set_index("first_office").sort_values("families", ascending=False)


def explain(bt, features):
    """Permutation importance of the best model on the test years (how much the ranking drops without each signal)."""
    name = bt["best_model"]
    if name == "SVM":
        return None
    X_test, y_test = bt["X_test"], bt["y_test"]
    if len(X_test) > 5000:
        X_test = X_test.sample(5000, random_state=CFG["random_state"])
        y_test = y_test.loc[X_test.index]
    result = permutation_importance(bt["models"][name], X_test, y_test, scoring="average_precision",
                                    n_repeats=3, random_state=CFG["random_state"], n_jobs=1)
    return pd.DataFrame({"signal": features, "plain_name": [fi.PLAIN[f] for f in features],
                         "drop_in_average_precision": result.importances_mean}).sort_values(
        "drop_in_average_precision", ascending=False)


# ================================================================ score (no database)

def score():
    STEP4_DIR.mkdir(parents=True, exist_ok=True)
    features = list(CFG["features"])
    unknown = set(features) - set(fi.FEATURES)
    if unknown:
        raise ValueError(f"Unknown signals in config features: {sorted(unknown)}")
    groups = {g: tuple(int(v) for v in CFG[f"{g}_years"]) for g in ("history", "train", "test", "newest")}
    horizon, last_cit = int(CFG["horizon"]), int(CFG["last_citation_year"])
    check_years(groups, horizon, last_cit)
    how = CFG["aggregation"]
    if how not in CFG["aggregation_candidates"]:
        raise ValueError(f"aggregation must be one of {CFG['aggregation_candidates']}: it is declared before testing.")
    data, families, citations, family_applicants, firms_table, sources = load_inputs()
    firms, client = list(firms_table.index), CFG["client"]

    print("\n=== 1. Signals of every family at its first publication ===")
    feat, cpc, pairs = build_signals(data, families, groups)
    rule = CFG.get("winner_comparison", "year")
    feat, target_table, group_table = add_targets(feat, data, citations, families, rule)
    summary = feat.groupby("role").agg(first=("priority_year", "min"), last=("priority_year", "max"),
                                       families=("priority_year", "size"), outcome_known=("y", lambda s: s.notna().mean()),
                                       winners_pct=("y", lambda s: 100 * s.mean()))
    summary = summary.reindex(["history", "train", "test", "newest"])
    drift = feat.groupby("role")[features].mean().reindex(["train", "test", "newest"]).T

    print("\n=== 2. Backtest: choose on", tuple(CFG["validation_years"]), "test on", groups["test"], "===")
    bt = backtest(feat, features)
    importance = explain(bt, features)

    print("\n=== 3. Retrain on", groups["train"][0], "-", groups["test"][1], "and score", groups["newest"], "===")
    labelled = bt["labelled"]
    X, y_lab = bt["X"], labelled.y.astype(int)
    final_model = fit(bt["best_model"], clone(bt["models"][bt["best_model"]]), X.loc[labelled.index], y_lab)
    final_logit = clone(bt["models"]["Logistic regression"]).fit(X.loc[labelled.index], y_lab)
    weights, weight_table, means = recipe_from(final_logit, X.loc[labelled.index], features)
    newest = feat.role == "newest"
    feat.loc[newest, "p_model"] = final_model.predict_proba(X.loc[newest])[:, 1]
    feat.loc[newest, "recipe"] = fi.recipe_score(X.loc[newest], weights, means)
    later = newest & feat.y.notna()                         # newest years whose outcome is already known
    last_check = {}
    if later.sum() and feat.loc[later, "y"].nunique() == 2:
        y_later = feat.loc[later, "y"].astype(int)
        last_check = {"years": sorted(int(v) for v in feat.loc[later, "priority_year"].unique()),
                      "families": int(later.sum()), "base_rate": float(y_later.mean()),
                      "model_average_precision": float(average_precision_score(y_later, feat.loc[later, "p_model"])),
                      "recipe_average_precision": float(average_precision_score(y_later, feat.loc[later, "recipe"]))}

    print("\n=== 4. From families to firms ===")
    links = (family_applicants.loc[family_applicants.applicant.isin(firms), ["family_id", "applicant"]]
             .rename(columns={"family_id": "docdb_family_id", "applicant": "firm"}).drop_duplicates())
    links["docdb_family_id"] = links.docdb_family_id.astype("int64")
    newest_links = links[links.docdb_family_id.isin(feat.index[newest])]
    agg = {}
    for col in ("p_model", "recipe"):
        scored = newest_links.assign(value=newest_links.docdb_family_id.map(feat[col]))
        agg[col] = fi.aggregate(scored, firms, feat.loc[newest, col].quantile(0.90))
    chosen = "p_model" if bt["winner"] == "model" else "recipe"
    size_corr = fi.size_dependence(agg[chosen])

    print("\n=== 5. Firm-level check of the ways of adding up (test years; diagnostic, nothing is chosen) ===")
    firm_bt, firm_corr = firm_backtest(feat, links, bt, firms)
    choice_table = fi.aggregation_diagnostics(size_corr, firm_corr[bt["winner"]], float(CFG["size_free_limit"]),
                                              list(CFG["aggregation_candidates"]), how)
    office_table = metrics_by_office(bt, feat)
    table = pd.DataFrame({
        "role": firms_table.role, "present_score": firms_table.score,
        "newest_families": agg[chosen].newest_families.astype(int),
        f"model_{how}": agg["p_model"][how], f"recipe_{how}": agg["recipe"][how],
        "future_score_model": fi.to_100(agg["p_model"][how]), "future_score_recipe": fi.to_100(agg["recipe"][how]),
    })
    table["future_score"] = table[f"future_score_{bt['winner']}"]
    chosen_values = newest_links.assign(value=newest_links.docdb_family_id.map(feat[chosen]))
    band = fi.bootstrap_band(chosen_values, firms, how, agg[chosen][how].mean(), int(CFG["bootstrap_draws"]),
                             CFG["random_state"])
    table["future_score_p05"], table["future_score_p95"] = band.p05, band.p95
    table["few_newest_families"] = table.newest_families < int(CFG["min_newest_families"])
    table["future_rank"] = table.future_score.rank(ascending=False, method="min").astype(int)
    for other in CFG["aggregation_candidates"]:          # the same firms under the other ways of adding up
        table[f"rank_if_{other}"] = agg[chosen][other].rank(ascending=False, method="min").astype(int)
    table = table.sort_values(["future_score", "present_score"], ascending=False)
    table.index.name = "firm"

    print("\n=== 6. Toyota's technology gaps (Step 2 subfields) ===")
    sub = cpc[cpc.symbol.str.startswith(tuple(CFG["hot_subfields"]["prefixes"]))][["docdb_family_id", "symbol"]]
    sub = sub[sub.docdb_family_id.isin(feat.index)].rename(columns={"symbol": "subfield"}).drop_duplicates()
    client_ids = pd.Index(links.loc[links.firm == client, "docdb_family_id"].unique())
    gaps, gap_shares, client_spec = fi.client_gaps(sub, links, client, feat.index[newest], client_ids, firms)

    # ---------------------------------------------------------------- save
    save_csv(table, "future_score.csv")
    save_csv(bt["metrics"].round(4), "backtest_metrics.csv")
    save_csv(bt["val_metrics"].round(4), "validation_metrics.csv")
    save_csv(office_table.round(4), "metrics_by_first_office.csv")
    save_csv(weight_table.assign(plain_name=[fi.PLAIN[f] for f in weight_table.index]).round(4), "signal_weights.csv")
    if importance is not None:
        save_csv(importance.round(4), "model_signal_importance.csv", index=False)
    save_csv(summary.round(3), "family_groups.csv")
    save_csv(target_table.round(2), "winners_by_year.csv")
    save_csv(group_table.round(2), "winners_by_comparison_group.csv")
    save_csv(drift.round(3), "drift_check.csv")
    save_csv(agg[chosen].round(4), "aggregations_newest.csv")
    save_csv(choice_table.round(3), "aggregation_choice.csv")
    save_csv(firm_bt.round(4), "firm_backtest.csv")
    save_csv(firm_corr.round(3), "firm_backtest_correlations.csv")
    save_csv(gaps.round(3), "client_gaps.csv")
    save_csv(client_spec.round(3).sort_values(ascending=False).to_frame(), "client_specialisation.csv")
    owner = (family_applicants.sort_values("share", ascending=False).drop_duplicates("family_id")
             .set_index("family_id").applicant)
    caught_on = fi.pairs_that_caught_on(pairs, groups["test"][0], owner)
    save_csv(caught_on, "new_pairs_caught_on.csv", index=False)
    newest_out = feat.loc[newest, ["priority_year"] + features + ["p_model", "recipe", "fwd_t1", "y"]].copy()
    newest_out["owners"] = newest_out.index.map(links.groupby("docdb_family_id").firm.agg("; ".join))
    newest_out.dropna(subset=["owners"]).sort_values(chosen, ascending=False).round(4).to_csv(
        STEP4_DIR / "newest_families_of_the_firms.csv")
    print("table saved: ", STEP4_DIR / "newest_families_of_the_firms.csv")

    charts(feat, target_table, bt, weight_table, table, gaps, gap_shares, client_spec, groups, features, how)
    run = {"created_utc": datetime.now(timezone.utc).isoformat(), "environment": ENV, "config": CFG,
           "python": platform.python_version(), "scikit_learn": sklearn.__version__, "xgboost_available": HAS_XGB,
           "winner": bt["winner"], "best_model": bt["best_model"], "aggregation_used": how,
           "chosen_on": f"validation years {CFG['validation_years'][0]}-{CFG['validation_years'][1]}",
           "winner_comparison": rule,
           "validation_average_precision": bt["val_metrics"].average_precision.round(4).to_dict(),
           "test_average_precision": bt["metrics"].average_precision.round(4).to_dict(),
           "test_auc_within_first_office": office_table.roc_auc.round(3).to_dict(),
           "last_check_on_newest_years": last_check, "aggregation_choice": choice_table.round(3).to_dict(),
           "firm_level_spearman": firm_corr.round(3).to_dict(), "inputs": sources}
    (STEP4_DIR / "score_manifest.json").write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
    report(summary, target_table, drift, bt, weight_table, importance, last_check, table, choice_table, firm_corr,
           gaps, caught_on, groups, how, office_table)


def firm_backtest(feat, links, bt, firms):
    """Firm level, test years, with the model and recipe trained on the train years only.

    For each firm with enough test families: every way of adding up its predicted values, next to
    what really happened, measured without a size effect: the SHARE of its test families that became
    winners. Spearman correlation of each with that share (1 = same order of firms).
    """
    test_ids = bt["X_test"].index
    test_links = links[links.docdb_family_id.isin(test_ids)]
    actual = feat.loc[test_ids, "y"]
    predicted = {"model": pd.Series(bt["proba"][bt["best_model"]], index=test_ids),
                 "recipe": pd.Series(bt["rankings"][bt["recipe_name"]], index=test_ids)}
    tables, corr = {}, {}
    for method, values in predicted.items():
        scored = test_links.assign(value=test_links.docdb_family_id.map(values))
        tables[method] = fi.firm_level_check(scored, actual, firms, values.quantile(0.90),
                                             int(CFG["min_test_families"]))
        t = tables[method]
        corr[method] = t.drop(columns="real_winner_share").corrwith(t.real_winner_share, method="spearman")
    countries = test_links.assign(value=test_links.docdb_family_id.map(feat.family_size_pub)).groupby("firm").value.mean()
    t = tables[bt["winner"]]
    baseline = countries.reindex(t.index).corr(t.real_winner_share, method="spearman")
    corr = pd.DataFrame(corr).rename(index={"families": "number of families (baseline)"})
    corr.loc["average countries at publication (baseline)"] = baseline
    out = t.rename(columns={c: f"{bt['winner']}_{c}" for c in t.columns if c not in ("families", "real_winner_share")})
    return out.sort_values("real_winner_share", ascending=False), corr


# ================================================================ fairness check (patent offices)

def fairness():
    """Is our ranking an office habit? Rerun the chosen method with the OTHER winner rule and compare with 'score'.

    Official rule (config winner_comparison): same priority year and first patent office, because under the
    same-year rule US-first families of 2008-2019 were winners 37% of the time and German-first 6%
    (winners_by_first_office.csv): a citing habit of the offices, not a quality. The same-year rule is kept as
    a robustness check."""
    out_dir = STEP4_DIR / "fairness"
    main_manifest = STEP4_DIR / "score_manifest.json"
    if not main_manifest.is_file():
        raise FileNotFoundError("Run 'python src/05_future_score.py score' first: the check compares with its results.")
    main = json.loads(main_manifest.read_text(encoding="utf-8"))
    main_table = pd.read_csv(STEP4_DIR / "future_score.csv", index_col="firm")
    out_dir.mkdir(parents=True, exist_ok=True)
    features = list(CFG["features"])
    groups = {g: tuple(int(v) for v in CFG[f"{g}_years"]) for g in ("history", "train", "test", "newest")}
    horizon, last_cit, top = int(CFG["horizon"]), int(CFG["last_citation_year"]), CFG["top_share"]
    data, families, citations, family_applicants, firms_table, _ = load_inputs()
    firms, client = list(firms_table.index), CFG["client"]
    method, best, how = main["winner"], main["best_model"], main["aggregation_used"]
    official = main.get("winner_comparison", "year")
    other = "year" if official == "year_and_office" else "year_and_office"

    print("\n=== 1. Signals, and the first patent office of every family ===")
    feat, _, _ = build_signals(data, families, groups)
    offices = list(CFG["fairness_offices"])
    feat, _, _ = add_targets(feat, data, citations, families, other)     # y = winners under the alternative rule

    labelled = feat[feat.role.isin(["train", "test"]) & feat.y.notna()]
    newest = feat.role == "newest"
    office_table = labelled.groupby("first_office").agg(
        families_2008_2019=("y", "size"), median_citations_3y=("fwd_t1", "median"),
        winners_same_year_pct=("y_year", lambda v: 100 * v.mean()),
        winners_same_year_and_office_pct=("y_year_and_office", lambda v: 100 * v.mean()))
    office_table["share_of_2020_2022_families_pct"] = 100 * feat.loc[newest, "first_office"].value_counts(normalize=True)
    office_table = office_table.reindex(offices + ["other"]).dropna(how="all")
    office_table["families_2008_2019"] = office_table.families_2008_2019.fillna(0).astype(int)

    links = (family_applicants.loc[family_applicants.applicant.isin(firms), ["family_id", "applicant"]]
             .rename(columns={"family_id": "docdb_family_id", "applicant": "firm"}).drop_duplicates())
    links["docdb_family_id"] = links.docdb_family_id.astype("int64")
    newest_links = links[links.docdb_family_id.isin(feat.index[newest])]
    mix = pd.crosstab(newest_links.firm, newest_links.docdb_family_id.map(feat.first_office), normalize="index")
    mix = (100 * mix).reindex(index=firms, columns=[o for o in offices + ["other"] if o in mix.columns]).fillna(0)

    print(f"\n=== 2. Backtest with the alternative rule ({RULES[other]})  ({method}: {best if method == 'model' else 'recipe'}) ===")
    X = feat[features].fillna(0).astype(float).round(10)   # same rounding as in backtest()
    train, test = labelled[labelled.role == "train"], labelled[labelled.role == "test"]
    y_train, y_test = train.y.astype(int), test.y.astype(int)
    learner = make_models(y_train)[best if method == "model" else "Logistic regression"]

    def predict(fitted, X_fit, rows):
        if method == "model":
            return fitted.predict_proba(X.loc[rows])[:, 1]
        weights, _, means = recipe_from(fitted, X_fit, features)
        return fi.recipe_score(X.loc[rows], weights, means).to_numpy()

    print(f"  training on {len(train):,} families ...", flush=True)
    fitted = fit(best if method == "model" else "Logistic regression", clone(learner), X.loc[train.index], y_train)
    p_test = predict(fitted, X.loc[train.index], test.index)
    noise = np.random.default_rng(CFG["random_state"]).uniform(0, 1e-6, len(test))
    rankings = {f"{best if method == 'model' else 'Recipe'} (alternative rule)": p_test,
                "Baseline: countries at first publication": X.loc[test.index, "family_size_pub"].to_numpy() + noise,
                "Baseline: originality alone": X.loc[test.index, "originality"].to_numpy() + noise}
    kinds = {name: ("baseline" if name.startswith("Baseline") else method) for name in rankings}
    metrics, _ = evaluate(rankings, y_test, kinds)

    test_links = links[links.docdb_family_id.isin(test.index)]
    scored = test_links.assign(value=test_links.docdb_family_id.map(pd.Series(p_test, index=test.index)))
    firm_check = fi.firm_level_check(scored, test.y, firms, np.quantile(p_test, 0.90), int(CFG["min_test_families"]))
    firm_corr = firm_check.drop(columns="real_winner_share").corrwith(firm_check.real_winner_share, method="spearman")
    firm_corr = firm_corr.rename(index={"families": "number of families (baseline)"})

    print("\n=== 3. Retrain on 2008-2019 and score the newest families ===")
    lab_ids = labelled.index
    fitted = fit(best if method == "model" else "Logistic regression", clone(learner), X.loc[lab_ids], labelled.y.astype(int))
    p_new = pd.Series(predict(fitted, X.loc[lab_ids], feat.index[newest]), index=feat.index[newest])
    scored = newest_links.assign(value=newest_links.docdb_family_id.map(p_new))
    agg = fi.aggregate(scored, firms, p_new.quantile(0.90))
    compare = pd.DataFrame({"present_score": firms_table.score, "newest_families": agg.newest_families.astype(int),
                            "future_score_official": main_table.future_score.reindex(firms),
                            "future_score_alternative": fi.to_100(agg[how])})
    compare["rank_official"] = compare.future_score_official.rank(ascending=False, method="min").astype(int)
    compare["rank_alternative"] = compare.future_score_alternative.rank(ascending=False, method="min").astype(int)
    compare["rank_change"] = compare.rank_official - compare.rank_alternative   # positive = climbs under the alternative
    compare["group_official"] = fi.quadrant_group(compare.future_score_official, compare.present_score, client)
    compare["group_alternative"] = fi.quadrant_group(compare.future_score_alternative, compare.present_score, client)
    compare.loc[client, ["group_official", "group_alternative"]] = "client"
    compare["cn_share_of_newest_pct"] = mix.get("CN", pd.Series(0.0, index=firms)).reindex(firms)
    compare = compare.sort_values("future_score_official", ascending=False)
    compare.index.name = "firm"
    spearman = compare.future_score_official.corr(compare.future_score_alternative, method="spearman")
    moved = compare[(compare.group_official != compare.group_alternative)]

    save_csv_in = lambda df, name: (df.to_csv(out_dir / name), print("table saved: ", out_dir / name))
    save_csv_in(office_table.round(2), "winners_by_first_office.csv")
    save_csv_in(mix.round(1), "firm_first_office_mix.csv")
    save_csv_in(metrics.round(4), "backtest_alternative_rule.csv")
    save_csv_in(firm_corr.round(3).to_frame("spearman_with_real_success"), "firm_check_alternative_rule.csv")
    save_csv_in(compare.round(2), "fairness_compare.csv")
    fairness_charts(office_table, compare, out_dir, client, how, official, other)
    (out_dir / "fairness_manifest.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(), "method": method, "best_model": best,
        "aggregation": how, "offices": offices, "official_rule": official, "alternative_rule": other,
        "spearman_official_vs_alternative": round(float(spearman), 3),
        "test_average_precision_alternative": metrics.average_precision.round(4).to_dict(),
        "firms_changing_group": moved[["group_official", "group_alternative"]].to_dict(orient="index"),
        "main_run": main.get("created_utc")}, indent=2, default=str), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n=== WINNERS BY FIRST PATENT OFFICE (families 2008-2019) ===")
    print("winners_same_year = compared with the same year only; winners_same_year_and_office = also the same office"
          " (close to, at most, 20% in every office by design)")
    print(office_table.round(1).to_string())
    print(f"\n=== BACKTEST WITH THE ALTERNATIVE RULE: {RULES[other]} (2016-2019) ===")
    print(metrics.round(3).to_string())
    print(f"\nFirm-level check, alternative rule (Spearman with the real share of winners; '{how}' is the one we use):")
    print(firm_corr.round(2).to_string())
    print(f"\n=== OFFICIAL ({RULES[official]}) vs ALTERNATIVE ({RULES[other]}) FUTURE SCORE · {how} · "
          f"Spearman between the two rankings: {spearman:.2f} ===")
    view = compare.copy()
    view.index = [short(f, 30) for f in view.index]
    print(view.round(1).to_string())
    print("\nFirms that change quadrant group:", ", ".join(f"{short(f)} ({r.group_official} -> {r.group_alternative})"
                                                       for f, r in moved.iterrows()) or "none")
    print("\nFairness check done (official rule unchanged). Outputs in", out_dir)


def fairness_charts(office_table, compare, out_dir, client, how, official, other):
    t = office_table.dropna(subset=["winners_same_year_pct"])
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = np.arange(len(t))
    ax.bar(xs - 0.2, t.winners_same_year_pct, 0.4, color=MID, label="compared with the same year only")
    ax.bar(xs + 0.2, t.winners_same_year_and_office_pct, 0.4, color=ORANGE,
           label="compared with the same year and office (official rule)")
    for x, n in zip(xs, t.families_2008_2019):
        ax.text(x, 1, f"{int(n):,}", ha="center", fontsize=7.5, color="white")
    ax.set_xticks(xs, t.index)
    ax.set(xlabel="first patent office of the family (number = families 2008-2019)", ylabel="winners (%)",
           title="Do some patent offices produce more 'winners' just by citing habits?")
    ax.legend(frameon=False, fontsize=8)
    save_figure_in(fig, out_dir / "07_winners_by_office.png")

    c = compare.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.38 * len(c) + 1.6))
    ys = np.arange(len(c))
    ax.hlines(ys, c.future_score_alternative, c.future_score_official, color=LIGHT, lw=2)
    ax.scatter(c.future_score_alternative, ys, color=MID, s=30, label=f"alternative: {RULES[other]}", zorder=3)
    ax.scatter(c.future_score_official, ys, s=55, zorder=3, label=f"official: {RULES[official]}",
               color=[ORANGE if f == client else NAVY for f in c.index])
    labels = [f"{short(f)}  ({cn:.0f}% CN)" + ("  (client)" if f == client else "")
              for f, cn in zip(c.index, c.cn_share_of_newest_pct)]
    ax.set_yticks(ys, labels, fontsize=8)
    ax.axvline(100, color=GREY, ls=":", lw=1)
    ax.set(xlabel=f"future score (100 = average firm; {fi.AGG_PLAIN[how]})",
           title="Future score: official rule (dark) and alternative rule (grey)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save_figure_in(fig, out_dir / "08_fairness_scores.png")


def save_figure_in(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figure saved:", path)


# ================================================================ charts

def charts(feat, target_table, bt, weight_table, table, gaps, gap_shares, client_spec, groups, features, how):
    client = CFG["client"]

    # 01 · the groups of families and the share of winners
    per_year = feat.groupby(["priority_year", "role"]).size().unstack(fill_value=0)
    colours = {"history": LIGHT, "train": NAVY, "test": BLUE, "newest": ORANGE}
    fig, ax = plt.subplots(figsize=(11, 3.8))
    bottom = np.zeros(len(per_year))
    for r in ("history", "train", "test", "newest"):
        if r in per_year:
            ax.bar(per_year.index, per_year[r], bottom=bottom, color=colours[r], label=r)
            bottom += per_year[r].to_numpy()
    ax2 = ax.twinx()
    known = target_table.winners_pct.dropna()
    known = known[known.index >= groups["train"][0]]
    ax2.plot(known.index, known.to_numpy(), color=GREY, marker="o", lw=1.2, label="winners (%)")
    ax2.set(ylim=(0, 40), ylabel="winners (% of the year)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set(xlabel="priority year", ylabel="families",
           title=f"Learn on {groups['train'][0]}-{groups['train'][1]}, test on {groups['test'][0]}-"
                 f"{groups['test'][1]}, score {groups['newest'][0]}-{groups['newest'][1]}")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, ncol=5, loc="upper left", fontsize=9)
    save_figure(fig, "01_groups_and_winners.png")

    # 02 · precision-recall curves on the test years
    y_test = bt["y_test"]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for i, (name, s) in enumerate(bt["rankings"].items()):
        p, r, _ = precision_recall_curve(y_test, s)
        kind = bt["metrics"].loc[name, "kind"]
        ax.plot(r, p, color=ORANGE if kind == "recipe" else LINES[i % len(LINES)],
                lw=2.2 if kind != "baseline" else 1.2, ls="--" if kind == "baseline" else "-",
                label=f"{name} (AP {bt['metrics'].loc[name, 'average_precision']:.2f})")
    base = y_test.mean()
    ax.axhline(base, color=GREY, ls=":", lw=1)
    ax.text(0.5, base, f"random pick = {base:.0%}", color=GREY, fontsize=9, va="bottom", ha="center")
    ax.set(xlabel="share of the real winners found (recall)", ylabel="share of the flagged families that won (precision)",
           ylim=(0, 1.02), title=f"Backtest on {groups['test'][0]}-{groups['test'][1]} families: higher curve = better")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    save_figure(fig, "02_backtest_precision_recall.png")

    # 03 · which signals mattered in the past (logistic regression, mean |SHAP|)
    w = weight_table.sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(w) + 1.4))
    ax.barh([fi.PLAIN[f] for f in w.index], w.mean_abs_shap, color=[ORANGE if c > 0 else MID for c in w.coefficient])
    for i, (f, row) in enumerate(w.iterrows()):
        note = (f"  weight {row.recipe_weight:.0%}" if row.recipe_weight > 0 else
                "  lowers the chance: not in recipe" if row.direction == "lowers" else "  no effect: not in recipe")
        ax.text(row.mean_abs_shap, i, note, va="center", fontsize=8, color=GREY)
    ax.set(xlabel="average effect on the prediction (mean |SHAP|, log-odds)",
           title="Signals of past winners: orange = raises the chance (used in the recipe)")
    ax.set_xlim(0, w.mean_abs_shap.max() * 1.6)
    save_figure(fig, "03_signal_weights.png")

    # 04 · the future score of the firms
    t = table.iloc[::-1]
    labels = [short(f) + ("  (client)" if f == client else "") + (" *" if few else "")
              for f, few in zip(t.index, t.few_newest_families)]
    fig, ax = plt.subplots(figsize=(10, 0.38 * len(t) + 1.6))
    ax.hlines(range(len(t)), 0, t.future_score, color=LIGHT, lw=2)
    if "future_score_p05" in t:          # 90% band from resampling the firm's newest families
        ax.hlines(range(len(t)), t.future_score_p05, t.future_score_p95, color=MID, lw=4, alpha=0.6, zorder=2)
    ax.scatter(t.future_score, range(len(t)), s=60, zorder=3,
               color=[ORANGE if f == client else NAVY for f in t.index])
    right = t[["future_score", "future_score_p95"]].max(axis=1) if "future_score_p95" in t else t.future_score
    for i, (f, row) in enumerate(t.iterrows()):
        ax.text(right[f], i, f"  {row.future_score:.0f}  ({int(row.newest_families)} fam.)",
                va="center", fontsize=8, color=GREY)
    ax.axvline(100, color=GREY, ls=":", lw=1)
    ax.set_yticks(range(len(t)), labels)
    for tick in ax.get_yticklabels():
        if "(client)" in tick.get_text():
            tick.set_color(ORANGE)
    ax.set_xlim(0, t.future_score.max() * 1.25 + 1)
    ax.set(xlabel=f"future score (100 = average firm; {fi.AGG_PLAIN[how]}, {groups['newest'][0]}-"
                  f"{groups['newest'][1]})",
           title=f"Future score, {'recipe' if bt['winner'] == 'recipe' else bt['best_model'].lower()}  "
                 f"(grey bar: 90% band; * fewer than {CFG['min_newest_families']} newest families)")
    save_figure(fig, "04_future_score.png")

    # 05 · preview of the quadrant (Step 5 builds the final one)
    fig, ax = plt.subplots(figsize=(9.5, 7))
    x, yv = table.future_score, table.present_score
    xm, ym = x.drop(client, errors="ignore").median(), yv.drop(client, errors="ignore").median()
    ax.axvline(xm, color=GREY, lw=0.8)
    ax.axhline(ym, color=GREY, lw=0.8)
    for f in table.index:
        is_client = f == client
        ax.scatter(x[f], yv[f], s=200 if is_client else 60, marker="*" if is_client else "o",
                   color=ORANGE if is_client else NAVY, zorder=3)
        ax.annotate(short(f, 18) + (" (client)" if is_client else ""), (x[f], yv[f]), xytext=(5, 3),
                    textcoords="offset points", fontsize=7.5, color=ORANGE if is_client else NAVY)
    ax.margins(x=0.15, y=0.1)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    for text, xx, yy, ha, va in [("Challengers", x0, y1, "left", "top"), ("Leaders", x1, y1, "right", "top"),
                                 ("Niche players", x0, y0, "left", "bottom"), ("Visionaries", x1, y0, "right", "bottom")]:
        ax.text(xx, yy, f" {text} ", ha=ha, va=va, fontsize=11, color=MID, weight="bold")
    ax.set(xlabel="future score (Step 4)", ylabel="present score (Step 3)",
           title="Preview of the Magic Quadrant (lines = medians of the candidates; Step 5 finalises it)")
    save_figure(fig, "05_quadrant_preview.png")

    # 06 · what each firm's newest families cover, next to Toyota's strengths
    newest_ids = feat.index[feat.role == "newest"]
    shares = gap_shares.drop(client, errors="ignore")
    shares = shares.loc[table.index.drop(client, errors="ignore")]
    top_subfields = shares.sum().sort_values(ascending=False).head(12).index
    shown = shares[top_subfields]
    fig, ax = plt.subplots(figsize=(12, 0.36 * len(shown) + 2.4))
    im = ax.imshow(shown.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=max(shown.to_numpy().max(), 0.01))
    spec = client_spec.reindex(top_subfields)
    ax.set_xticks(range(len(top_subfields)),
                  [f"{s}\nToyota {v:.2f}" for s, v in zip(top_subfields, spec)], rotation=90, fontsize=8)
    for tick, v in zip(ax.get_xticklabels(), spec):
        if v < 1:
            tick.set_color(ORANGE)
    ax.set_yticks(range(len(shown)), [short(f) for f in shown.index], fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.025, label="share of the firm's newest families")
    ax.set_title(f"Where each firm's {groups['newest'][0]}-{groups['newest'][1]} families are, and where Toyota is thin "
                 "(orange code = Toyota below the sector, specialisation < 1)", fontsize=10)
    save_figure(fig, "06_toyota_gaps.png")


# ================================================================ report

def report(summary, target_table, drift, bt, weight_table, importance, last_check, table, choice_table, firm_corr,
           gaps, caught_on, groups, how, office_table):
    pd.set_option("display.width", 200)
    print("\n=== FAMILY GROUPS ===")
    print(summary.round(2).to_string())
    print(f"\nWinners by priority year (above the 80th percentile of citations within {CFG['horizon']} years, "
          f"compared with families of the {RULES[CFG.get('winner_comparison', 'year')]}):")
    shown = target_table[(target_table.index >= groups["train"][0])].round(2)
    print(shown.to_string())
    print("\nAverage signals by group (are the newest families different from the past?):")
    print(drift.round(2).to_string())

    v0, v1 = CFG["validation_years"]
    print(f"\n=== VALIDATION on {v0}-{v1} (methods learned on {groups['train'][0]}-{v0 - 1}): the choice is made here ===")
    print(bt["val_metrics"].round(3).to_string())
    print(f"\nBest model on validation: {bt['best_model']}.  Used for the future score: "
          f"{'the recipe' if bt['winner'] == 'recipe' else 'the ' + bt['best_model'].lower()}")
    print(f"\n=== TEST on {groups['test'][0]}-{groups['test'][1]} ({len(bt['y_test']):,} families, "
          f"{bt['y_test'].mean():.1%} winners; methods learned on {groups['train'][0]}-{groups['train'][1]}) ===")
    print(bt["metrics"].round(3).to_string())
    print("\nInside each first patent office (test years; AUC 0.5 = no better than chance):")
    print(office_table.round(3).to_string())
    print("\nRecipe weights (logistic regression on all labelled years, mean |SHAP|; negative signals get 0):")
    print(weight_table.round(3).sort_values("mean_abs_shap", ascending=False).to_string())
    if importance is not None:
        print(f"\nWhat the {bt['best_model'].lower()} relies on (drop in average precision without each signal):")
        print(importance.round(4).head(8).to_string(index=False))
    if last_check:
        print(f"\nLast check on {last_check['years']} (newest years whose outcome is already known, "
              f"{last_check['families']:,} families, {last_check['base_rate']:.1%} winners): "
              f"average precision model {last_check['model_average_precision']:.3f}, "
              f"recipe {last_check['recipe_average_precision']:.3f}")

    print(f"\n=== HOW TO ADD UP EACH FIRM'S FAMILIES (check on {groups['test'][0]}-{groups['test'][1]}, firms with >= "
          f"{CFG['min_test_families']} families) ===")
    print("Spearman correlation with the share of the firm's families that REALLY became winners (1 = same order):")
    print(firm_corr.round(2).to_string())
    print("\nSize-free = |Spearman with the number of families| <= "
          f"{CFG['size_free_limit']}; 'used' was declared in the config before this check:")
    print(choice_table.drop(columns="meaning").round(2).to_string())
    print(f"Used: {how} = {fi.AGG_PLAIN[how]}")

    print(f"\n=== FUTURE SCORE · newest filings {groups['newest'][0]}-{groups['newest'][1]} · {how} ===")
    cols = ["future_rank", "role", "newest_families", "future_score", "future_score_p05", "future_score_p95",
            "future_score_model", "future_score_recipe", "present_score"] + [c for c in table.columns if c.startswith("rank_if_")]
    view = table[cols].round(1)
    view.index = [short(f, 30) + (" *" if few else "") for f, few in zip(table.index, table.few_newest_families)]
    print(view.to_string())
    print(f"* fewer than {CFG['min_newest_families']} newest families")
    print("\n=== TOYOTA'S GAPS: what each firm's newest families bring ===")
    print(gaps.round(2).to_string())
    print("\nNew technology combinations since", groups["test"][0], "that others reused most:")
    print(caught_on.head(10).to_string(index=False))
    print("\nStep 4 done. Outputs in", STEP4_DIR)


def main():
    warnings.filterwarnings("ignore", message=".*constant.*")     # a constant column has no rank correlation: shown as NaN
    parser = argparse.ArgumentParser(description="Step 4 · future score (tutorial 50)")
    parser.add_argument("command", choices=("extract", "score", "fairness"))
    args = parser.parse_args()
    {"extract": extract, "score": score, "fairness": fairness}[args.command]()


if __name__ == "__main__":
    main()
