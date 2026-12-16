"""Step 7 (C3): skill lexicon + string-similarity skill matching.

1. Skill lexicon: canonical skill -> aliases (variants, abbreviations).
   "IMPLIES" rules: e.g. MySQL / PostgreSQL / T-SQL mentions count as evidence of SQL.
2. Two string-similarity measures, implemented from scratch:
     - Levenshtein ratio      = 1 - edit_distance / max(len)
     - character-trigram Jaccard = |A ∩ B| / |A ∪ B| over padded trigrams
3. Final matcher: exact alias lookup -> implies rules -> fuzzy fallback that needs
   BOTH similarity measures above their thresholds (thresholds tuned on a DEV half
   of the hand-labelled pairs, reported on the TEST half).
4. Evaluation: precision / recall of (a) Levenshtein only, (b) trigram Jaccard only,
   (c) final matcher, on data/raw/skill_pairs_labelled.csv (>= 100 pairs).
5. Skill-match score for every (JD, CV) pair -> data/processed/skill_scores.pkl

Output:
    results/c3_matcher_eval.txt, results/c3_errors.csv, results/c3_ambiguous_contexts.txt
    data/processed/skill_scores.pkl
"""
import os, re, sys
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_RAW, DATA_PROC, RESULTS, SEED, set_seeds

set_seeds()

# =====================================================================
# 1. SKILL LEXICON  (canonical: [aliases])  -- canonical name is also an alias
# =====================================================================
LEXICON = {
    # ---- IT / data ----
    "python": ["python", "python3", "python 3", "py"],
    "sql": ["sql", "structured query language", "ms sql", "sql server"],
    "mysql": ["mysql", "my sql"],
    "postgresql": ["postgresql", "postgres", "postgre", "psql"],
    "tsql": ["tsql", "t sql", "plsql", "pl sql", "transact sql"],
    "oracle database": ["oracle database", "oracle db", "oracle 11g", "oracle 12c"],
    "nosql": ["nosql", "mongodb", "cassandra"],
    "java": ["java", "core java", "java ee", "j2ee", "jsp", "spring boot"],
    "javascript": ["javascript", "js", "ecmascript", "jquery"],
    "typescript": ["typescript"],
    "csharp": ["csharp", "c sharp"],
    "cplusplus": ["cplusplus"],
    "dotnet": ["dotnet", "asp dotnet", "vb dotnet"],
    "php": ["php"],
    "html": ["html", "html5", "xhtml"],
    "css": ["css", "css3"],
    "react": ["react", "reactjs", "react js"],
    "angular": ["angular", "angularjs"],
    "nodejs": ["nodejs", "node"],
    "scikit-learn": ["scikitlearn", "sklearn", "scikit"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "machine learning": ["machine learning", "ml"],
    "data analysis": ["data analysis", "data analytics", "data analyst"],
    "etl": ["etl", "extract transform load", "ssis"],
    "data warehousing": ["data warehousing", "data warehouse"],
    "spark": ["spark", "pyspark", "apache spark"],
    "hadoop": ["hadoop", "hdfs", "hive"],
    "airflow": ["airflow", "apache airflow"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "git": ["git", "github", "gitlab"],
    "linux": ["linux", "unix", "ubuntu", "red hat"],
    "rest api": ["rest api", "restful", "rest apis", "web services"],
    "tableau": ["tableau"],
    "power bi": ["powerbi"],
    "excel": ["excel", "microsoft excel", "ms excel", "pivot tables", "vlookup"],
    "ms office": ["ms office", "microsoft office", "office suite", "powerpoint", "outlook"],
    "sap": ["sap", "sap erp"],
    "salesforce": ["salesforce", "salesforce com"],
    "agile": ["agile", "scrum", "kanban"],
    "jira": ["jira"],
    "networking": ["networking", "tcp ip", "lan", "wan", "cisco"],
    "active directory": ["active directory"],
    "vmware": ["vmware", "virtualization"],
    "cybersecurity": ["cybersecurity", "cyber security", "information security", "information assurance"],
    "sharepoint": ["sharepoint"],
    "visio": ["visio", "ms visio"],
    "sas": ["sas"],
    "spss": ["spss"],
    "vba": ["vba", "macros"],
    "matlab": ["matlab"],
    # ---- HR ----
    "recruiting": ["recruiting", "recruitment", "talent acquisition", "sourcing", "full cycle recruiting"],
    "onboarding": ["onboarding", "new hire orientation", "offboarding"],
    "payroll": ["payroll", "payroll processing", "adp", "paychex"],
    "benefits administration": ["benefits administration", "benefits", "employee benefits"],
    "employee relations": ["employee relations", "labor relations"],
    "performance management": ["performance management", "performance appraisal", "performance reviews"],
    "hris": ["hris", "workday", "successfactors", "human resources information system"],
    "labor law": ["labor law", "labour law", "employment law", "flsa", "fmla", "eeo"],
    "training and development": ["training and development", "employee training", "learning and development"],
    "conflict resolution": ["conflict resolution", "mediation"],
    "interviewing": ["interviewing", "interviews"],
    # ---- Finance ----
    "financial modeling": ["financial modeling", "financial modelling", "financial models"],
    "forecasting": ["forecasting", "forecast", "forecasts"],
    "budgeting": ["budgeting", "budget", "budgets"],
    "variance analysis": ["variance analysis", "variance"],
    "financial reporting": ["financial reporting", "financial reports"],
    "financial statements": ["financial statements", "balance sheet", "income statement", "cash flow"],
    "gaap": ["gaap", "us gaap"],
    "ifrs": ["ifrs"],
    "accounts payable": ["accounts payable", "a p"],
    "accounts receivable": ["accounts receivable", "a r", "billing"],
    "reconciliation": ["reconciliation", "reconciliations", "account reconciliation", "bank reconciliation"],
    "audit": ["audit", "auditing", "internal audit"],
    "tax": ["tax", "taxation", "tax returns"],
    "quickbooks": ["quickbooks", "quick books"],
    "general ledger": ["general ledger", "gl"],
    "fpa": ["fpa", "financial planning and analysis", "financial planning"],
    "cpa": ["cpa", "certified public accountant"],
    "cfa": ["cfa", "chartered financial analyst"],
    "valuation": ["valuation", "dcf", "npv", "irr"],
    # ---- Healthcare ----
    "patient care": ["patient care", "patient care plans", "direct patient care"],
    "registered nurse": ["registered nurse", "rn", "nursing"],
    "bls": ["bls", "basic life support", "cpr"],
    "acls": ["acls", "advanced cardiac life support"],
    "medication administration": ["medication administration", "administer medications", "medications"],
    "iv therapy": ["iv therapy", "iv", "intravenous"],
    "wound care": ["wound care"],
    "ehr": ["ehr", "emr", "electronic health records", "electronic medical records", "epic", "cerner", "meditech"],
    "infection control": ["infection control"],
    "hipaa": ["hipaa"],
    "phlebotomy": ["phlebotomy", "venipuncture"],
    "triage": ["triage"],
    "vital signs": ["vital signs", "vitals"],
    "care planning": ["care planning", "care plans", "care plan"],
    # ---- Teaching ----
    "lesson planning": ["lesson planning", "lesson plans", "lesson plan"],
    "curriculum development": ["curriculum development", "curriculum design", "curriculum"],
    "classroom management": ["classroom management"],
    "student assessment": ["student assessment", "assessment", "assessments", "grading"],
    "differentiated instruction": ["differentiated instruction", "differentiation"],
    "special education": ["special education", "sen", "iep", "special needs"],
    "safeguarding": ["safeguarding", "child protection"],
    "educational technology": ["educational technology", "google classroom", "smart board", "smartboard"],
    "esl": ["esl", "english as a second language", "efl", "tesol"],
    "early childhood education": ["early childhood education", "early childhood", "preschool", "kindergarten"],
    "tutoring": ["tutoring", "tutor"],
    # ---- Design ----
    "photoshop": ["photoshop", "adobe photoshop"],
    "illustrator": ["illustrator", "adobe illustrator"],
    "indesign": ["indesign", "adobe indesign"],
    "adobe creative suite": ["adobe creative suite", "creative suite", "adobe creative cloud", "creative cloud"],
    "figma": ["figma"],
    "sketch": ["sketch app"],
    "after effects": ["after effects"],
    "premiere": ["premiere", "premiere pro"],
    "typography": ["typography"],
    "branding": ["branding", "brand identity", "visual identity"],
    "wireframing": ["wireframing", "wireframes", "mockups", "mock ups"],
    "ux design": ["ux design", "ux", "user experience"],
    "ui design": ["ui design", "ui", "user interface"],
    "prototyping": ["prototyping", "prototypes"],
    "layout design": ["layout design", "layout", "page layout"],
    "dreamweaver": ["dreamweaver"],
    "coreldraw": ["coreldraw", "corel draw"],
    "illustration": ["illustration", "illustrations"],
    "photography": ["photography"],
    # ---- Engineering ----
    "autocad": ["autocad", "auto cad"],
    "solidworks": ["solidworks", "solid works"],
    "catia": ["catia"],
    "fea": ["fea", "finite element analysis", "ansys"],
    "mechanical design": ["mechanical design"],
    "technical drawing": ["technical drawing", "technical drawings", "engineering drawings", "blueprints"],
    "project management": ["project management", "project manager", "pmp"],
    "ms project": ["ms project", "microsoft project"],
    "six sigma": ["six sigma", "lean six sigma", "green belt", "black belt"],
    "lean manufacturing": ["lean manufacturing", "lean", "kaizen", "5s"],
    "fmea": ["fmea"],
    "root cause analysis": ["root cause analysis", "rca"],
    "iso 9001": ["iso 9001", "iso"],
    "plc": ["plc", "plc programming"],
    "cad": ["cad", "computer aided design"],
    "revit": ["revit"],
    "microstation": ["microstation"],
    "welding": ["welding"],
    "machining": ["machining", "cnc"],
    "quality control": ["quality control", "quality assurance", "qa qc"],
    # ---- Sales ----
    "b2b sales": ["b2b sales", "b2b", "business to business"],
    "account management": ["account management", "key account management", "account manager"],
    "lead generation": ["lead generation", "leads"],
    "prospecting": ["prospecting"],
    "cold calling": ["cold calling", "cold calls"],
    "negotiation": ["negotiation", "negotiating", "negotiations"],
    "crm": ["crm", "customer relationship management", "hubspot"],
    "sales forecasting": ["sales forecasting", "sales forecast"],
    "pipeline management": ["pipeline management", "sales pipeline", "pipeline"],
    "customer service": ["customer service", "customer support"],
    "business development": ["business development"],
    "closing": ["closing", "closing deals", "closing sales"],
    # ---- Soft skills ----
    "communication": ["communication", "communication skills"],
    "teamwork": ["teamwork", "team player"],
    "leadership": ["leadership"],
    "problem solving": ["problem solving", "problem solver"],
    "time management": ["time management"],
}

# mention of the key-skill counts as evidence of the value-skills (asymmetric!)
IMPLIES = {
    "mysql": ["sql"], "postgresql": ["sql"], "tsql": ["sql"], "oracle database": ["sql"],
    "salesforce": ["crm"], "photoshop": ["adobe creative suite"],
    "illustrator": ["adobe creative suite"], "indesign": ["adobe creative suite"],
    "solidworks": ["cad"], "autocad": ["cad"], "catia": ["cad"], "revit": ["cad"],
    "power bi": ["data analysis"], "tableau": ["data analysis"],
}

# =====================================================================
# 2. Normalisation (same tech-token protection idea as prep.py)
# =====================================================================
_SPECIAL = [
    (r"(?<![\w])c\+\+", " cplusplus "), (r"(?<![\w])c#", " csharp "),
    (r"(?<![\w])\.net\b", " dotnet "), (r"\bnode\.?js\b", " nodejs "),
    (r"\bscikit[\s\-]?learn\b", " scikitlearn "), (r"\bpower\s?bi\b", " powerbi "),
    (r"\bpl\s?/\s?sql\b", " plsql "), (r"\bt-sql\b", " tsql "),
    (r"\bfp\s?&\s?a\b", " fpa "), (r"\bb2b\b", " b2b "),
]
_SPECIAL = [(re.compile(p, re.I), r) for p, r in _SPECIAL]


def normalise(s):
    s = str(s)
    for pat, rep in _SPECIAL:
        s = pat.sub(rep, s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


ALIAS_TO_SKILL = {}
for skill, aliases in LEXICON.items():
    for a in aliases + [skill]:
        ALIAS_TO_SKILL[normalise(a)] = skill
MAX_N = max(len(a.split()) for a in ALIAS_TO_SKILL)


def expand(skills):
    """Add implied skills (MySQL -> SQL etc.)."""
    out = set(skills)
    for s in skills:
        out.update(IMPLIES.get(s, []))
    return out


# =====================================================================
# 3. String similarity measures (implemented from scratch)
# =====================================================================
def levenshtein(a, b):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def lev_ratio(a, b):
    if not a and not b:
        return 1.0
    return 1 - levenshtein(a, b) / max(len(a), len(b))


def trigrams(s):
    s = f"  {s} "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def jaccard3(a, b):
    A, B = trigrams(a), trigrams(b)
    return len(A & B) / len(A | B) if A | B else 0.0


# =====================================================================
# 4. Matchers
# =====================================================================
MIN_FUZZY_LEN = 5          # never fuzzy-match short strings ("java" vs "jira")
# n-grams containing a function word are never fuzzy-matched
# (found in testing: "of manufacturing" was fuzzy-matched to "lean manufacturing")
FUZZY_STOP = {"of", "and", "the", "in", "to", "for", "with", "a", "an", "on", "at",
              "by", "or", "as", "from", "my", "our", "all", "new", "is", "be"}

# trigram index of aliases -> fast candidate lookup for fuzzy matching
_TRI_INDEX = defaultdict(set)
for _a in ALIAS_TO_SKILL:
    for _t in trigrams(_a):
        _TRI_INDEX[_t].add(_a)


def fuzzy_lookup(term, t_lev, t_jac):
    """Fuzzy fallback for an n-gram that had no exact alias match.
    1. space-insensitive exact match: "java script" -> "javascript", "in design" -> "indesign"
    2. string similarity: Levenshtein ratio >= t_lev AND trigram Jaccard >= t_jac.
       Multi-word terms (added after inspecting real-CV matches such as
       "team management" -> "time management"): the term and the alias must share at
       least one IDENTICAL word, and every other word must itself be close (lev >= t_lev).
    """
    joined = term.replace(" ", "")
    if " " in term and joined in ALIAS_TO_SKILL:
        return ALIAS_TO_SKILL[joined]
    if len(joined) < MIN_FUZZY_LEN:
        return None
    toks = term.split()
    cands = set()
    for t in trigrams(term):
        cands |= _TRI_INDEX.get(t, set())
    best, best_score = None, 0.0
    for a in cands:
        a_toks = a.split()
        if len(a) < MIN_FUZZY_LEN or len(a_toks) != len(toks):
            continue
        if len(toks) > 1:
            same = [x == y for x, y in zip(toks, a_toks)]
            if not any(same):
                continue
            if any((not sm) and (len(x) < 4 or lev_ratio(x, y) < t_lev)
                   for sm, x, y in zip(same, toks, a_toks)):
                continue
        j = jaccard3(term, a)
        if j < t_jac:
            continue
        r = lev_ratio(term, a)
        if r >= t_lev and r + j > best_score:
            best, best_score = ALIAS_TO_SKILL[a], r + j
    return best


def match_final(mention, skill, t_lev, t_jac):
    """Is `mention` valid evidence of `skill`? Uses exactly the same procedure as on
    real CV text: exact alias n-grams -> implies rules -> fuzzy fallback."""
    return skill in extract_skills(mention, t_lev, t_jac)


def match_lev_only(mention, skill, t):
    m = normalise(mention)
    return max(lev_ratio(m, normalise(a)) for a in LEXICON[skill] + [skill]) >= t


def match_jac_only(mention, skill, t):
    m = normalise(mention)
    return max(jaccard3(m, normalise(a)) for a in LEXICON[skill] + [skill]) >= t


# =====================================================================
# 5. Extracting skills from a document
# =====================================================================
def extract_skills(text, t_lev, t_jac, fuzzy_cache=None, use_fuzzy=True):
    toks = normalise(text).split()
    found = set()
    exact_hit = [False] * len(toks)
    for n in range(MAX_N, 0, -1):                       # longest match first
        for i in range(len(toks) - n + 1):
            if any(exact_hit[i:i + n]):
                continue
            g = " ".join(toks[i:i + n])
            if n > 1 and g not in ALIAS_TO_SKILL and g.replace(" ", "") in ALIAS_TO_SKILL:
                g = g.replace(" ", "")          # space-insensitive: "java script" -> "javascript"
            if g in ALIAS_TO_SKILL:
                found.add(ALIAS_TO_SKILL[g])
                for k in range(i, i + n):
                    exact_hit[k] = True
    if use_fuzzy:                                        # fuzzy only for leftover words
        for n in (1, 2):
            for i in range(len(toks) - n + 1):
                if any(exact_hit[i:i + n]) or any(t in FUZZY_STOP for t in toks[i:i + n]):
                    continue
                g = " ".join(toks[i:i + n])
                if fuzzy_cache is not None and g in fuzzy_cache:
                    hit = fuzzy_cache[g]
                else:
                    hit = fuzzy_lookup(g, t_lev, t_jac)
                    if fuzzy_cache is not None:
                        fuzzy_cache[g] = hit
                if hit:
                    found.add(hit)
    return expand(found)


# =====================================================================
# 6. Evaluation on hand-labelled pairs
# =====================================================================
def prf(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1, tp, fp, fn


def main():
    lines = []
    pairs = pd.read_csv(os.path.join(DATA_RAW, "skill_pairs_labelled.csv"))
    pairs = pairs[pairs["skill"].isin(LEXICON)].reset_index(drop=True)
    rng = np.random.RandomState(SEED)
    is_dev = np.zeros(len(pairs), bool)
    is_dev[rng.permutation(len(pairs))[: len(pairs) // 2]] = True
    dev, test = pairs[is_dev], pairs[~is_dev]
    lines.append(f"Hand-labelled skill pairs: {len(pairs)} "
                 f"(positives={pairs.label.sum()}, negatives={(pairs.label == 0).sum()}); "
                 f"dev={len(dev)}, test={len(test)} (random 50/50, seed {SEED})")

    # ---- tune thresholds on DEV (maximise F1) ----
    grid = np.round(np.arange(0.50, 0.96, 0.05), 2)
    best_lev = max(grid, key=lambda t: (prf(dev.label, [match_lev_only(m, s, t) for m, s in zip(dev.mention, dev.skill)])[2], t))
    best_jac = max(grid, key=lambda t: (prf(dev.label, [match_jac_only(m, s, t) for m, s in zip(dev.mention, dev.skill)])[2], t))
    best_fin = max(((a, b) for a in grid for b in grid),
                   key=lambda ab: (prf(dev.label, [match_final(m, s, *ab) for m, s in zip(dev.mention, dev.skill)])[2], ab))
    lines.append(f"Thresholds tuned on dev: Levenshtein-only t={best_lev}, Jaccard-only t={best_jac}, "
                 f"final fuzzy fallback t_lev={best_fin[0]}, t_jac={best_fin[1]}")
    import json
    from config import MODELS
    os.makedirs(MODELS, exist_ok=True)
    json.dump({"t_lev": float(best_fin[0]), "t_jac": float(best_fin[1])},
              open(os.path.join(MODELS, "skill_thresholds.json"), "w"))

    # ---- report on TEST and ALL ----
    lines.append("\nMatcher                      | split | Precision | Recall |   F1  | TP | FP | FN")
    methods = {
        "Levenshtein ratio only": lambda m, s: match_lev_only(m, s, best_lev),
        "Char-trigram Jaccard only": lambda m, s: match_jac_only(m, s, best_jac),
        "Final (lexicon+implies+fuzzy)": lambda m, s: match_final(m, s, *best_fin),
    }
    err_rows = []
    for name, fn in methods.items():
        for split_name, df in (("test", test), ("all", pairs)):
            pred = [int(fn(m, s)) for m, s in zip(df.mention, df.skill)]
            p, r, f, tp, fp, fnn = prf(df.label, pred)
            lines.append(f"{name:29s}| {split_name:5s} |   {p:.3f}   | {r:.3f}  | {f:.3f} | {tp:2d} | {fp:2d} | {fnn:2d}")
            if split_name == "all":
                for (_, row), pr in zip(df.iterrows(), pred):
                    if pr != row.label:
                        err_rows.append(dict(matcher=name, mention=row.mention, skill=row.skill,
                                             label=row.label, predicted=pr,
                                             error="false positive" if pr else "false negative",
                                             lev=round(lev_ratio(normalise(row.mention), normalise(row.skill)), 2),
                                             jaccard=round(jaccard3(normalise(row.mention), normalise(row.skill)), 2),
                                             note=row.get("note", "")))
    errors = pd.DataFrame(err_rows)
    errors.to_csv(os.path.join(RESULTS, "c3_errors.csv"), index=False)
    lines.append("\nErrors of the FINAL matcher (all pairs):")
    fe = errors[errors.matcher.str.startswith("Final")]
    lines.append(fe[["mention", "skill", "label", "error", "lev", "jaccard"]].to_string(index=False) if len(fe) else "  none")
    lines.append("\nExamples of errors of the single-measure matchers:")
    for name in ["Levenshtein ratio only", "Char-trigram Jaccard only"]:
        ex = errors[errors.matcher == name].head(6)
        lines.append(f"  {name}:")
        for r in ex.itertuples():
            lines.append(f"     '{r.mention}' vs '{r.skill}' -> {r.error} (lev={r.lev}, jaccard={r.jaccard})")

    # ---- skill-match scores for every (JD, CV) pair ----
    cvs = pd.read_pickle(os.path.join(DATA_PROC, "cvs_split.pkl"))
    jds = pd.read_pickle(os.path.join(DATA_PROC, "jds.pkl"))
    cache = {}
    print("Extracting skills from CVs (1-3 minutes)...")
    cv_sk = {cid: extract_skills(t, *best_fin, cache) for cid, t in zip(cvs.cv_id, cvs.text_clean)}
    jd_sk = {}
    for r in jds.itertuples():
        s = extract_skills(r.sec_skills, *best_fin, cache)
        jd_sk[r.jd_id] = s if len(s) >= 3 else extract_skills(r.text_clean, *best_fin, cache)
    rows = []
    for jd_id, js in jd_sk.items():
        for cid, cs in cv_sk.items():
            m = js & cs
            rows.append(dict(jd_id=jd_id, cv_id=cid, n_jd_skills=len(js), n_matched=len(m),
                             skill_score=len(m) / max(len(js), 1), matched_skills=sorted(m)))
    scores = pd.DataFrame(rows)
    scores.to_pickle(os.path.join(DATA_PROC, "skill_scores.pkl"))
    pd.to_pickle({"cv_skills": cv_sk, "jd_skills": jd_sk}, os.path.join(DATA_PROC, "extracted_skills.pkl"))

    lines.append(f"\nLexicon: {len(LEXICON)} canonical skills, {len(ALIAS_TO_SKILL)} aliases, "
                 f"{len(IMPLIES)} implication rules")
    lines.append("Skills extracted per JD (from 'Required skills' + 'Nice to have'):")
    for k, v in jd_sk.items():
        lines.append(f"  {k:18s} ({len(v):2d}): {', '.join(sorted(v))}")
    n_cv = np.array([len(v) for v in cv_sk.values()])
    lines.append(f"Skills per CV: mean={n_cv.mean():.1f}, median={np.median(n_cv):.0f}, "
                 f"CVs with 0 skills={int((n_cv == 0).sum())}")
    fuzzy_hits = {k: v for k, v in cache.items() if v}
    lines.append(f"Fuzzy (non-exact) matches used in the corpus: {len(fuzzy_hits)} distinct strings, e.g. "
                 + ", ".join(f"'{k}'->{v}" for k, v in list(fuzzy_hits.items())[:25]))
    pos = scores.merge(cvs[["cv_id", "category"]], on="cv_id").merge(
        jds[["jd_id", "category"]].rename(columns={"category": "jd_cat"}), on="jd_id")
    pos["label"] = (pos.category == pos.jd_cat).astype(int)
    lines.append("Mean skill score: relevant pairs = %.3f, non-relevant pairs = %.3f" % (
        pos[pos.label == 1].skill_score.mean(), pos[pos.label == 0].skill_score.mean()))

    # ---- context check for ambiguous skill words (failure-case evidence) ----
    amb = ["react", "spark", "epic", "closing", "agile", "lean", "sketch", "leads", "pipeline"]
    ctx = []
    for w in amb:
        it = cvs[cvs.category != "INFORMATION-TECHNOLOGY"]
        hits, seen_cat = [], set()
        for r in it.itertuples():
            if r.category in seen_cat:
                continue
            mm = re.search(rf"\b{w}\b", r.text_clean, re.I)
            if mm:
                seen_cat.add(r.category)
                hits.append(f"[{r.category}] ...{r.text_clean[max(0, mm.start()-60):mm.end()+60]}...")
            if len(hits) >= 4:
                break
        ctx.append(f"\n'{w}' found in {int(cv_sk_count(cv_sk, cvs, w))} non-IT CVs. Examples:")
        ctx += ["   " + h for h in hits]
    open(os.path.join(RESULTS, "c3_ambiguous_contexts.txt"), "w", encoding="utf-8").write("\n".join(ctx))

    report = "\n".join(lines)
    open(os.path.join(RESULTS, "c3_matcher_eval.txt"), "w", encoding="utf-8").write(report)
    print(report)
    print("\nAmbiguous-word contexts saved to results/c3_ambiguous_contexts.txt (use for failure cases)")
    print("Saved: data/processed/skill_scores.pkl, results/c3_*.txt/csv")


def cv_sk_count(cv_sk, cvs, word):
    skill = ALIAS_TO_SKILL.get(normalise(word))
    non_it = set(cvs[cvs.category != "INFORMATION-TECHNOLOGY"].cv_id)
    return sum(1 for cid, s in cv_sk.items() if cid in non_it and skill in s)


if __name__ == "__main__":
    main()