"""Step 4 (C1): clean, anonymise, tokenise, lemmatise and section the CVs and JDs.

Output:
    data/processed/cvs.pkl   one row per CV
    data/processed/jds.pkl   one row per JD
    results/corpus_stats.txt corpus statistics for the report
"""
import os, re, sys
from collections import Counter
import pandas as pd
import spacy

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_RAW, DATA_PROC, RESULTS, SEED, set_seeds

set_seeds()

# ------------------------------------------------------------------
# 1. Job families: JD file name -> CV category in the dataset
# ------------------------------------------------------------------
JD_TO_CATEGORY = {
    "it_data_engineer": "INFORMATION-TECHNOLOGY",
    "hr": "HR",
    "finance": "FINANCE",
    "healthcare": "HEALTHCARE",
    "teacher": "TEACHER",
    "designer": "DESIGNER",
    "engineering": "ENGINEERING",
    "sales": "SALES",
}

# ------------------------------------------------------------------
# 2. Personal data removal (ethics requirement)
# ------------------------------------------------------------------
PII_PATTERNS = {
    "email": re.compile(r"[\w\.\-+]+@[\w\.\-]+\.\w+"),
    "url":   re.compile(r"https?://\S+|www\.\S+"),
    "phone": re.compile(r"(?<!\d)(?:\+?\d[\d\-\s\(\)\.]{8,}\d)(?!\d)"),
}

def remove_pii(text, counter):
    for name, pat in PII_PATTERNS.items():
        text, n = pat.subn(" ", text)
        counter[name] += n
    return text

# ------------------------------------------------------------------
# 3. Protect technical tokens that tokenisers/lemmatisers would break
#    (e.g. "c++" -> "c", "scikit-learn" -> "scikit", "-", "learn")
# ------------------------------------------------------------------
TECH_REPLACEMENTS = [
    (r"(?<![\w])c\+\+", " cplusplus "),
    (r"(?<![\w])c#", " csharp "),
    (r"(?<![\w])\.net\b", " dotnet "),
    (r"\bnode\.?js\b", " nodejs "),
    (r"\bscikit[\s\-]?learn\b", " scikitlearn "),
    (r"\bpower\s?bi\b", " powerbi "),
    (r"\bms\s?excel\b", " excel "),
]
TECH_REPLACEMENTS = [(re.compile(p, re.I), r) for p, r in TECH_REPLACEMENTS]

# words the lemmatiser would damage ("pandas" -> "panda", "sales" -> "sale")
DO_NOT_LEMMATISE = {"pandas", "sales", "aws", "sas", "windows", "analytics",
                    "kubernetes", "numpy", "scipy", "jenkins", "ios", "dynamics",
                    "data", "media", "graphics", "logistics", "economics"}

# placeholders the dataset uses for anonymisation ("Company Name City , State")
# and resume boilerplate words -> carry no information, removed as domain stop words
DOMAIN_STOPWORDS = {"company", "name", "city", "state", "current", "summary",
                    "highlight", "highlights", "month", "year"}

def protect_tech(text):
    for pat, rep in TECH_REPLACEMENTS:
        text = pat.sub(rep, text)
    return text

# ------------------------------------------------------------------
# 4. Section splitting (skills / experience / education / other)
#    Headings in this dataset are Title Case words surrounded by 2+ spaces
# ------------------------------------------------------------------
SECTION_MAP = {
    "skills": "skills", "technical skills": "skills", "highlights": "skills",
    "skill highlights": "skills", "core qualifications": "skills",
    "qualifications": "skills", "areas of expertise": "skills",
    "core competencies": "skills", "required skills": "skills",
    "nice to have": "skills",
    "experience": "experience", "work history": "experience",
    "professional experience": "experience", "work experience": "experience",
    "employment history": "experience", "responsibilities": "experience",
    "education": "education", "education and training": "education",
    "education / experience": "education", "certifications": "education",
    "summary": "other", "professional summary": "other",
    "executive summary": "other", "accomplishments": "other",
    "additional information": "other", "interests": "other",
    "languages": "other", "about the role": "other", "what we offer": "other",
}
_heads = sorted(SECTION_MAP, key=len, reverse=True)
HEADING_RE = re.compile(
    r"(?:^|\s{2,}|\n)(" + "|".join(re.escape(h) for h in _heads) + r")\s*:?(?=\s{2,}|\s*\n|\s*$)",
    re.I)

def split_sections(text):
    sections = {"skills": [], "experience": [], "education": [], "other": []}
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        sections["other"].append(text)
    else:
        sections["other"].append(text[:matches[0].start()])        # title / preamble
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            sections[SECTION_MAP[m.group(1).lower()]].append(text[m.end():end])
    return {k: re.sub(r"\s+", " ", " ".join(v)).strip() for k, v in sections.items()}

# ------------------------------------------------------------------
# 5. Normalise -> tokenise -> lemmatise with spaCy
# ------------------------------------------------------------------
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
nlp.max_length = 2_000_000
TOKEN_OK = re.compile(r"^[a-z][a-z0-9_+#]*$")

def normalise(text):
    text = protect_tech(text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9_+#\s]", " ", text)   # punctuation -> space
    return re.sub(r"\s+", " ", text).strip()

def lemmatise_docs(texts, batch_size=50):
    out = []
    for doc in nlp.pipe((normalise(t) for t in texts), batch_size=batch_size):
        toks = []
        for t in doc:
            low = t.text
            if t.is_stop or len(low) < 2 or not TOKEN_OK.match(low):
                continue
            lemma = low if low in DO_NOT_LEMMATISE else t.lemma_.lower()
            if lemma in DOMAIN_STOPWORDS:
                continue
            toks.append(lemma)
        out.append(toks)
    return out

# ------------------------------------------------------------------
# 6. Process CVs
# ------------------------------------------------------------------
def main():
    log = []
    raw = pd.read_csv(os.path.join(DATA_RAW, "Resume.csv"))
    log.append(f"Raw CVs: {len(raw)}")

    raw["Resume_str"] = raw["Resume_str"].fillna("").astype(str)
    raw = raw[raw["Resume_str"].str.split().str.len() >= 20]
    log.append(f"After dropping empty/very short CVs (<20 words): {len(raw)}")
    norm_key = raw["Resume_str"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    raw = raw[~norm_key.duplicated()].reset_index(drop=True)
    log.append(f"After dropping exact duplicates: {len(raw)}")

    pii = Counter()
    raw["text_clean"] = [remove_pii(t, pii) for t in raw["Resume_str"]]
    log.append(f"PII removed: {dict(pii)}")

    secs = [split_sections(t) for t in raw["text_clean"]]
    cvs = pd.DataFrame({
        "cv_id": raw["ID"].astype(str),
        "category": raw["Category"],
        "text_clean": raw["text_clean"].str.replace(r"\s+", " ", regex=True).str.strip(),
        "sec_skills": [s["skills"] for s in secs],
        "sec_experience": [s["experience"] for s in secs],
        "sec_education": [s["education"] for s in secs],
        "sec_other": [s["other"] for s in secs],
    })

    print("Lemmatising CVs with spaCy (takes a few minutes)...")
    cvs["tokens"] = lemmatise_docs(cvs["text_clean"])
    cvs["tokens_skills"] = lemmatise_docs(cvs["sec_skills"])
    cvs["n_tokens"] = cvs["tokens"].str.len()
    cvs["is_target_family"] = cvs["category"].isin(JD_TO_CATEGORY.values())

    # ---------------- JDs ----------------
    jd_rows = []
    for name, cat in JD_TO_CATEGORY.items():
        text = open(os.path.join(DATA_RAW, "jds", name + ".txt"), encoding="utf-8").read()
        text = remove_pii(text, Counter())
        s = split_sections(text)
        jd_rows.append({"jd_id": name, "category": cat,
                        "text_clean": re.sub(r"\s+", " ", text).strip(),
                        "sec_skills": s["skills"], "sec_experience": s["experience"],
                        "sec_education": s["education"], "sec_other": s["other"]})
    jds = pd.DataFrame(jd_rows)
    jds["tokens"] = lemmatise_docs(jds["text_clean"])
    jds["tokens_skills"] = lemmatise_docs(jds["sec_skills"])
    jds["n_tokens"] = jds["tokens"].str.len()

    # ---------------- statistics for the report ----------------
    vocab = Counter(t for toks in cvs["tokens"] for t in toks)
    log += [
        "",
        f"Final CVs: {len(cvs)} in {cvs.category.nunique()} categories",
        f"CVs in the 8 target families: {cvs.is_target_family.sum()}",
        f"Tokens per CV (after cleaning): mean={cvs.n_tokens.mean():.0f}, "
        f"median={cvs.n_tokens.median():.0f}, min={cvs.n_tokens.min()}, max={cvs.n_tokens.max()}",
        f"Total tokens: {sum(vocab.values())}",
        f"Vocabulary size (unique lemmas): {len(vocab)}",
        f"Vocabulary size with frequency >= 2: {sum(1 for c in vocab.values() if c >= 2)}",
        "Section detection rate (non-empty): " + ", ".join(
            f"{s}={(cvs['sec_' + s].str.len() > 0).mean():.1%}"
            for s in ["skills", "experience", "education"]),
        "Top 20 lemmas: " + ", ".join(w for w, _ in vocab.most_common(20)),
        "",
        "JDs: " + ", ".join(f"{r.jd_id}={r.n_tokens} tokens (skills section: "
                            f"{len(r.tokens_skills)} tokens)" for r in jds.itertuples()),
        "",
        "CVs per category:",
        cvs.category.value_counts().to_string(),
    ]
    report = "\n".join(log)
    print(report)

    os.makedirs(DATA_PROC, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)
    cvs.to_pickle(os.path.join(DATA_PROC, "cvs.pkl"))
    jds.to_pickle(os.path.join(DATA_PROC, "jds.pkl"))
    with open(os.path.join(RESULTS, "corpus_stats.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    # quick visual check of one CV (anonymised)
    ex = cvs[cvs.category == "INFORMATION-TECHNOLOGY"].iloc[0] if (cvs.category == "INFORMATION-TECHNOLOGY").any() else cvs.iloc[0]
    print("\nExample IT CV - skills section:", ex.sec_skills[:300])
    print("Example IT CV - first 40 tokens:", ex.tokens[:40])
    print("\nSaved: data/processed/cvs.pkl, data/processed/jds.pkl, results/corpus_stats.txt")


if __name__ == "__main__":
    main()