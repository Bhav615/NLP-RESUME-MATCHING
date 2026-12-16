"""Step 8 (C4): rank CVs against each JD, fuse semantic + skill scores, evaluate.

Configurations compared (all on the TEST split):
    1. TF-IDF only                    cosine(JD, CV) over TF-IDF vectors
    2. word2vec only                  cosine over the best word2vec doc vectors (from C2)
    3. skill only                     C3 skill-match score
    4. TF-IDF + skill   (fused)
    5. word2vec + skill (fused)
    6. TF-IDF + word2vec + skill (fused)

Fusion rule:  final = alpha * semantic + (1 - alpha) * skill
    - every score is min-max normalised PER JD first (cosine of TF-IDF ~0-0.3,
      cosine of word2vec ~0.5-0.95, skill score 0-1 -> not comparable otherwise)
    - for config 6, semantic = mean of normalised TF-IDF and word2vec scores
    - alpha is chosen on the VALIDATION split (grid 0.0 ... 1.0) by MAP

Metrics: Precision@k, Recall@k (k=5,10), MAP, NDCG@10, MRR   (relevant = same job family)
Error analysis: top-10 of the fused ranking for two JDs, component blamed for each bad result.

Output:
    results/c4_ranking_metrics.csv, results/c4_per_jd.csv, results/c4_alpha_tuning.csv
    results/c4_error_analysis.csv, results/c4_error_analysis.txt
    figures/c4_metrics.png, figures/c4_alpha.png
    models/fusion_config.json
"""
import os, sys, json, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import normalize

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_PROC, RESULTS, FIGURES, MODELS, set_seeds

set_seeds()
for d in (RESULTS, FIGURES, MODELS):
    os.makedirs(d, exist_ok=True)

ERROR_ANALYSIS_JDS = ["finance", "designer", "sales"]   # related categories + worst JD (sales)
RELATED = {  # categories that a recruiter might ALSO accept (used to flag label noise)
    "finance": {"ACCOUNTANT", "BANKING", "CONSULTANT"},
    "designer": {"ARTS", "DIGITAL-MEDIA", "APPAREL"},
    "it_data_engineer": {"ENGINEERING", "CONSULTANT"},
    "engineering": {"CONSTRUCTION", "AUTOMOBILE", "AVIATION"},
    "sales": {"BUSINESS-DEVELOPMENT", "PUBLIC-RELATIONS"},
    "hr": {"CONSULTANT", "PUBLIC-RELATIONS"},
    "healthcare": {"FITNESS"}, "teacher": {"ARTS"},
}


# ------------------------------------------------------------------
# metrics
# ------------------------------------------------------------------
def metrics_for_ranking(rel_sorted, n_rel, ks=(5, 10)):
    rel = np.asarray(rel_sorted)
    out = {}
    for k in ks:
        out[f"P@{k}"] = rel[:k].mean()
        out[f"R@{k}"] = rel[:k].sum() / n_rel if n_rel else 0.0
    hits = np.cumsum(rel)
    out["AP"] = (hits / np.arange(1, len(rel) + 1) * rel).sum() / n_rel if n_rel else 0.0
    disc = 1 / np.log2(np.arange(2, 12))
    ideal = (np.ones(min(n_rel, 10)) * disc[:min(n_rel, 10)]).sum()
    out["NDCG@10"] = (rel[:10] * disc).sum() / ideal if ideal else 0.0
    first = np.argmax(rel) if rel.any() else None
    out["RR"] = 1 / (first + 1) if first is not None else 0.0
    return out


def minmax(x):
    x = np.asarray(x, float)
    rng = x.max() - x.min()
    return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)


# ------------------------------------------------------------------
# component scores for one split
# ------------------------------------------------------------------
def component_scores(split, cvs, jds, dv, skill):
    idx = np.where(cvs["split"].values == split)[0]
    sub = cvs.iloc[idx].reset_index(drop=True)
    tf = (normalize(dv["jd_tfidf"]) @ normalize(dv["cv_tfidf"][idx]).T).toarray()
    w2 = normalize(dv["jd_w2v"]) @ normalize(dv["cv_w2v"][idx]).T
    sk = (skill.pivot(index="jd_id", columns="cv_id", values="skill_score")
          .loc[jds["jd_id"], sub["cv_id"]].values)
    return sub, {"tfidf": tf, "w2v": w2, "skill": sk}


def fused(comp, j, config, alpha):
    t, w, s = (minmax(comp[c][j]) for c in ("tfidf", "w2v", "skill"))
    if config == "TF-IDF only":        return t
    if config == "word2vec only":      return w
    if config == "skill only":         return s
    if config == "TF-IDF + skill":     return alpha * t + (1 - alpha) * s
    if config == "word2vec + skill":   return alpha * w + (1 - alpha) * s
    if config == "TF-IDF + w2v + skill":
        return alpha * (t + w) / 2 + (1 - alpha) * s
    raise ValueError(config)


def evaluate(sub, comp, jds, config, alpha):
    rows = []
    for j, (jd_id, jd_cat) in enumerate(zip(jds["jd_id"], jds["category"])):
        score = fused(comp, j, config, alpha)
        order = np.argsort(-score, kind="stable")
        rel = (sub["category"].values[order] == jd_cat).astype(int)
        m = metrics_for_ranking(rel, int((sub["category"] == jd_cat).sum()))
        rows.append({"jd_id": jd_id, **m})
    return pd.DataFrame(rows)


CONFIGS = ["TF-IDF only", "word2vec only", "skill only",
           "TF-IDF + skill", "word2vec + skill", "TF-IDF + w2v + skill"]
FUSED = CONFIGS[3:]


def main():
    cvs = pd.read_pickle(os.path.join(DATA_PROC, "cvs_split.pkl"))
    jds = pd.read_pickle(os.path.join(DATA_PROC, "jds.pkl"))
    dv = pickle.load(open(os.path.join(DATA_PROC, "docvecs.pkl"), "rb"))
    skill = pd.read_pickle(os.path.join(DATA_PROC, "skill_scores.pkl"))
    assert dv["cv_ids"] == cvs["cv_id"].tolist(), "docvecs order differs from cvs - rerun represent.py"

    # ---------------- 1. tune alpha on VALIDATION ----------------
    vsub, vcomp = component_scores("val", cvs, jds, dv, skill)
    alphas = np.round(np.arange(0, 1.01, 0.1), 1)
    tune_rows, best_alpha = [], {}
    for cfg in FUSED:
        for a in alphas:
            tune_rows.append(dict(config=cfg, alpha=a, val_MAP=evaluate(vsub, vcomp, jds, cfg, a)["AP"].mean()))
        t = pd.DataFrame([r for r in tune_rows if r["config"] == cfg])
        best_alpha[cfg] = float(t.loc[t.val_MAP.idxmax(), "alpha"])
    tune = pd.DataFrame(tune_rows)
    tune.to_csv(os.path.join(RESULTS, "c4_alpha_tuning.csv"), index=False)

    plt.figure(figsize=(6, 4))
    for cfg in FUSED:
        t = tune[tune.config == cfg]
        plt.plot(t.alpha, t.val_MAP, "o-", label=f"{cfg} (best α={best_alpha[cfg]})")
    plt.xlabel("α  (0 = skill score only, 1 = semantic score only)")
    plt.ylabel("MAP (validation)"); plt.title("Fusion weight tuning"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "c4_alpha.png"), dpi=130); plt.close()

    # ---------------- 2. evaluate all configs on TEST ----------------
    tsub, tcomp = component_scores("test", cvs, jds, dv, skill)
    summary, per_jd = [], []
    for cfg in CONFIGS:
        a = best_alpha.get(cfg, np.nan)
        r = evaluate(tsub, tcomp, jds, cfg, a)
        r.insert(0, "config", cfg); per_jd.append(r)
        m = r.drop(columns=["config", "jd_id"]).mean()
        summary.append({"config": cfg, "alpha": a,
                        "P@5": m["P@5"], "P@10": m["P@10"], "R@5": m["R@5"], "R@10": m["R@10"],
                        "MAP": m["AP"], "NDCG@10": m["NDCG@10"], "MRR": m["RR"]})
    summary = pd.DataFrame(summary)
    per_jd = pd.concat(per_jd)
    summary.to_csv(os.path.join(RESULTS, "c4_ranking_metrics.csv"), index=False)
    per_jd.to_csv(os.path.join(RESULTS, "c4_per_jd.csv"), index=False)

    best_cfg = summary.loc[summary.MAP.idxmax(), "config"]
    json.dump({"best_config": best_cfg, "alphas": best_alpha,
               "normalisation": "min-max per JD"},
              open(os.path.join(MODELS, "fusion_config.json"), "w"), indent=2)

    ax = summary.set_index("config")[["P@10", "R@10", "MAP", "NDCG@10", "MRR"]].plot.bar(figsize=(9, 4.5))
    ax.set_ylabel("score (test split)"); ax.set_title("Ranking configurations (test split, mean over 8 JDs)")
    plt.xticks(rotation=20, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, "c4_metrics.png"), dpi=130); plt.close()

    # ---------------- 3. error analysis: top-10 for two JDs ----------------
    ea_cfg = "TF-IDF + w2v + skill"
    a = best_alpha[ea_cfg]
    sk_lookup = skill.set_index(["jd_id", "cv_id"])["matched_skills"]
    ea_rows, txt = [], [f"Error analysis: top-10 of '{ea_cfg}' (alpha={a}) on the TEST split\n"]
    for jd_id in ERROR_ANALYSIS_JDS:
        j = jds.index[jds.jd_id == jd_id][0]
        jd_cat = jds.loc[j, "category"]
        score = fused(tcomp, j, ea_cfg, a)
        order = np.argsort(-score, kind="stable")
        comp_rank = {c: pd.Series(-tcomp[c][j]).rank(method="min").values for c in ("tfidf", "w2v", "skill")}
        txt.append(f"=== JD: {jd_id} (relevant category = {jd_cat}) ===")
        for rank, i in enumerate(order[:10], 1):
            cv = tsub.iloc[i]
            relevant = cv.category == jd_cat
            ranks = {c: int(comp_rank[c][i]) for c in comp_rank}
            if relevant:
                cause = "-"
            else:
                main = min(ranks, key=ranks.get)
                cause = {"tfidf": "TF-IDF (shared generic/domain words)",
                         "w2v": "word2vec (topically similar vocabulary)",
                         "skill": "skill matcher (overlapping / ambiguous skills)"}[main]
                if cv.category in RELATED.get(jd_id, set()):
                    cause += " + LABEL NOISE: related category, plausibly a good candidate"
            matched = sk_lookup.get((jd_id, cv.cv_id), [])
            ea_rows.append(dict(jd_id=jd_id, rank=rank, cv_id=cv.cv_id, cv_category=cv.category,
                                relevant=int(relevant), fused=round(score[i], 3),
                                tfidf=round(tcomp["tfidf"][j][i], 3), w2v=round(tcomp["w2v"][j][i], 3),
                                skill=round(tcomp["skill"][j][i], 3),
                                rank_tfidf=ranks["tfidf"], rank_w2v=ranks["w2v"], rank_skill=ranks["skill"],
                                matched_skills=", ".join(matched), blamed_component=cause,
                                cv_snippet=cv.sec_skills[:150]))
            txt.append(f"{rank:2d}. {'OK ' if relevant else 'BAD'} [{cv.category}] cv={cv.cv_id} "
                       f"fused={score[i]:.2f} (tfidf rank {ranks['tfidf']}, w2v rank {ranks['w2v']}, "
                       f"skill rank {ranks['skill']}) skills: {', '.join(matched)[:80]}")
            if not relevant:
                txt.append(f"      -> caused by: {cause}")
        txt.append("")
    pd.DataFrame(ea_rows).to_csv(os.path.join(RESULTS, "c4_error_analysis.csv"), index=False)
    open(os.path.join(RESULTS, "c4_error_analysis.txt"), "w", encoding="utf-8").write("\n".join(txt))

    # ---------------- print ----------------
    print("Alpha chosen on validation (MAP):", best_alpha)
    print("\n================ C4 ranking results (TEST split, mean over 8 JDs) ================")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nBest configuration: {best_cfg}")
    print("\nMAP per JD (test):")
    print(per_jd.pivot(index="jd_id", columns="config", values="AP")[CONFIGS]
          .to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n" + "\n".join(txt))
    print("Saved: results/c4_*.csv/txt, figures/c4_metrics.png, figures/c4_alpha.png")


if __name__ == "__main__":
    main()