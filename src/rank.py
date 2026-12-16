"""Step 12 (C8): end-to-end ranking for a NEW job description.

Usage:
    python src/rank.py --jd data/raw/jds/finance.txt --top 10
    python src/rank.py --jd my_new_jd.txt --top 20 --pool test
    python src/rank.py --select-scoring        (re-run the validation choice of the final score)

For every candidate CV it shows:
    semantic similarity (TF-IDF cosine, word2vec cosine), skill-match score + matched skills,
    classifier probability (MLP from C6), SVM decision value (C5), fused score (C4), FINAL score.

FINAL score: chosen ONCE on the VALIDATION split (never on test) among
    "fused"    = C4 fusion  alpha*semantic + (1-alpha)*skill
    "nn"       = MLP match probability
    "combined" = mean of the per-JD min-max normalised fused score and NN probability
The choice is stored in models/final_scoring.json.

Nothing is retrained here: all models are loaded from models/.
"""
import os, sys, json, pickle, argparse
from collections import Counter
import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_PROC, RESULTS, MODELS, set_seeds

set_seeds()


# ------------------------------------------------------------------ loading
def load_all():
    from nn import MLP
    # tfidf.pkl was pickled while represent.py ran as __main__, so pickle looks for
    # __main__.identity -> provide it (avoids retraining the vectoriser)
    import __main__
    from represent import identity
    __main__.identity = identity
    tfidf = pickle.load(open(os.path.join(MODELS, "tfidf.pkl"), "rb"))
    dv = pickle.load(open(os.path.join(DATA_PROC, "docvecs.pkl"), "rb"))
    wv = Word2Vec.load(os.path.join(MODELS, f"w2v_{dv['best_w2v']}.model")).wv
    ck = torch.load(os.path.join(MODELS, "mlp.pt"), weights_only=False)
    mlp = MLP(len(ck["mu"])); mlp.load_state_dict(ck["state_dict"]); mlp.eval()
    svm = np.load(os.path.join(MODELS, "svm_scratch.npz"))
    fusion = json.load(open(os.path.join(MODELS, "fusion_config.json")))
    thr_path = os.path.join(MODELS, "skill_thresholds.json")
    thr = json.load(open(thr_path)) if os.path.exists(thr_path) else {"t_lev": 0.7, "t_jac": 0.5}
    cvs = pd.read_pickle(os.path.join(DATA_PROC, "cvs_split.pkl"))
    cv_skills = pd.read_pickle(os.path.join(DATA_PROC, "extracted_skills.pkl"))["cv_skills"]
    assert dv["cv_ids"] == cvs["cv_id"].tolist()
    return dict(tfidf=tfidf, dv=dv, wv=wv, mlp=mlp, mlp_mu=ck["mu"], mlp_sd=ck["sd"], svm=svm,
                fusion=fusion, thr=thr, cvs=cvs, cv_skills=cv_skills)


def minmax(x):
    x = np.asarray(x, float); r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)


def fused_score(cos_tf, cos_w2v, skill, fusion):
    cfg = fusion["best_config"]
    a = fusion["alphas"].get(cfg, 1.0)
    t, w, s = minmax(cos_tf), minmax(cos_w2v), minmax(skill)
    return {"TF-IDF only": t, "word2vec only": w, "skill only": s,
            "TF-IDF + skill": a * t + (1 - a) * s, "word2vec + skill": a * w + (1 - a) * s,
            "TF-IDF + w2v + skill": a * (t + w) / 2 + (1 - a) * s}[cfg]


def nn_prob(M, X):
    with torch.no_grad():
        Xs = torch.tensor((X - M["mlp_mu"]) / M["mlp_sd"], dtype=torch.float32)
        return torch.sigmoid(M["mlp"](Xs)).numpy()


def final_score(kind, fused, prob):
    if kind == "fused":
        return fused
    if kind == "nn":
        return prob
    return 0.5 * minmax(fused) + 0.5 * minmax(prob)


# ------------------------------------------------------------------ choose the final score on VALIDATION
def select_scoring(M):
    from features import build_all
    from rank_eval import metrics_for_ranking
    data = build_all()
    jds = pd.read_pickle(os.path.join(DATA_PROC, "jds.pkl"))
    m = data["split"] == "val"
    X, y, meta = data["X"][m], data["y"][m], data["meta"][m].reset_index(drop=True)
    prob_all = nn_prob(M, X)
    out = {}
    for kind in ("fused", "nn", "combined"):
        aps, ndcg = [], []
        for jd_id in jds.jd_id:
            k = (meta.jd_id == jd_id).values
            Xj = X[k]
            fused = fused_score(Xj[:, -4], Xj[:, -3], Xj[:, -2], M["fusion"])
            sc = final_score(kind, fused, prob_all[k])
            rel = y[k][np.argsort(-sc, kind="stable")]
            r = metrics_for_ranking(rel, int(y[k].sum()))
            aps.append(r["AP"]); ndcg.append(r["NDCG@10"])
        out[kind] = {"val_MAP": float(np.mean(aps)), "val_NDCG@10": float(np.mean(ndcg))}
    best = max(out, key=lambda k: out[k]["val_MAP"])
    json.dump({"final_score": best, "validation": out}, open(os.path.join(MODELS, "final_scoring.json"), "w"), indent=2)
    print("Validation comparison of final-score options:")
    for k, v in out.items():
        print(f"  {k:9s} MAP={v['val_MAP']:.3f}  NDCG@10={v['val_NDCG@10']:.3f}")
    print(f"-> final score = '{best}' (saved to models/final_scoring.json)")
    return best


# ------------------------------------------------------------------ rank a new JD
def rank_jd(jd_text, M, top=10, pool="all"):
    from prep import remove_pii, split_sections, lemmatise_docs
    from represent import doc_vectors
    from skills import extract_skills
    from features import pair_features

    text = remove_pii(jd_text, Counter())
    sec = split_sections(text)
    tokens = lemmatise_docs([text])[0]
    if not tokens:
        raise ValueError("The JD contains no usable words after preprocessing.")

    tfidf = M["tfidf"]
    idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))
    weights = idf if M["dv"]["best_pooling"] == "tfidf-weighted" else None
    jd_w2v, jd_oov, _ = doc_vectors([tokens], M["wv"], weights)
    jd_tf = tfidf.transform([tokens])

    t = M["thr"]
    jd_sk = extract_skills(sec["skills"], t["t_lev"], t["t_jac"])
    if len(jd_sk) < 3:
        jd_sk = extract_skills(text, t["t_lev"], t["t_jac"])

    cvs = M["cvs"]
    idx = np.arange(len(cvs)) if pool == "all" else np.where(cvs.split.values == pool)[0]
    cv_ids = cvs.cv_id.values[idx]
    matched = [sorted(jd_sk & M["cv_skills"][c]) for c in cv_ids]
    n_match = np.array([len(m) for m in matched])
    skill = n_match / max(len(jd_sk), 1)

    X = pair_features(jd_w2v[0], M["dv"]["cv_w2v"][idx], jd_tf, M["dv"]["cv_tfidf"][idx], skill, n_match)
    cos_tf, cos_w2v = X[:, -4], X[:, -3]
    fused = fused_score(cos_tf, cos_w2v, skill, M["fusion"])
    prob = nn_prob(M, X)
    svm = M["svm"]
    svm_dec = ((X - svm["mu"]) / svm["sd"]) @ svm["w"] + float(svm["b"])

    fs_path = os.path.join(MODELS, "final_scoring.json")
    kind = json.load(open(fs_path))["final_score"] if os.path.exists(fs_path) else select_scoring(M)
    final = final_score(kind, fused, prob)

    res = pd.DataFrame({"cv_id": cv_ids, "category": cvs.category.values[idx],
                        "tfidf_cos": cos_tf, "w2v_cos": cos_w2v, "skill_score": skill,
                        "n_matched": n_match, "nn_prob": prob, "svm_decision": svm_dec,
                        "fused": fused, "final_score": final,
                        "matched_skills": [", ".join(m) for m in matched]})
    res = res.sort_values("final_score", ascending=False).reset_index(drop=True)
    res.insert(0, "rank", np.arange(1, len(res) + 1))
    info = dict(n_tokens=len(tokens), jd_oov=jd_oov, jd_skills=sorted(jd_sk), final_kind=kind, pool=pool,
                n_candidates=len(res))
    return res.head(top), res, info


def main():
    ap = argparse.ArgumentParser(description="Rank candidate CVs for a job description.")
    ap.add_argument("--jd", help="path to a .txt file with the job description")
    ap.add_argument("--top", type=int, default=10, help="number of candidates to show")
    ap.add_argument("--pool", default="all", choices=["all", "train", "val", "test"],
                    help="which CVs to rank (default: all 2,481)")
    ap.add_argument("--select-scoring", action="store_true",
                    help="re-select the final score on the validation split")
    a = ap.parse_args()

    M = load_all()
    if a.select_scoring:
        select_scoring(M)
        if not a.jd:
            return
    if not a.jd:
        ap.error("--jd is required")
    jd_text = open(a.jd, encoding="utf-8").read()
    top, full, info = rank_jd(jd_text, M, a.top, a.pool)

    print(f"\nJD: {a.jd}  ({info['n_tokens']} tokens after preprocessing, word2vec OOV {info['jd_oov']:.1%})")
    print(f"Skills required by the JD ({len(info['jd_skills'])}): {', '.join(info['jd_skills'])}")
    print(f"Candidates ranked: {info['n_candidates']} (pool = {info['pool']}) | "
          f"final score = '{info['final_kind']}' (chosen on validation)\n")
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60)
    show = top[["rank", "cv_id", "category", "tfidf_cos", "w2v_cos", "skill_score", "nn_prob",
                "final_score", "matched_skills"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    name = os.path.splitext(os.path.basename(a.jd))[0]
    out = os.path.join(RESULTS, f"ranking_{name}.csv")
    full.to_csv(out, index=False)
    print(f"\nFull ranking saved to {out}")
    print("Note: 'category' is shown only for inspection; it is NOT used to compute any score.")


if __name__ == "__main__":
    main()