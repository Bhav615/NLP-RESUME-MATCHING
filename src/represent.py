"""Step 6 (C2): TF-IDF baseline vs word2vec (CBOW / skip-gram, 2 dims x 2 windows),
mean pooling vs TF-IDF-weighted mean pooling, OOV handling, nearest-neighbour checks,
and a downstream comparison (ranking MAP / NDCG@10 on the VALIDATION split).

Everything is fitted on TRAINING CVs only (no information from val/test CVs).

Output:
    models/tfidf.pkl, models/w2v_<config>.model
    data/processed/docvecs.pkl              vectors of all CVs + JDs for later steps
    results/c2_comparison.csv               downstream comparison table
    results/c2_nearest_neighbours.txt       sanity checks
    results/c2_oov.txt                      OOV statistics
"""
import os, sys, time, pickle
from collections import Counter
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_PROC, RESULTS, MODELS, SEED, set_seeds

set_seeds()
for d in (RESULTS, MODELS):
    os.makedirs(d, exist_ok=True)

# ------------------------------------------------------------------
# Hyper-parameter grid (brief: CBOW + skip-gram, >=2 dims, >=2 windows)
# ------------------------------------------------------------------
GRID = [dict(sg=sg, vector_size=dim, window=win)
        for sg in (0, 1) for dim in (100, 300) for win in (3, 8)]
W2V_FIXED = dict(min_count=2,      # ignore words seen once (mostly typos) -> they become OOV
                 epochs=10,        # small corpus (~1M tokens) needs several passes
                 negative=10,      # negative sampling
                 sample=1e-4,      # down-sample very frequent words
                 workers=1,        # workers=1 + seed + PYTHONHASHSEED = reproducible
                 seed=SEED)

PROBE_WORDS = ["python", "sql", "java", "javascript", "excel", "payroll",
               "nurse", "accounting", "photoshop", "teacher", "negotiation", "autocad"]


def identity(x):
    return x


# ------------------------------------------------------------------
# Evaluation helper: rank val CVs for each JD, compute MAP and NDCG@10
# ------------------------------------------------------------------
def ranking_metrics(jd_vecs, cv_vecs, jds, cvs_eval, k=10):
    jd_vecs = normalize(jd_vecs); cv_vecs = normalize(cv_vecs)
    sims = jd_vecs @ cv_vecs.T                        # cosine similarity
    aps, ndcgs = [], []
    for j, jd_cat in enumerate(jds["category"]):
        order = np.argsort(-np.asarray(sims[j]).ravel())
        rel = (cvs_eval["category"].values[order] == jd_cat).astype(int)
        hits = np.cumsum(rel)
        aps.append((hits / np.arange(1, len(rel) + 1) * rel).sum() / max(rel.sum(), 1))
        dcg = (rel[:k] / np.log2(np.arange(2, k + 2))).sum()
        ideal = (np.sort(rel)[::-1][:k] / np.log2(np.arange(2, k + 2))).sum()
        ndcgs.append(dcg / ideal if ideal > 0 else 0.0)
    return float(np.mean(aps)), float(np.mean(ndcgs))


# ------------------------------------------------------------------
# Document vectors from word vectors (with explicit OOV handling)
# ------------------------------------------------------------------
def doc_vectors(token_lists, wv, idf=None):
    """Mean pooling (idf=None) or TF-IDF-weighted mean pooling.
    OOV strategy: words not in the word2vec vocabulary are SKIPPED and counted.
    A document with no known word gets a zero vector."""
    dim = wv.vector_size
    out = np.zeros((len(token_lists), dim), dtype=np.float32)
    n_tok = n_oov = n_empty = 0
    for i, toks in enumerate(token_lists):
        counts = Counter(toks)
        vecs, weights = [], []
        for w, c in counts.items():
            n_tok += c
            if w not in wv.key_to_index:
                n_oov += c
                continue
            vecs.append(wv[w])
            weights.append(c if idf is None else c * idf.get(w, max(idf.values())))
        if vecs:
            out[i] = np.average(np.vstack(vecs), axis=0, weights=weights)
        else:
            n_empty += 1
    return out, n_oov / max(n_tok, 1), n_empty


def main():
    cvs = pd.read_pickle(os.path.join(DATA_PROC, "cvs_split.pkl"))
    jds = pd.read_pickle(os.path.join(DATA_PROC, "jds.pkl"))
    train = cvs[cvs.split == "train"]
    val = cvs[cvs.split == "val"]
    rows, nn_lines, oov_lines = [], [], []

    # ---------------- TF-IDF baseline ----------------
    tfidf = TfidfVectorizer(analyzer=identity, min_df=2, max_df=0.9, sublinear_tf=True)
    tfidf.fit(train["tokens"])
    idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))
    X_val = tfidf.transform(val["tokens"]); X_jd = tfidf.transform(jds["tokens"])
    m, n = ranking_metrics(X_jd.toarray(), X_val.toarray(), jds, val)
    rows.append(dict(representation="TF-IDF", model="-", pooling="-",
                     dim=len(idf), MAP=m, NDCG10=n, train_sec=0.0))
    jd_oov_tfidf = 1 - sum(t in idf for toks in jds.tokens for t in toks) / sum(jds.n_tokens)
    oov_lines.append(f"TF-IDF vocabulary: {len(idf)} terms (min_df=2, max_df=0.9). "
                     f"JD tokens not in TF-IDF vocabulary: {jd_oov_tfidf:.2%}")
    print(f"TF-IDF: vocab={len(idf)}  val MAP={m:.3f}  NDCG@10={n:.3f}")
    pickle.dump(tfidf, open(os.path.join(MODELS, "tfidf.pkl"), "wb"))

    # ---------------- word2vec grid ----------------
    sentences = list(train["tokens"])
    best = None
    for cfg in GRID:
        name = f"{'skipgram' if cfg['sg'] else 'cbow'}_d{cfg['vector_size']}_w{cfg['window']}"
        t0 = time.time()
        model = Word2Vec(sentences=sentences, **cfg, **W2V_FIXED)
        secs = time.time() - t0
        model.save(os.path.join(MODELS, f"w2v_{name}.model"))
        wv = model.wv

        for pooling, weights in (("mean", None), ("tfidf-weighted", idf)):
            V_val, oov_val, _ = doc_vectors(val["tokens"], wv, weights)
            V_jd, oov_jd, _ = doc_vectors(jds["tokens"], wv, weights)
            m, n = ranking_metrics(V_jd, V_val, jds, val)
            rows.append(dict(representation="word2vec", model=name, pooling=pooling,
                             dim=cfg["vector_size"], MAP=m, NDCG10=n, train_sec=round(secs, 1)))
            print(f"{name:20s} {pooling:15s} val MAP={m:.3f}  NDCG@10={n:.3f}  ({secs:.0f}s)")
            if best is None or m > best[0]:
                best = (m, name, pooling)
        oov_lines.append(f"{name}: vocab={len(wv)}  OOV rate val CVs={oov_val:.2%}  JDs={oov_jd:.2%}")

        nn_lines.append(f"\n=== {name} ===")
        for w in PROBE_WORDS:
            if w in wv.key_to_index:
                nn = ", ".join(f"{x}({s:.2f})" for x, s in wv.most_similar(w, topn=6))
                nn_lines.append(f"{w:12s} -> {nn}")
            else:
                nn_lines.append(f"{w:12s} -> OOV (not in vocabulary)")

    # ---------------- save results ----------------
    table = pd.DataFrame(rows).sort_values("MAP", ascending=False)
    table.to_csv(os.path.join(RESULTS, "c2_comparison.csv"), index=False)
    open(os.path.join(RESULTS, "c2_nearest_neighbours.txt"), "w", encoding="utf-8").write("\n".join(nn_lines))
    open(os.path.join(RESULTS, "c2_oov.txt"), "w", encoding="utf-8").write("\n".join(oov_lines))

    # ---------------- document vectors of the best config for later steps ----------------
    _, best_name, best_pool = best
    wv = Word2Vec.load(os.path.join(MODELS, f"w2v_{best_name}.model")).wv
    weights = idf if best_pool == "tfidf-weighted" else None
    docvecs = {
        "best_w2v": best_name, "best_pooling": best_pool,
        "cv_ids": cvs["cv_id"].tolist(), "jd_ids": jds["jd_id"].tolist(),
        "cv_tfidf": tfidf.transform(cvs["tokens"]), "jd_tfidf": tfidf.transform(jds["tokens"]),
        "cv_w2v": doc_vectors(cvs["tokens"], wv, weights)[0],
        "jd_w2v": doc_vectors(jds["tokens"], wv, weights)[0],
    }
    pickle.dump(docvecs, open(os.path.join(DATA_PROC, "docvecs.pkl"), "wb"))

    print("\n================ C2 downstream comparison (validation split) ================")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nOOV statistics:\n" + "\n".join(oov_lines))
    print(f"\nBest word2vec configuration: {best_name} + {best_pool} pooling (val MAP={best[0]:.3f})")
    print("\nNearest neighbours (best model):")
    start = nn_lines.index(f"\n=== {best_name} ===")
    print("\n".join(nn_lines[start:start + 1 + len(PROBE_WORDS)]))
    print("\nSaved: models/, data/processed/docvecs.pkl, results/c2_*.csv/txt")


if __name__ == "__main__":
    main()