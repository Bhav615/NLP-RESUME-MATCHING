"""Feature vectors for (JD, CV) pairs, shared by the SVM (C5), the NN (C6) and rank.py (C8).

Feature vector of a pair (dimension = w2v_dim + 4):
    jd_w2v * cv_w2v (element-wise product)  -> which semantic dimensions JD and CV share
    cos_tfidf                                -> lexical overlap
    cos_w2v                                  -> overall semantic similarity
    skill_score                              -> share of JD skills found in the CV (C3)
    n_matched / 10                           -> absolute number of matched skills
"""
import os, sys, pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_PROC

SCALAR_NAMES = ["cos_tfidf", "cos_w2v", "skill_score", "n_matched_div10"]


def pair_features(jd_w2v, cv_w2v, jd_tfidf, cv_tfidf, skill_score, n_matched):
    """jd_* : vectors of ONE JD (1 x d); cv_* : matrices of n CVs; skill arrays length n."""
    jw = normalize(np.atleast_2d(jd_w2v)); cw = normalize(cv_w2v)
    cos_w2v = (cw @ jw.T).ravel()
    cos_tf = np.asarray((normalize(cv_tfidf) @ normalize(jd_tfidf).T).todense()).ravel()
    prod = cw * jw                                     # element-wise, n x d
    scal = np.column_stack([cos_tf, cos_w2v, np.asarray(skill_score, float),
                            np.asarray(n_matched, float) / 10.0])
    return np.hstack([prod, scal]).astype(np.float32)


def build_all():
    """Features + labels for every pair in pairs.pkl (also saved to data/processed/features.pkl)."""
    cache = os.path.join(DATA_PROC, "features.pkl")   # always rebuilt (a few seconds) -> never stale
    cvs = pd.read_pickle(os.path.join(DATA_PROC, "cvs_split.pkl"))
    jds = pd.read_pickle(os.path.join(DATA_PROC, "jds.pkl"))
    pairs = pd.read_pickle(os.path.join(DATA_PROC, "pairs.pkl"))
    dv = pickle.load(open(os.path.join(DATA_PROC, "docvecs.pkl"), "rb"))
    sk = pd.read_pickle(os.path.join(DATA_PROC, "skill_scores.pkl"))
    cv_pos = {c: i for i, c in enumerate(dv["cv_ids"])}

    blocks, meta = [], []
    for j, jd_id in enumerate(dv["jd_ids"]):
        s = sk[sk.jd_id == jd_id].set_index("cv_id").loc[dv["cv_ids"]]
        X = pair_features(dv["jd_w2v"][j], dv["cv_w2v"], dv["jd_tfidf"][j], dv["cv_tfidf"],
                          s["skill_score"].values, s["n_matched"].values)
        blocks.append(X)
        meta.append(pd.DataFrame({"jd_id": jd_id, "cv_id": dv["cv_ids"]}))
    X = np.vstack(blocks)
    meta = pd.concat(meta, ignore_index=True).merge(
        pairs[["jd_id", "cv_id", "label", "split"]], on=["jd_id", "cv_id"], how="left")
    data = {"X": X, "y": meta["label"].values.astype(int), "split": meta["split"].values,
            "meta": meta[["jd_id", "cv_id"]],
            "feature_names": [f"w2v_prod_{i}" for i in range(X.shape[1] - 4)] + SCALAR_NAMES}
    pickle.dump(data, open(cache, "wb"))
    return data


def get_split(data, split):
    m = data["split"] == split
    return data["X"][m], data["y"][m]