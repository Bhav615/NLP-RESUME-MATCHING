"""Step 11b (C7): sentiment classification of candidate feedback.

2 x 2 comparison:  {SVM from scratch (C5), MLP (C6)} x {TF-IDF, word2vec mean}
    - TF-IDF: unigrams + bigrams (bigrams keep "not helpful", "never got"), fitted on TRAIN only
    - word2vec: the best CV-trained model from C2 (domain transfer!), mean pooling, OOV skipped
Preprocessing for sentiment differs from C1 on purpose: NO stop-word removal, because the
NLTK/spaCy stop lists contain "not", "no", "never" -> negation would be deleted.
Two evaluation settings: (1) random stratified 70/15/15 split (seen phrasings);
(2) test = phrase pool B (phrasings never seen in training), train/val = pool A.; hyper-parameters chosen on validation (macro-F1).
Analysis per phenomenon: accuracy on negated texts and on mixed texts.

Output: results/c7_results.csv, results/c7_by_phenomenon.csv, results/c7_errors.csv,
        figures/c7_confusion.png
"""
import os, re, sys, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_RAW, DATA_PROC, RESULTS, FIGURES, MODELS, SEED, set_seeds
from svm import LinearSVMScratch
from nn import train_mlp, nn_scores

set_seeds()


def tokenize(t):
    t = t.lower().replace("n't", " not")
    return re.findall(r"[a-z]+", t)


def w2v_features(token_lists, wv):
    X = np.zeros((len(token_lists), wv.vector_size), np.float32)
    n_tok = n_oov = 0
    for i, toks in enumerate(token_lists):
        known = [wv[t] for t in toks if t in wv.key_to_index]
        n_tok += len(toks); n_oov += len(toks) - len(known)
        if known:
            X[i] = np.mean(known, axis=0)
    return X, n_oov / max(n_tok, 1)


def main():
    df = pd.read_csv(os.path.join(DATA_RAW, "candidate_feedback.csv"))
    df["tokens"] = df.text.map(tokenize)
    print(f"Sentiment data: {len(df)} texts, positive share={df.label.mean():.0%}, "
          f"negation={df.has_negation.sum()}, mixed={df.is_mixed.sum()}")
    # Setting 1 "seen phrasing": random stratified 70/15/15 split over all texts
    tr1, rest = train_test_split(df, test_size=0.30, stratify=df.label, random_state=SEED)
    va1, te1 = train_test_split(rest, test_size=0.50, stratify=rest.label, random_state=SEED)
    # Setting 2 "unseen phrasing": TEST = phrase pool B (never seen in training); train/val = pool A
    A = df[df.phrase_pool == "A"]
    tr2, va2 = train_test_split(A, test_size=0.18, stratify=A.label, random_state=SEED)
    te2 = df[df.phrase_pool == "B"]

    best_name = pickle.load(open(os.path.join(DATA_PROC, "docvecs.pkl"), "rb"))["best_w2v"]
    wv = Word2Vec.load(os.path.join(MODELS, f"w2v_{best_name}.model")).wv
    _, oov = w2v_features(df.tokens, wv)
    neg_words = ["not", "never", "no", "nobody", "rude", "chaotic", "unprofessional", "disappointment"]
    print(f"word2vec model {best_name}: OOV rate on feedback texts = {oov:.1%}; "
          f"sentiment/negation words missing from the CV vocabulary: "
          f"{[w for w in neg_words if w not in wv.key_to_index]}")

    all_res, all_ph = [], []
    for setting, (tr, va, te) in {"seen phrasing (random split)": (tr1, va1, te1),
                                  "unseen phrasing (pool B test)": (tr2, va2, te2)}.items():
        res, ph, preds, te_used = run(setting, tr, va, te, wv, best_name)
        all_res.append(res); all_ph.append(ph)
        if setting.startswith("unseen"):
            last = (preds, te_used)
    res = pd.concat(all_res); ph = pd.concat(all_ph)
    res.to_csv(os.path.join(RESULTS, "c7_results.csv"), index=False)
    ph.to_csv(os.path.join(RESULTS, "c7_by_phenomenon.csv"), index=False)

    preds, te = last
    yte = te.label.values
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, ((clf, rep), p) in zip(axes, preds.items()):
        cm = confusion_matrix(yte, p, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center", fontsize=12)
        ax.set_xticks([0, 1], ["neg", "pos"]); ax.set_yticks([0, 1], ["neg", "pos"])
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{clf}\n{rep[:22]} (unseen)", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "c7_confusion.png"), dpi=130); plt.close()

    best_key = max(preds, key=lambda k: f1_score(yte, preds[k], average="macro"))
    err = te.assign(pred=preds[best_key])
    err = err[err.pred != err.label][["text", "label", "pred", "has_negation", "is_mixed"]]
    err.to_csv(os.path.join(RESULTS, "c7_errors.csv"), index=False)

    print("\n================ C7 results (TEST) ================")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nAccuracy by phenomenon (TEST):")
    print(ph.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nErrors of the best model on UNSEEN phrasing ({best_key[0]} + {best_key[1]}): {len(err)}")
    for r in err.head(10).itertuples():
        print(f"  true={'POS' if r.label else 'NEG'} pred={'POS' if r.pred else 'NEG'}"
              f"{' [negation]' if r.has_negation else ''}{' [mixed]' if r.is_mixed else ''}: {r.text}")
    print("\nSaved: results/c7_*.csv, figures/c7_confusion.png")


def run(setting, tr, va, te, wv, best_name):
    print(f"\n--- {setting}: train={len(tr)} val={len(va)} test={len(te)} ---")
    tfidf = TfidfVectorizer(analyzer=lambda x: x + [a + "_" + b for a, b in zip(x, x[1:])],
                            min_df=2, sublinear_tf=True)
    T_tr = tfidf.fit_transform(tr.tokens).toarray()
    T_va, T_te = tfidf.transform(va.tokens).toarray(), tfidf.transform(te.tokens).toarray()
    W_tr, _ = w2v_features(tr.tokens, wv); W_va, _ = w2v_features(va.tokens, wv)
    W_te, _ = w2v_features(te.tokens, wv)
    mu, sd = W_tr.mean(0), W_tr.std(0) + 1e-8            # standardise (C6 showed why)
    W_tr, W_va, W_te = (W_tr - mu) / sd, (W_va - mu) / sd, (W_te - mu) / sd
    reps = {"TF-IDF (1-2 grams)": (T_tr, T_va, T_te), f"word2vec mean ({best_name})": (W_tr, W_va, W_te)}
    ytr, yva, yte = tr.label.values, va.label.values, te.label.values

    rows, preds = [], {}
    for rep, (Xtr, Xva, Xte) in reps.items():
        best = None
        for eta in (0.1, 0.01):
            for lam in (0.0, 1e-3, 1e-2):
                m = LinearSVMScratch(lam=lam, eta=eta, epochs=60, batch_size=32).fit(Xtr, ytr)
                f = f1_score(yva, m.predict(Xva), average="macro")
                if best is None or f > best[0]:
                    best = (f, eta, lam, m)
        f_val, eta, lam, svm = best
        p = svm.predict(Xte)
        rows.append(dict(setting=setting, classifier="SVM (scratch)", representation=rep,
                         params=f"eta={eta}, lambda={lam}", val_macroF1=f_val,
                         test_accuracy=accuracy_score(yte, p), test_macroF1=f1_score(yte, p, average="macro")))
        preds[("SVM", rep)] = p
        mlp, _ = train_mlp(Xtr, ytr, Xva, yva, epochs=80, batch=32, patience=10)
        p = (nn_scores(mlp, Xte) >= 0.5).astype(int)
        pv = (nn_scores(mlp, Xva) >= 0.5).astype(int)
        rows.append(dict(setting=setting, classifier="NN (MLP)", representation=rep,
                         params=f"best epoch {mlp.best_epoch}", val_macroF1=f1_score(yva, pv, average="macro"),
                         test_accuracy=accuracy_score(yte, p), test_macroF1=f1_score(yte, p, average="macro")))
        preds[("NN", rep)] = p

    ph = []
    masks = {"plain": (te.has_negation == 0) & (te.is_mixed == 0), "negation": te.has_negation == 1,
             "mixed": te.is_mixed == 1}
    for (clf, rep), p in preds.items():
        row = {"setting": setting, "model": f"{clf} + {rep}"}
        for k, m in masks.items():
            m = np.asarray(m)
            row[f"acc_{k}"] = accuracy_score(yte[m], p[m]) if m.sum() else np.nan
            row[f"n_{k}"] = int(m.sum())
        ph.append(row)
    return pd.DataFrame(rows), pd.DataFrame(ph), preds, te


if __name__ == "__main__":
    main()