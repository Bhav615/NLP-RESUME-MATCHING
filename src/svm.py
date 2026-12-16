"""Step 9 (C5): linear SVM implemented FROM SCRATCH (numpy only).

Model:   f(x) = w.x + b,  prediction = sign(f(x))
Loss:    L(w,b) = lambda/2 * ||w||^2  +  1/n * sum_i c_i * max(0, 1 - y_i (w.x_i + b))
         y_i in {-1,+1};  c_i = class weight (positives up-weighted: ~4.6% of pairs are positive)
Mini-batch sub-gradient (batch B):
         margin_i = y_i (w.x_i + b);  active = {i in B : margin_i < 1}
         dL/dw = lambda*w - 1/|B| * sum_{i in active} c_i y_i x_i
         dL/db =          - 1/|B| * sum_{i in active} c_i y_i
Update:  w <- w - eta*dL/dw,  b <- b - eta*dL/db

Experiments:
    1. grid search eta x lambda on the VALIDATION split (F1 of the positive class)
    2. loss curves: good eta vs too high vs too low
    3. regularisation: lambda = 0 vs best vs large (loss, F1, ||w||)
    4. benchmark against sklearn LinearSVC on the same split
    5. L1 vs L2 regularisation (sklearn LinearSVC) -> sparsity
"""
import os, sys, time, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score

sys.path.insert(0, os.path.dirname(__file__))
from config import RESULTS, FIGURES, MODELS, SEED, set_seeds
from features import build_all, get_split

set_seeds()
for d in (RESULTS, FIGURES, MODELS):
    os.makedirs(d, exist_ok=True)


class LinearSVMScratch:
    def __init__(self, lam=1e-3, eta=0.01, epochs=30, batch_size=64, class_weight="balanced", seed=SEED):
        self.lam, self.eta, self.epochs, self.bs = lam, eta, epochs, batch_size
        self.class_weight, self.seed = class_weight, seed

    def _weights(self, y):
        if self.class_weight != "balanced":
            return np.ones_like(y, dtype=float)
        n, n_pos = len(y), (y == 1).sum()
        w_pos, w_neg = n / (2 * n_pos), n / (2 * (n - n_pos))   # same formula as sklearn "balanced"
        return np.where(y == 1, w_pos, w_neg)

    def loss(self, X, y01):
        y = np.where(y01 == 1, 1.0, -1.0)
        hinge = np.maximum(0, 1 - y * (X @ self.w + self.b))
        return 0.5 * self.lam * self.w @ self.w + np.mean(self._weights(y01) * hinge)

    def fit(self, X, y01, X_val=None, y_val=None):
        rng = np.random.RandomState(self.seed)
        n, d = X.shape
        y = np.where(y01 == 1, 1.0, -1.0)
        c = self._weights(y01)
        self.w, self.b = np.zeros(d), 0.0
        self.history = {"train_loss": [], "val_loss": [], "val_f1": [], "w_norm": []}
        for epoch in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.bs):
                B = order[start:start + self.bs]
                margin = y[B] * (X[B] @ self.w + self.b)
                act = margin < 1
                coef = c[B][act] * y[B][act]
                grad_w = self.lam * self.w - (coef @ X[B][act]) / len(B)
                grad_b = -coef.sum() / len(B)
                self.w -= self.eta * grad_w
                self.b -= self.eta * grad_b
            self.history["train_loss"].append(self.loss(X, y01))
            self.history["w_norm"].append(float(np.linalg.norm(self.w)))
            if X_val is not None:
                self.history["val_loss"].append(self.loss(X_val, y_val))
                self.history["val_f1"].append(f1_score(y_val, self.predict(X_val), zero_division=0))
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


def report(name, y, pred, score, secs=None):
    return dict(model=name, accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                F1=f1_score(y, pred, zero_division=0),
                macro_F1=f1_score(y, pred, average="macro", zero_division=0),
                avg_precision=average_precision_score(y, score),
                train_sec=secs)


def main():
    data = build_all()
    Xtr, ytr = get_split(data, "train"); Xva, yva = get_split(data, "val"); Xte, yte = get_split(data, "test")
    # standardise with TRAINING statistics only
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    print(f"Features: {Xtr.shape[1]} | train={len(ytr)} (pos {ytr.mean():.2%}) val={len(yva)} test={len(yte)}")
    lines = []

    # ---------- 1. grid search on validation ----------
    grid = []
    for eta in (0.1, 0.01, 0.001):
        for lam in (0.0, 1e-4, 1e-3, 1e-2, 1e-1):
            m = LinearSVMScratch(lam=lam, eta=eta, epochs=30).fit(Xtr, ytr, Xva, yva)
            best_ep = int(np.argmax(m.history["val_f1"]))
            grid.append(dict(eta=eta, lam=lam, best_epoch=best_ep + 1,
                             val_F1=m.history["val_f1"][best_ep], final_val_F1=m.history["val_f1"][-1]))
            print(f"eta={eta:<6} lambda={lam:<7} best val F1={grid[-1]['val_F1']:.3f} (epoch {best_ep+1})")
    grid = pd.DataFrame(grid)
    grid.to_csv(os.path.join(RESULTS, "c5_grid.csv"), index=False)
    best = grid.loc[grid.val_F1.idxmax()]
    eta_b, lam_b, ep_b = float(best.eta), float(best.lam), int(best.best_epoch)
    lines.append(f"Best on validation: eta={eta_b}, lambda={lam_b}, epochs={ep_b} (val F1={best.val_F1:.3f})")

    # ---------- final model ----------
    t0 = time.time()
    svm = LinearSVMScratch(lam=lam_b, eta=eta_b, epochs=ep_b).fit(Xtr, ytr)
    t_scratch = time.time() - t0
    np.savez(os.path.join(MODELS, "svm_scratch.npz"), w=svm.w, b=svm.b, mu=mu, sd=sd)
    json.dump({"eta": eta_b, "lambda": lam_b, "epochs": ep_b}, open(os.path.join(MODELS, "svm_params.json"), "w"))

    # ---------- 2. learning-rate curves ----------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for eta, lab in ((1.0, "too high (1.0)"), (eta_b, f"chosen ({eta_b})"), (1e-5, "too low (1e-5)")):
        m = LinearSVMScratch(lam=lam_b, eta=eta, epochs=30).fit(Xtr, ytr, Xva, yva)
        ax[0].plot(range(1, 31), m.history["train_loss"], marker="o", ms=3, label=f"η {lab}")
        ax[1].plot(range(1, 31), m.history["val_f1"], marker="o", ms=3, label=f"η {lab}")
        lines.append(f"eta {lab:16s}: final train loss={m.history['train_loss'][-1]:.3f}, "
                     f"final val F1={m.history['val_f1'][-1]:.3f}")
    ax[0].set(xlabel="epoch", ylabel="training loss (hinge + L2)", title="Learning rate: training loss")
    ax[1].set(xlabel="epoch", ylabel="validation F1", title="Learning rate: validation F1")
    ax[0].set_yscale("log"); ax[0].legend(); ax[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "c5_learning_rates.png"), dpi=130); plt.close()

    # ---------- 3. regularisation strength ----------
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for lam, lab in ((0.0, "λ=0 (none)"), (lam_b, f"λ={lam_b} (chosen)"), (1.0, "λ=1 (strong)")):
        m = LinearSVMScratch(lam=lam, eta=eta_b, epochs=30).fit(Xtr, ytr, Xva, yva)
        tr_f1 = f1_score(ytr, m.predict(Xtr)); va_f1 = m.history["val_f1"][-1]
        ax[0].plot(m.history["train_loss"], label=lab); ax[1].plot(m.history["val_f1"], label=lab)
        ax[2].plot(m.history["w_norm"], label=lab)
        lines.append(f"{lab:18s}: train F1={tr_f1:.3f}, val F1={va_f1:.3f}, gap={tr_f1 - va_f1:+.3f}, "
                     f"||w||={m.history['w_norm'][-1]:.2f}")
    ax[0].set(title="training loss", xlabel="epoch"); ax[1].set(title="validation F1", xlabel="epoch")
    ax[2].set(title="weight norm ||w||", xlabel="epoch")
    for a in ax: a.legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "c5_regularisation.png"), dpi=130); plt.close()

    # ---------- 4. benchmark vs sklearn ----------
    rows = [report("SVM from scratch", yte, svm.predict(Xte), svm.decision_function(Xte), t_scratch)]
    C = 1.0 / (lam_b * len(ytr)) if lam_b > 0 else 1.0       # same objective scaling as ours
    t0 = time.time()
    sk = LinearSVC(C=C, loss="hinge", class_weight="balanced", max_iter=20000, random_state=SEED).fit(Xtr, ytr)
    rows.append(report(f"sklearn LinearSVC (L2, C={C:.3g})", yte, sk.predict(Xte), sk.decision_function(Xte), time.time() - t0))

    # ---------- 5. L1 vs L2 ----------
    sparsity = []
    for pen in ("l2", "l1"):
        t0 = time.time()
        m = LinearSVC(C=0.05, penalty=pen, loss="squared_hinge", dual=False, class_weight="balanced",
                      max_iter=20000, random_state=SEED).fit(Xtr, ytr)
        rows.append(report(f"sklearn LinearSVC {pen.upper()} (C=0.05)", yte, m.predict(Xte),
                           m.decision_function(Xte), time.time() - t0))
        nz = int((np.abs(m.coef_) > 1e-6).sum())
        sparsity.append(f"{pen.upper()}: non-zero weights = {nz} / {m.coef_.size} "
                        f"({1 - nz / m.coef_.size:.1%} exactly zero)")
        if pen == "l1":
            names = np.array(data["feature_names"]); w = m.coef_.ravel()
            kept = names[np.abs(w) > 1e-6]
            sparsity.append(f"L1 keeps scalar features: {[n for n in kept if not n.startswith('w2v')]}")
            top = np.argsort(-np.abs(w))[:5]
            sparsity.append("L1 largest weights: " + ", ".join(f"{names[i]}={w[i]:+.3f}" for i in top))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(RESULTS, "c5_test_results.csv"), index=False)

    names = np.array(data["feature_names"])
    top = np.argsort(-np.abs(svm.w))[:8]
    lines.append("Largest weights of scratch SVM: " + ", ".join(f"{names[i]}={svm.w[i]:+.3f}" for i in top))
    text = "\n".join(lines + [""] + sparsity)
    open(os.path.join(RESULTS, "c5_summary.txt"), "w", encoding="utf-8").write(
        text + "\n\n" + res.to_string(index=False))

    print("\n" + text)
    print("\n================ C5 test results ================")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nSaved: results/c5_*.csv/txt, figures/c5_learning_rates.png, figures/c5_regularisation.png, models/svm_scratch.npz")


if __name__ == "__main__":
    main()