"""Step 10 (C6): small feed-forward neural network in PyTorch + comparison with the SVM.

Architecture (same 304 input features as the SVM):
    x (304) -> Linear(304, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 1) -> sigmoid -> p(match)
Loss: binary cross-entropy with pos_weight = n_neg / n_pos  (class imbalance, 4.6% positives)
Optimiser: Adam (lr 1e-3), mini-batches of 128, early stopping on validation F1 (patience 6).

Comparison with the from-scratch SVM (C5):
    1. test accuracy / macro-F1 / F1 / average precision + training time
    2. with vs WITHOUT feature standardisation (both models)
    3. learning curves: train and validation F1 vs training-set size (10% ... 100% of CVs)
"""
import os, sys, time, json, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score

sys.path.insert(0, os.path.dirname(__file__))
from config import RESULTS, FIGURES, MODELS, SEED, set_seeds
from features import build_all, get_split
from svm import LinearSVMScratch

set_seeds()
torch.set_num_threads(1)          # deterministic + fair timing comparison
for d in (RESULTS, FIGURES, MODELS):
    os.makedirs(d, exist_ok=True)


class MLP(nn.Module):
    def __init__(self, d_in, hidden=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)          # logits; sigmoid is inside the loss


def train_mlp(Xtr, ytr, Xva, yva, epochs=50, lr=1e-3, batch=128, patience=6, seed=SEED):
    set_seeds(seed)
    model = MLP(Xtr.shape[1])
    pos_weight = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    Xv = torch.tensor(Xva, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    hist = {"train_loss": [], "val_loss": [], "val_ap": [], "val_f1": []}
    best_ap, best_state, wait = -1, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for s in range(0, len(Xt), batch):
            idx = perm[s:s + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()                    # backpropagation (see derivation in the report)
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            lv = model(Xv)
            hist["val_loss"].append(loss_fn(lv, torch.tensor(yva, dtype=torch.float32)).item())
            ap = average_precision_score(yva, lv.numpy())
            f1 = f1_score(yva, (lv.numpy() >= 0).astype(int), zero_division=0)   # p >= 0.5
        hist["train_loss"].append(tot / len(Xt)); hist["val_ap"].append(ap); hist["val_f1"].append(f1)
        score = f1 + 1e-3 * ap          # same selection criterion as the SVM (val F1), AP breaks ties
        if score > best_ap:
            best_ap, best_state, wait = score, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:               # early stopping
                break
    model.load_state_dict(best_state)
    model.best_epoch = int(np.argmax(np.array(hist["val_f1"]) + 1e-3 * np.array(hist["val_ap"]))) + 1
    return model, hist


def nn_scores(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy()


def metrics(name, y, pred, score, secs):
    return dict(model=name, accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), F1=f1_score(y, pred, zero_division=0),
                macro_F1=f1_score(y, pred, average="macro", zero_division=0),
                avg_precision=average_precision_score(y, score), train_sec=secs)


def main():
    data = build_all()
    Xtr_raw, ytr = get_split(data, "train"); Xva_raw, yva = get_split(data, "val")
    Xte_raw, yte = get_split(data, "test")
    mu, sd = Xtr_raw.mean(0), Xtr_raw.std(0) + 1e-8
    sc = lambda X: (X - mu) / sd
    Xtr, Xva, Xte = sc(Xtr_raw), sc(Xva_raw), sc(Xte_raw)
    svm_p = json.load(open(os.path.join(MODELS, "svm_params.json")))
    rows, lines = [], []

    # ---------- 1. NN (scaled) ----------
    t0 = time.time(); mlp, hist = train_mlp(Xtr, ytr, Xva, yva); t_nn = time.time() - t0
    p = nn_scores(mlp, Xte)
    rows.append(metrics("NN (MLP 304-64-1), scaled", yte, (p >= 0.5).astype(int), p, t_nn))
    torch.save({"state_dict": mlp.state_dict(), "mu": mu, "sd": sd}, os.path.join(MODELS, "mlp.pt"))
    lines.append(f"NN early-stopped at epoch {len(hist['val_ap'])}, best epoch {mlp.best_epoch} "
                 f"(val F1={hist['val_f1'][mlp.best_epoch-1]:.3f}, val AP={hist['val_ap'][mlp.best_epoch-1]:.3f})")

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(hist["train_loss"]) + 1), hist["train_loss"], "o-", label="train loss")
    plt.plot(range(1, len(hist["val_loss"]) + 1), hist["val_loss"], "o-", label="validation loss")
    plt.axvline(mlp.best_epoch, ls="--", c="grey", label=f"best epoch ({mlp.best_epoch})")
    plt.xlabel("epoch"); plt.ylabel("weighted BCE loss"); plt.title("MLP training curve"); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "c6_nn_training.png"), dpi=130); plt.close()

    # ---------- SVM (scaled) for the same table ----------
    t0 = time.time()
    svm = LinearSVMScratch(lam=svm_p["lambda"], eta=svm_p["eta"], epochs=svm_p["epochs"]).fit(Xtr, ytr)
    t_svm = time.time() - t0
    rows.append(metrics("SVM from scratch, scaled", yte, svm.predict(Xte), svm.decision_function(Xte), t_svm))

    # ---------- 2. WITHOUT scaling ----------
    t0 = time.time(); mlp_raw, _ = train_mlp(Xtr_raw, ytr, Xva_raw, yva); t = time.time() - t0
    p = nn_scores(mlp_raw, Xte_raw)
    rows.append(metrics("NN, NOT scaled", yte, (p >= 0.5).astype(int), p, t))
    t0 = time.time()
    svm_raw = LinearSVMScratch(lam=svm_p["lambda"], eta=svm_p["eta"], epochs=svm_p["epochs"]).fit(Xtr_raw, ytr)
    rows.append(metrics("SVM from scratch, NOT scaled", yte, svm_raw.predict(Xte_raw),
                        svm_raw.decision_function(Xte_raw), time.time() - t0))
    ranges = Xtr_raw.max(0) - Xtr_raw.min(0)
    lines.append(f"Raw feature ranges: w2v products {ranges[:-4].min():.3f}-{ranges[:-4].max():.3f}, "
                 f"scalar features {np.round(ranges[-4:], 3).tolist()}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(RESULTS, "c6_comparison.csv"), index=False)

    # ---------- 3. learning curves (subsample training CANDIDATES, keep all their pairs) ----------
    meta_tr = data["meta"][data["split"] == "train"].reset_index(drop=True)
    cv_ids = meta_tr.cv_id.unique()
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(cv_ids)
    lc = []
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        keep = set(perm[: max(2, int(frac * len(cv_ids)))])
        m = meta_tr.cv_id.isin(keep).values
        Xs, ys = Xtr[m], ytr[m]
        s = LinearSVMScratch(lam=svm_p["lambda"], eta=svm_p["eta"], epochs=svm_p["epochs"]).fit(Xs, ys)
        n, _ = train_mlp(Xs, ys, Xva, yva)
        lc.append(dict(frac=frac, n_pairs=int(m.sum()),
                       svm_train_F1=f1_score(ys, s.predict(Xs)), svm_val_F1=f1_score(yva, s.predict(Xva)),
                       nn_train_F1=f1_score(ys, (nn_scores(n, Xs) >= .5).astype(int)),
                       nn_val_F1=f1_score(yva, (nn_scores(n, Xva) >= .5).astype(int))))
        print(f"learning curve {frac:.0%}: done")
    lc = pd.DataFrame(lc)
    lc.to_csv(os.path.join(RESULTS, "c6_learning_curves.csv"), index=False)
    plt.figure(figsize=(7, 4.5))
    plt.plot(lc.n_pairs, lc.svm_train_F1, "o--", c="tab:blue", label="SVM train")
    plt.plot(lc.n_pairs, lc.svm_val_F1, "o-", c="tab:blue", label="SVM validation")
    plt.plot(lc.n_pairs, lc.nn_train_F1, "s--", c="tab:orange", label="NN train")
    plt.plot(lc.n_pairs, lc.nn_val_F1, "s-", c="tab:orange", label="NN validation")
    plt.xlabel("training pairs"); plt.ylabel("F1 (positive class)"); plt.title("Learning curves")
    plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(FIGURES, "c6_learning_curves.png"), dpi=130)
    plt.close()

    text = "\n".join(lines)
    open(os.path.join(RESULTS, "c6_summary.txt"), "w", encoding="utf-8").write(
        text + "\n\n" + res.to_string(index=False) + "\n\n" + lc.to_string(index=False))
    print(text)
    print("\n================ C6: NN vs SVM (TEST split) ================")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nLearning curves (F1):")
    print(lc.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nSaved: results/c6_*.csv/txt, figures/c6_*.png, models/mlp.pt")


if __name__ == "__main__":
    main()