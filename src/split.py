"""Step 5 (C1, part 2): build labelled (JD, CV) pairs and split BY CANDIDATE.

Label rule (proxy): label = 1 if the CV's category == the JD's job family, else 0.
Split: each CV goes to exactly ONE of train / validation / test (70 / 15 / 15),
stratified by category. All pairs of a CV follow the CV, so no candidate
appears in two splits (no leakage).

Output:
    data/processed/cvs_split.pkl   cvs.pkl + column "split"
    data/processed/pairs.pkl       one row per (JD, CV) pair with label and split
    results/split_stats.txt        numbers for the report
"""
import os, sys
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_PROC, RESULTS, SEED, set_seeds

set_seeds()

TRAIN, VAL, TEST = 0.70, 0.15, 0.15


def main():
    cvs = pd.read_pickle(os.path.join(DATA_PROC, "cvs.pkl"))
    jds = pd.read_pickle(os.path.join(DATA_PROC, "jds.pkl"))

    # ---------- split the CANDIDATES (not the pairs) ----------
    ids = cvs["cv_id"].values
    cats = cvs["category"].values
    train_ids, rest_ids, _, rest_cats = train_test_split(
        ids, cats, test_size=VAL + TEST, stratify=cats, random_state=SEED)
    val_ids, test_ids = train_test_split(
        rest_ids, test_size=TEST / (VAL + TEST), stratify=rest_cats, random_state=SEED)

    split_of = {**{i: "train" for i in train_ids},
                **{i: "val" for i in val_ids},
                **{i: "test" for i in test_ids}}
    cvs["split"] = cvs["cv_id"].map(split_of)

    # leakage check: every CV in exactly one split
    assert cvs["split"].notna().all()
    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(test_ids)) == 0
    assert len(set(val_ids) & set(test_ids)) == 0

    # ---------- build all (JD, CV) pairs ----------
    pairs = (jds[["jd_id", "category"]].rename(columns={"category": "jd_category"})
             .merge(cvs[["cv_id", "category", "split"]].rename(columns={"category": "cv_category"}),
                    how="cross"))
    pairs["label"] = (pairs["jd_category"] == pairs["cv_category"]).astype(int)

    # ---------- statistics ----------
    lines = [f"Seed: {SEED}",
             f"Split strategy: by candidate (cv_id), stratified by category, "
             f"{TRAIN:.0%}/{VAL:.0%}/{TEST:.0%}",
             "",
             "CVs per split:",
             cvs["split"].value_counts().reindex(["train", "val", "test"]).to_string(),
             "",
             f"Total pairs: {len(pairs)}  ({len(jds)} JDs x {len(cvs)} CVs)",
             "",
             "Pairs and class balance per split:"]
    for s in ["train", "val", "test"]:
        p = pairs[pairs.split == s]
        lines.append(f"  {s:5s}: {len(p):6d} pairs, positives = {p.label.sum():5d} "
                     f"({p.label.mean():.2%}), negatives = {(p.label == 0).sum():6d}")
    lines += ["", "Positive CVs per JD (test split = relevant documents for ranking):"]
    for jd in jds["jd_id"]:
        p = pairs[(pairs.jd_id == jd)]
        lines.append(f"  {jd:18s} train={p[(p.split=='train')].label.sum():3d}  "
                     f"val={p[(p.split=='val')].label.sum():3d}  "
                     f"test={p[(p.split=='test')].label.sum():3d}")
    lines.append("\nLeakage check passed: no candidate appears in more than one split.")
    report = "\n".join(lines)
    print(report)

    cvs.to_pickle(os.path.join(DATA_PROC, "cvs_split.pkl"))
    pairs.to_pickle(os.path.join(DATA_PROC, "pairs.pkl"))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "split_stats.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print("\nSaved: data/processed/cvs_split.pkl, data/processed/pairs.pkl, results/split_stats.txt")


if __name__ == "__main__":
    main()