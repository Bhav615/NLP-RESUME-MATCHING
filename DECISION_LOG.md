# Decision Log — Job–Candidate Matching Engine

## 2026-12-13
- Set up project in C:\Users\dell\nlp-matching (moved out of OneDrive to avoid sync
  problems with the virtual environment).
- Python 3.12.2, virtual environment .venv, only permitted libraries installed
  (numpy, pandas, scikit-learn, gensim, torch, nltk, spaCy, matplotlib, seaborn).
- Problem: first `pip install -r requirements.txt` failed because the file was not in
  the project folder; recreated it and installed with `python -m pip`.
- Fixed global seed = 42 in src/config.py (random, numpy, torch, PYTHONHASHSEED).
  Reason: the brief requires every reported number to be reproducible.
- Plan: use a Kaggle resume dataset (recommended route) instead of synthetic CVs.

- Problem: VS Code had the old OneDrive folder open, so config.py was saved in the wrong
  place (ModuleNotFoundError). Copied files to C:\Users\dell\nlp-matching and reopened it.
- Environment check passed: gensim 4.4.0, scikit-learn 1.10.0, torch 2.15.0+cpu.
- 1 CV has an empty text (0 words) -> drop. Final corpus: 2,481 CVs (2,484 - 2 duplicates - 1 empty).
- Created 8 JDs (277–300 words), one per job family (IT, HR, Finance, Healthcare,
  Teacher, Designer, Engineering, Sales). Drafted with AI assistance, modelled on the
  structure and typical skills of public LinkedIn postings; no company names or contact
  details. Checked word counts with src/check_jds.py.
- IT JD deliberately contains skill variants (Python3, scikit-learn, MySQL, Java vs
  JavaScript) to test the C3 skill matcher.
  - Preprocessing (src/prep.py): dropped empty + duplicate CVs, removed emails/URLs/phones
  by regex, protected tech tokens (C++, C#, .NET, scikit-learn) before removing punctuation,
  section splitting by heading keywords, spaCy lemmatisation + stop-word removal.
- Problem found in testing: spaCy lemmatised "data" -> "datum", "pandas" -> "panda",
  "sales" -> "sale". Fix: exception list of words that are not lemmatised.
- Removed dataset placeholders ("Company Name City , State") as domain stop words.
- Built 8 x N (JD, CV) pairs; proxy label = 1 if CV category == JD family.
  Strong class imbalance (~4-5% positives) -> will use class weights / threshold tuning later.
- Split by candidate (70/15/15, stratified by category, seed 42); all pairs of a CV in the
  same split. Assertion checks confirm no candidate overlap between splits.
- Decided to keep all 24 categories as distractors (realistic ranking setting), accepting
  noisier labels for related categories (Accountant/Banking vs Finance etc.).
  - C2: TF-IDF (min_df=2, max_df=0.9, sublinear tf) vs 8 word2vec models
  (CBOW/skip-gram x dim 100/300 x window 3/8), trained on TRAIN CVs only, workers=1 for
  reproducibility. Mean vs TF-IDF-weighted pooling. OOV words skipped and counted.
  Best configuration selected by validation MAP.
  - C2 results (val): TF-IDF MAP 0.449 / NDCG@10 0.529; best w2v skipgram_d300_w8 mean
  MAP 0.451 / NDCG@10 0.504. Skip-gram > CBOW everywhere; mean > TF-IDF-weighted pooling
  everywhere (rare words get high weight but have poorly trained vectors).
  Decision: keep BOTH TF-IDF and w2v (skipgram_d300_w8, mean) for C4 fusion.
- Found lemmatisation artefacts in NN check ("postgres"->"postgre", "timekeeping"->"timekeepe").
- C4: 6 ranking configs evaluated on TEST (P@5/10, R@5/10, MAP, NDCG@10, MRR).
  Fusion = alpha*semantic + (1-alpha)*skill after per-JD min-max normalisation
  (raw score scales differ). Alpha tuned on VALIDATION by MAP, never on test.
- Error analysis on finance + designer JDs (top-10); bad results attributed to the
  component that ranked them highest; related-category CVs flagged as label noise.
  - C3 fix: first run gave 1,523 fuzzy matches in real CVs, many wrong ("team management"
  -> "time management"); skill score barely separated relevant/non-relevant (0.267 vs
  0.114) and C4 chose alpha=1.0 (skills ignored). Cause: thresholds tuned on labelled
  pairs (~75% positive) do not transfer to free text where almost every n-gram is a
  negative. Fix: multi-word fuzzy matches must share an identical word; added
  space-insensitive alias matching ("Java Script"). Test F1 0.933 -> 0.947.
- C4 finding: Sales JD MAP 0.075 - dataset SALES CVs are mostly retail roles while the
  JD is B2B account management (JD/category mismatch). Not fixed (would be test tuning).
- C5: linear SVM from scratch, hinge + L2, mini-batch subgradient, balanced class weights,
  features standardised with training statistics; eta/lambda/epochs tuned on validation.
  - C4 rerun after C3 fix: alpha still 1.0 -> skill score adds no ranking value over
  TF-IDF+w2v on validation (generic cross-family skills, noisy labels). Reported as finding.
  Sales error analysis: 6/10 "bad" top results are BUSINESS-DEVELOPMENT CVs with B2B/CRM
  skills -> label noise, not model error.
- C5: best eta=0.01, lambda=0 (n >> d, gap only 0.033); lambda=1 underfits.
  Scratch SVM test F1 0.456 / AP 0.595 vs sklearn LinearSVC 0.411 / 0.578.
  Low precision / high recall due to balanced class weights (deliberate for shortlisting).
  - C6: MLP 304-64-1 (ReLU, dropout 0.2), weighted BCE (pos_weight = n_neg/n_pos), Adam
  lr 1e-3, early stopping on validation F1. Same features as SVM for a fair comparison.
- Compared NN vs SVM: test metrics + training time, with vs without standardisation,
  learning curves (subsampling training CANDIDATES to avoid leakage).
- Wrote full back-propagation derivation (docs/c6_backprop_derivation.md).
- C6 results (test): NN F1 0.516 / macro-F1 0.738 / AP 0.672 (7.1 s) vs SVM 0.456 / 0.702 /
  0.595 (1.3 s). Without scaling: SVM F1 0.302 (collapses; w2v features 0.001-0.041 vs
  scalars up to 1.5, single learning rate), NN 0.426 (Adam's per-parameter step sizes help).
- Learning curves: SVM flat, no gap -> high bias; NN gap shrinks with data -> variance.
- Decision: use NN as pipeline classifier; keep SVM as interpretable baseline.
- C7: generated 460 synthetic feedback texts (65/35 pos/neg, negation + mixed cases,
  building blocks written with AI assistance, assembled by src/gen_feedback.py, seed 42).
- Problem: first version leaked the label via closers ("I would (not) apply again") ->
  TF-IDF 100%. Fixed with neutral closers. Second problem: random split measures template
  memorisation -> added "unseen phrasing" test (30% of phrases only in test).
- Sentiment preprocessing keeps negations (no stop-word removal); TF-IDF uses bigrams.
  word2vec = CV-trained model (domain transfer).
- C7 results: seen phrasing best NN+TF-IDF macro-F1 0.817; unseen phrasing all models
  0.43-0.48 (memorised phrases, not sentiment). Validation (pool A) overestimated test by
  ~0.3-0.4. CV word2vec OOV 54.5% on feedback; sentiment words absent from CV domain.
  Mixed texts near chance for all models (bag-of-words ignores clause structure).
  - C8: final score chosen on validation: NN probability MAP 0.615 / NDCG@10 0.683 vs fused
  0.461 / 0.513 vs average 0.576 / 0.628 -> rank.py sorts by NN probability. Caveat: NN early
  stopping also used validation, so its validation MAP is slightly optimistic.
- Demo on unseen payroll-specialist JD: top 10 = 7 HR, 2 Accountant, 1 Finance; 4-7 of 9 skills
  matched each.