"""Reproduce the whole project in one command:  python src/run_all.py

Runs every step in order with the fixed seed (42). Stops at the first failure.
Expects data/raw/Resume.csv, data/raw/jds/*.txt and data/raw/skill_pairs_labelled.csv.
"""
import os, sys, time, subprocess

STEPS = [
    ("inspect_data.py", "Step 2  - inspect raw data"),
    ("check_jds.py",    "Step 3  - check job descriptions"),
    ("prep.py",         "Step 4  - C1 preprocessing"),
    ("split.py",        "Step 5  - C1 labels + split by candidate"),
    ("represent.py",    "Step 6  - C2 TF-IDF vs word2vec (slowest step, ~10-20 min)"),
    ("skills.py",       "Step 7  - C3 skill matching"),
    ("rank_eval.py",    "Step 8  - C4 ranking + fusion + evaluation"),
    ("svm.py",          "Step 9  - C5 SVM from scratch"),
    ("nn.py",           "Step 10 - C6 neural network"),
    ("gen_feedback.py", "Step 11 - C7 generate feedback data"),
    ("sentiment.py",    "Step 11 - C7 sentiment classification"),
]

here = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, PYTHONHASHSEED="42")
t_all = time.time()
for script, title in STEPS:
    print(f"\n{'=' * 70}\n{title}  ({script})\n{'=' * 70}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(here, script)], env=env)
    if r.returncode != 0:
        sys.exit(f"\nFAILED at {script} - fix the error above and run again.")
    print(f"[{script} finished in {time.time() - t0:.0f}s]")
# final-score selection on validation + a demo ranking
subprocess.run([sys.executable, os.path.join(here, "rank.py"), "--select-scoring",
                "--jd", os.path.join(os.path.dirname(here), "data", "raw", "jds", "finance.txt")], env=env)
print(f"\nAll steps finished in {(time.time() - t_all) / 60:.1f} min. Results in results/ and figures/.")