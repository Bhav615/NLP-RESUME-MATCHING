"""Step 11a (C7): generate the synthetic candidate-feedback dataset.

The brief allows AI-generated sentiment data. Texts are assembled from hand-written
building blocks (written with AI assistance) covering the stages of a hiring process.
Built-in difficulty, as the brief asks:
    * negation           ("was not helpful", "never got a reply", "not unpleasant")
    * mixed sentiment     (positive + negative clause; label = overall/main judgement)
    * class imbalance     (~65% positive / 35% negative, like real feedback)
Each row carries flags (has_negation, is_mixed) so errors can be analysed per phenomenon.
Predicates are split into phrase pools A / B; pool-B texts form the TEST set (unseen phrasing).

Output: data/raw/candidate_feedback.csv  (text, label, has_negation, is_mixed, stage)
"""
import os, sys, random
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_RAW, SEED

random.seed(SEED)
N_TOTAL, POS_SHARE = 460, 0.65

STAGES = {
    "application": ["the online application", "the application portal", "applying through the website",
                    "the application form", "uploading my CV"],
    "recruiter": ["the recruiter", "my first call with the recruiter", "the talent acquisition team",
                  "the HR contact", "the recruiter who reached out to me"],
    "interview": ["the interview", "the technical interview", "the panel interview",
                  "the video interview", "the interviewers", "the final round"],
    "assessment": ["the coding test", "the online assessment", "the case study task",
                   "the take-home assignment", "the personality test"],
    "communication": ["the communication", "the updates during the process", "the scheduling",
                      "the follow-up emails", "the response time"],
    "offer": ["the offer stage", "the salary discussion", "the onboarding", "the contract negotiation",
              "the rejection call"],
}

POS_PRED = ["was well run and pleasant", "felt warm and encouraging", "was efficient and kind",
            "was organised with great attention to detail",
            "was smooth and well organised", "was friendly and professional", "was clear and fair",
            "was quick and transparent", "made me feel welcome", "was genuinely enjoyable",
            "was respectful of my time", "was very well structured", "exceeded my expectations",
            "gave me a great impression of the company", "was easy and straightforward",
            "felt fair and relevant to the job", "was handled with real care"]
NEG_PRED = ["was messy and stressful", "felt cold and arrogant", "was slow and disorganised",
            "was handled with zero attention to detail",
            "was chaotic and badly organised", "was rude and dismissive", "was confusing and unfair",
            "was extremely slow", "made me feel ignored", "was frustrating from start to finish",
            "wasted a lot of my time", "was poorly structured", "was a huge disappointment",
            "left a bad impression of the company", "was complicated and buggy",
            "had nothing to do with the actual job", "felt careless and unprofessional"]
# negated forms (negation changes polarity -> hard for bag-of-words)
NEG_BY_NEGATION = ["was not well organised", "was not helpful at all", "was not clear",
                   "did not respect my time", "never felt fair", "was not what was promised",
                   "did not give me any useful feedback", "was not professional"]
POS_BY_NEGATION = ["was not stressful at all", "was not as hard as I feared", "was not unpleasant",
                   "never felt rushed", "did not waste my time", "had no unnecessary steps",
                   "was not boring in any way", "did not feel like an interrogation"]
OPENERS = ["", "Honestly, ", "Overall, ", "To be fair, ", "In my experience, ", "I have to say ",
           "From my side, "]
# closers are NEUTRAL on purpose: an earlier version used "I would (not) apply again",
# which leaked the label and gave 100% test accuracy
CLOSERS = ["", " That is my experience.", " Just sharing for other applicants.", " Applied last spring.",
           " This was for a junior role.", " Hope this is useful.", " Applied for a remote position."]
NEVER_REPLY = ["I never got a reply after {s}.", "Nobody contacted me after {s}.",
               "I still have not heard anything since {s}."]


# PHRASE POOLS: every predicate belongs to pool A (train/val) or pool B (test only).
# Test texts therefore use phrasings never seen in training -> measures generalisation,
# not memorisation of templates.
def split_pool(lst, frac_b=0.3):
    rnd = random.Random(SEED + len(lst))
    idx = list(range(len(lst))); rnd.shuffle(idx)
    b = set(idx[: max(1, round(frac_b * len(lst)))])
    return [x for i, x in enumerate(lst) if i not in b], [x for i, x in enumerate(lst) if i in b]


POOLS = {name: dict(zip("AB", split_pool(lst))) for name, lst in
         {"POS_PRED": POS_PRED, "NEG_PRED": NEG_PRED,
          "NEG_BY_NEGATION": NEG_BY_NEGATION, "POS_BY_NEGATION": POS_BY_NEGATION}.items()}


def pick(name, pool):
    return random.choice(POOLS[name][pool])


def phrase(stage_key):
    return random.choice(STAGES[stage_key])


def make(label):
    stage = random.choice(list(STAGES))
    s = phrase(stage)
    pool = "B" if random.random() < 0.25 else "A"
    r = random.random()
    has_neg, is_mixed = 0, 0
    P = lambda: pick("POS_PRED", pool)
    N = lambda: pick("NEG_PRED", pool)
    if r < 0.18:                                   # negation
        has_neg = 1
        pred = pick("POS_BY_NEGATION" if label == 1 else "NEG_BY_NEGATION", pool)
        if label == 0 and random.random() < 0.3:
            text = random.choice(NEVER_REPLY).format(s=s)
            return text + random.choice(CLOSERS), label, has_neg, is_mixed, stage, pool
        body = f"{s[0].upper() + s[1:]} {pred}."
    elif r < 0.36:                                 # mixed
        # SAME sentence frames for both labels (an earlier version used label-specific tails
        # such as "which ruined the whole experience" -> leaked the label). The label follows
        # the main clause: after "although" and after "but".
        is_mixed = 1
        other = phrase(random.choice(list(STAGES)))
        main_pred, side_pred = (P(), N()) if label == 1 else (N(), P())
        body = random.choice([
            f"Although {other} {side_pred}, {s} {main_pred}.",
            f"{other[0].upper() + other[1:]} {side_pred}, but {s} {main_pred}.",
        ])
    else:                                          # plain
        body = f"{s[0].upper() + s[1:]} {P() if label == 1 else N()}."
    opener = random.choice(OPENERS)
    if opener:
        body = opener + body[0].lower() + body[1:]
    return body + random.choice(CLOSERS), label, has_neg, is_mixed, stage, pool


def main():
    n_pos = int(N_TOTAL * POS_SHARE)
    rows, seen = [], set()
    for label, n in ((1, n_pos), (0, N_TOTAL - n_pos)):
        while sum(1 for r in rows if r[1] == label) < n:
            t = make(label)
            if t[0] not in seen:                   # no exact duplicates (would leak across splits)
                seen.add(t[0]); rows.append(t)
    df = pd.DataFrame(rows, columns=["text", "label", "has_negation", "is_mixed", "stage", "phrase_pool"])
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.to_csv(os.path.join(DATA_RAW, "candidate_feedback.csv"), index=False)
    print(f"Generated {len(df)} texts: positive={df.label.sum()} ({df.label.mean():.0%}), "
          f"negative={(df.label == 0).sum()}")
    print(f"With negation: {df.has_negation.sum()}, mixed: {df.is_mixed.sum()}, "
          f"phrase pool A (train/val): {(df.phrase_pool == 'A').sum()}, pool B (test, unseen phrasing): "
          f"{(df.phrase_pool == 'B').sum()}")
    print("\nExamples:")
    for r in df.head(8).itertuples():
        print(f"  [{'POS' if r.label else 'NEG'}{' NEGATION' if r.has_negation else ''}{' MIXED' if r.is_mixed else ''}] {r.text}")
    print("\nSaved: data/raw/candidate_feedback.csv")


if __name__ == "__main__":
    main()