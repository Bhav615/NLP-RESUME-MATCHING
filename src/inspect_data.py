"""Step 2: inspect the raw CV dataset (size, categories, duplicates, personal data)."""
import os, re, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_RAW, set_seeds

set_seeds()

# ---- load ----
csv_files = [f for f in os.listdir(DATA_RAW) if f.lower().endswith(".csv")]
print("CSV files in data/raw:", csv_files)
df = pd.read_csv(os.path.join(DATA_RAW, csv_files[0]))
print("\nShape:", df.shape)
print("Columns:", list(df.columns))

# detect text and category columns (works for both Kaggle variants)
text_col = "Resume_str" if "Resume_str" in df.columns else "Resume"
cat_col = "Category"
print(f"Using text column = '{text_col}', category column = '{cat_col}'")

# ---- basic stats ----
df["n_words"] = df[text_col].astype(str).str.split().str.len()
print("\nWords per CV: mean = %.0f, median = %.0f, min = %d, max = %d" % (
    df.n_words.mean(), df.n_words.median(), df.n_words.min(), df.n_words.max()))
print("Missing / empty texts:", (df[text_col].isna() | (df.n_words < 20)).sum())

# ---- categories ----
print("\nCVs per category:")
print(df[cat_col].value_counts().to_string())

# ---- duplicates ----
norm = df[text_col].astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
n_dup = norm.duplicated().sum()
print(f"\nExact duplicate CV texts: {n_dup} of {len(df)}  ->  {len(df) - n_dup} unique")

# ---- personal data check ----
patterns = {
    "email": r"[\w\.-]+@[\w\.-]+\.\w+",
    "phone": r"(?:\+?\d[\d\-\s\(\)]{8,}\d)",
    "url":   r"https?://\S+|www\.\S+",
}
print("\nCVs containing possible personal data:")
for name, pat in patterns.items():
    hits = df[text_col].astype(str).str.contains(pat, regex=True).sum()
    print(f"  {name:6s}: {hits}")

print("\nExample CV (first 400 characters):")
print(df[text_col].astype(str).iloc[0][:400])