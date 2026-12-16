"""Step 3: check that every JD exists and is 200-400 words."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_RAW

JD_TO_CATEGORY = {
    "it_data_engineer": "INFORMATION-TECHNOLOGY",
    "hr": "HR",
    "finance": "FINANCE",
    "healthcare": "HEALTHCARE",
    "teacher": "TEACHER",
    "designer": "DESIGNER",
    "engineering": "ENGINEERING",
    "sales": "SALES",
}

jd_dir = os.path.join(DATA_RAW, "jds")
for name, cat in JD_TO_CATEGORY.items():
    path = os.path.join(jd_dir, name + ".txt")
    if not os.path.exists(path):
        print(f"MISSING  {name}.txt")
        continue
    n = len(open(path, encoding="utf-8").read().split())
    status = "OK " if 200 <= n <= 400 else "FIX"
    print(f"{status}  {name:18s} {n:4d} words  -> {cat}")