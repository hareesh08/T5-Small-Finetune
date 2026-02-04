import pandas as pd
import re
import json
import os
from tqdm import tqdm

# =============================
# CONFIG
# =============================
INPUT_TSV = r"D:\Python-25\T5-Small-Finetune\C4_200M.tsv-00000-of-00010"
OUTPUT_DIR = r"D:\Python-25\T5-Small-Finetune\processed"

MAX_SAMPLES = 200_000   # start safe
MAX_LEN = 25            # max words per sentence
TRAIN_SIZE = 100_000
VAL_FRAC = 0.05

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================
# LOAD TSV
# =============================
import csv

df = pd.read_csv(
    INPUT_TSV,
    sep="\t",
    names=["input", "label"],
    nrows=MAX_SAMPLES,
    encoding="utf-8",
    engine="python",
    quoting=csv.QUOTE_NONE,     # 🔑 ignore broken quotes
    on_bad_lines="skip"         # 🔑 skip malformed rows
)

print("Loaded:", df.shape)


# =============================
# CLEAN TEXT (T5 SAFE)
# =============================
def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r" n't", "n't", text)
    text = re.sub(r" '(\w)", r"'\1", text)
    return text

df["input"] = df["input"].apply(clean_text)
df["label"] = df["label"].apply(clean_text)

# =============================
# FILTER BAD ROWS
# =============================
def is_valid(src, tgt):
    if src == tgt:
        return False
    if len(src.split()) < 4 or len(src.split()) > MAX_LEN:
        return False
    if len(tgt.split()) > MAX_LEN:
        return False
    return True

df = df[df.apply(lambda r: is_valid(r["input"], r["label"]), axis=1)]
df = df.reset_index(drop=True)

print("After filtering:", df.shape)

# =============================
# T5 FORMAT
# =============================
df["t5_input"] = df["input"].apply(lambda x: "grammar: " + x)
df["t5_target"] = df["label"]

# =============================
# SHUFFLE + SAMPLE
# =============================
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df = df.head(TRAIN_SIZE)

# =============================
# SAVE TRAIN JSONL
# =============================
train_path = os.path.join(OUTPUT_DIR, "t5_gec_train.jsonl")

with open(train_path, "w", encoding="utf-8") as f:
    for _, row in tqdm(df.iterrows(), total=len(df)):
        f.write(json.dumps({
            "input": row["t5_input"],
            "target": row["t5_target"]
        }, ensure_ascii=False) + "\n")

print("Saved:", train_path)

# =============================
# SAVE VALIDATION JSONL
# =============================
val_df = df.sample(frac=VAL_FRAC, random_state=42)
val_path = os.path.join(OUTPUT_DIR, "t5_gec_val.jsonl")

with open(val_path, "w", encoding="utf-8") as f:
    for _, row in tqdm(val_df.iterrows(), total=len(val_df)):
        f.write(json.dumps({
            "input": row["t5_input"],
            "target": row["t5_target"]
        }, ensure_ascii=False) + "\n")

print("Saved:", val_path)

print("✅ Preprocessing complete")
