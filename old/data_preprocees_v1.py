import pandas as pd
import re
import json
import os
import csv
from tqdm import tqdm
from typing import List, Tuple, Optional

# =============================
# CONFIG
# =============================
INPUT_TSV = r"D:\Python-25\T5-Small-Finetune\C4_200M.tsv-00000-of-00010"
OUTPUT_DIR = r"D:\Python-25\T5-Small-Finetune\processed_best"

MAX_SAMPLES = 300_000
MAX_LEN = 25
TRAIN_SIZE = 150_000
VAL_FRAC = 0.05

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================
# LOAD AND CLEAN DATA
# =============================
print("Loading data...")
df = pd.read_csv(
    INPUT_TSV,
    sep="\t",
    names=["input", "label"],
    nrows=MAX_SAMPLES,
    encoding="utf-8",
    engine="python",
    quoting=csv.QUOTE_NONE,
    on_bad_lines="skip"
)

print(f"Loaded: {df.shape[0]} samples")


def clean_text(text):
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([?.!,;:])", r"\1", text)
    text = re.sub(r"\s+n't", "n't", text)
    text = re.sub(r"\s+'ll", "'ll", text)
    text = re.sub(r"\s+'s", "'s", text)
    text = re.sub(r"\s+'re", "'re", text)
    text = re.sub(r"\s+'ve", "'ve", text)
    return text.strip()


df["input"] = df["input"].apply(clean_text)
df["label"] = df["label"].apply(clean_text)


# =============================
# ERROR TYPE CLASSIFICATION
# =============================
class ErrorClassifier:
    @staticmethod
    def find_error_span_and_type(src: str, tgt: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Identify the error span and type.
        Returns (error_span, error_type)
        """
        src_words = src.split()
        tgt_words = tgt.split()

        # Find the first difference
        min_len = min(len(src_words), len(tgt_words))

        # Common grammar patterns
        patterns = [
            # Subject-verb agreement
            (r'\b(I|you|we|they)\s+(do|does)\s+not\b', 'subject_verb_agreement'),
            (r'\b(he|she|it)\s+(do|does)\s+not\b', 'subject_verb_agreement'),
            (r'\b(I|you|we|they)\s+(is|was)\b', 'subject_verb_agreement'),
            (r'\b(he|she|it)\s+(are|were)\b', 'subject_verb_agreement'),

            # Articles
            (r'\b(a|A)\s+[aeiouAEIOU]', 'article'),
            (r'\b(an|An)\s+[^aeiouAEIOU\s]', 'article'),

            # Tense
            (r'\bgo\s+to\b.*\byesterday\b', 'tense'),
            (r'\bwent\b.*\btomorrow\b', 'tense'),

            # Plural/singular
            (r'\b(many|few|several)\s+[a-z]+(?<!s)\b', 'plural_singular'),
            (r'\b(each|every|this|that)\s+[a-z]+s\b', 'plural_singular'),
        ]

        # Check for specific patterns
        for pattern, error_type in patterns:
            if re.search(pattern, src):
                # Find the specific word that's wrong
                match = re.search(pattern, src)
                if match:
                    return match.group(), error_type

        # If no pattern matches, try to find the first different word
        for i in range(min_len):
            if src_words[i].lower() != tgt_words[i].lower():
                # Check what type of error it might be
                src_word = src_words[i]
                tgt_word = tgt_words[i]

                # Article errors
                if src_word.lower() in ['a', 'an', 'the'] or tgt_word.lower() in ['a', 'an', 'the']:
                    return src_word, 'article'

                # Verb errors
                verbs = ['is', 'are', 'was', 'were', 'do', 'does', 'did', 'have', 'has']
                if src_word.lower() in verbs or tgt_word.lower() in verbs:
                    return src_word, 'subject_verb_agreement'

                # Tense errors (common verb forms)
                verb_pairs = [('go', 'went'), ('see', 'saw'), ('eat', 'ate'),
                              ('run', 'ran'), ('take', 'took')]
                for v1, v2 in verb_pairs:
                    if src_word.lower() == v1 and tgt_word.lower() == v2:
                        return src_word, 'tense'
                    if src_word.lower() == v2 and tgt_word.lower() == v1:
                        return src_word, 'tense'

                # Default to "other"
                return src_word, 'other'

        return None, None


# =============================
# ENHANCED GRAMMAR-ONLY FILTER
# =============================
def is_grammar_only_correction(src, tgt):
    """Check if this is a grammar-only correction with error annotation"""
    src = str(src).strip()
    tgt = str(tgt).strip()

    if not src or not tgt or src == tgt:
        return False

    src_words = src.split()
    tgt_words = tgt.split()

    if len(src_words) < 3 or len(src_words) > MAX_LEN:
        return False
    if len(tgt_words) < 3 or len(tgt_words) > MAX_LEN:
        return False

    # Check for semantic changes
    src_lower = src.lower()
    tgt_lower = tgt.lower()

    # Proper noun check
    proper_nouns_src = re.findall(r'\b[A-Z][a-z]+\b', src)
    proper_nouns_tgt = re.findall(r'\b[A-Z][a-z]+\b', tgt)

    if proper_nouns_src and proper_nouns_tgt:
        if set(proper_nouns_src) != set(proper_nouns_tgt):
            # Allow article changes before proper nouns
            src_clean = re.sub(r'\b(A|An|The)\s+', '', src)
            tgt_clean = re.sub(r'\b(A|An|The)\s+', '', tgt)
            if src_clean != tgt_clean:
                return False

    # Check for rewrites
    src_tokens = set(src_lower.split())
    tgt_tokens = set(tgt_lower.split())
    intersection = src_tokens.intersection(tgt_tokens)
    union = src_tokens.union(tgt_tokens)

    if len(union) > 0 and (len(intersection) / len(union)) < 0.6:
        return False

    # Check if we can identify an error
    error_span, error_type = ErrorClassifier.find_error_span_and_type(src, tgt)
    if error_span is None:
        # If we can't identify an error, it's probably not grammar-only
        return False

    return True


print("Applying enhanced grammar-only filtering...")

# Apply filtering
valid_indices = []
for idx, row in tqdm(df.iterrows(), total=len(df)):
    if is_grammar_only_correction(row["input"], row["label"]):
        valid_indices.append(idx)

df = df.loc[valid_indices].reset_index(drop=True)
print(f"After filtering: {df.shape[0]} samples")


# =============================
# CREATE ANNOTATED DATASET
# =============================
def create_annotated_entry(src: str, tgt: str) -> dict:
    """Create an annotated entry with error information"""
    error_span, error_type = ErrorClassifier.find_error_span_and_type(src, tgt)

    # Fallback if classifier didn't find an error
    if error_span is None:
        # Find first different word
        src_words = src.split()
        tgt_words = tgt.split()
        min_len = min(len(src_words), len(tgt_words))
        for i in range(min_len):
            if src_words[i].lower() != tgt_words[i].lower():
                error_span = src_words[i]
                error_type = 'grammar'
                break

    # If still no error span, use the whole sentence
    if error_span is None:
        error_span = src
        error_type = 'grammar'

    return {
        "input": src,
        "output": tgt,
        "error_span": error_span,
        "error_type": error_type
    }


print("Creating annotated dataset...")

# Create annotated entries
annotated_data = []
for idx, row in tqdm(df.iterrows(), total=len(df)):
    entry = create_annotated_entry(row["input"], row["label"])
    annotated_data.append(entry)

# Convert to DataFrame for easier manipulation
annotated_df = pd.DataFrame(annotated_data)

# =============================
# SPLIT AND SAVE
# =============================
# Shuffle and sample
annotated_df = annotated_df.sample(frac=1, random_state=42).reset_index(drop=True)
if len(annotated_df) > TRAIN_SIZE:
    annotated_df = annotated_df.head(TRAIN_SIZE)

# Split train/val
val_size = int(len(annotated_df) * VAL_FRAC)
train_df = annotated_df.iloc[:-val_size]
val_df = annotated_df.iloc[-val_size:]

print(f"Train size: {len(train_df)}")
print(f"Val size: {len(val_df)}")

# =============================
# SAVE IN MULTIPLE FORMATS
# =============================
# 1. Save as JSONL (T5 format)
train_t5_path = os.path.join(OUTPUT_DIR, "t5_gec_train.jsonl")
val_t5_path = os.path.join(OUTPUT_DIR, "t5_gec_val.jsonl")

with open(train_t5_path, "w", encoding="utf-8") as f:
    for _, row in tqdm(train_df.iterrows(), total=len(train_df)):
        f.write(json.dumps({
            "input": "grammar: " + row["input"],
            "target": row["output"]
        }, ensure_ascii=False) + "\n")

with open(val_t5_path, "w", encoding="utf-8") as f:
    for _, row in tqdm(val_df.iterrows(), total=len(val_df)):
        f.write(json.dumps({
            "input": "grammar: " + row["input"],
            "target": row["output"]
        }, ensure_ascii=False) + "\n")

# 2. Save as annotated JSONL (with error info)
train_annotated_path = os.path.join(OUTPUT_DIR, "train.jsonl")
val_annotated_path = os.path.join(OUTPUT_DIR, "gec_val_annotated.jsonl")

with open(train_annotated_path, "w", encoding="utf-8") as f:
    for _, row in tqdm(train_df.iterrows(), total=len(train_df)):
        f.write(json.dumps({
            "input": row["input"],
            "output": row["output"],
            "error_span": row["error_span"],
            "error_type": row["error_type"]
        }, ensure_ascii=False) + "\n")

with open(val_annotated_path, "w", encoding="utf-8") as f:
    for _, row in tqdm(val_df.iterrows(), total=len(val_df)):
        f.write(json.dumps({
            "input": row["input"],
            "output": row["output"],
            "error_span": row["error_span"],
            "error_type": row["error_type"]
        }, ensure_ascii=False) + "\n")

# 3. Save as CSV for easy inspection
train_df.to_csv(os.path.join(OUTPUT_DIR, "gec_train_annotated.csv"), index=False)
val_df.to_csv(os.path.join(OUTPUT_DIR, "gec_val_annotated.csv"), index=False)

# =============================
# CREATE SAMPLE EXAMPLES FILE
# =============================
sample_examples = []
for i in range(min(20, len(train_df))):
    sample_examples.append({
        "input": train_df.iloc[i]["input"],
        "output": train_df.iloc[i]["output"],
        "error_span": train_df.iloc[i]["error_span"],
        "error_type": train_df.iloc[i]["error_type"]
    })

with open(os.path.join(OUTPUT_DIR, "sample_annotations.json"), "w", encoding="utf-8") as f:
    json.dump(sample_examples, f, indent=2, ensure_ascii=False)

# =============================
# PRINT STATISTICS
# =============================
print("\n" + "=" * 50)
print("DATASET STATISTICS")
print("=" * 50)
print(f"Total samples: {len(annotated_df)}")
print(f"Training samples: {len(train_df)}")
print(f"Validation samples: {len(val_df)}")

# Error type distribution
error_counts = annotated_df["error_type"].value_counts()
print("\nError Type Distribution:")
for error_type, count in error_counts.items():
    percentage = (count / len(annotated_df)) * 100
    print(f"  {error_type}: {count} ({percentage:.1f}%)")

# Show some examples
print("\n" + "=" * 50)
print("SAMPLE ANNOTATIONS")
print("=" * 50)
for i in range(min(5, len(train_df))):
    print(f"\nExample {i + 1}:")
    print(f"  Input: {train_df.iloc[i]['input']}")
    print(f"  Output: {train_df.iloc[i]['output']}")
    print(f"  Error Span: '{train_df.iloc[i]['error_span']}'")
    print(f"  Error Type: {train_df.iloc[i]['error_type']}")

# Save statistics
stats = {
    "total_samples": len(annotated_df),
    "train_samples": len(train_df),
    "val_samples": len(val_df),
    "error_type_distribution": error_counts.to_dict(),
    "files_created": [
        "t5_gec_train.jsonl",
        "t5_gec_val.jsonl",
        "train.jsonl",
        "gec_val_annotated.jsonl",
        "gec_train_annotated.csv",
        "gec_val_annotated.csv",
        "sample_annotations.json"
    ]
}

with open(os.path.join(OUTPUT_DIR, "dataset_stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)

print("\n" + "=" * 50)
print("✅ DATASET CREATION COMPLETE")
print("=" * 50)
print(f"Files saved to: {OUTPUT_DIR}")
print("\nFormats created:")
print("  1. T5 format (grammar: <sentence> -> corrected)")
print("  2. Annotated format (with error spans and types)")
print("  3. CSV format (for easy inspection)")
print("  4. Sample annotations (for verification)")