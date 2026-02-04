#!/usr/bin/env python3
"""
Dataset Preprocessing Pipeline for Grammar Correction
Processes existing TSV files for T5 fine-tuning
"""

import os
import sys
import json
import time
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import logging
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter
from difflib import SequenceMatcher
from tqdm.auto import tqdm

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('dataset_preprocessing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION - HARDCODED VALUES
# ============================================================================

@dataclass
class PreprocessingConfig:
    """Configuration for dataset preprocessing"""

    # Paths - MODIFY THESE AS NEEDED
    input_dir: str = "./dataset"  # Directory containing TSV files
    output_dir: str = "./t5_ready_data"

    # Processing settings - MODIFY THESE AS NEEDED
    max_samples: Optional[int] = 300000
    max_sentence_length: int = 50
    min_sentence_length: int = 3
    train_size: int = 150000
    val_frac: float = 0.05
    test_frac: float = 0.05

    # Grammar filtering - MODIFY THESE AS NEEDED
    min_similarity: float = 0.5
    max_similarity: float = 0.98

    # Parallel processing - MODIFY THESE AS NEEDED
    num_workers: int = max(1, mp.cpu_count() - 1)
    batch_size: int = 1000

    # Random seed - MODIFY THIS AS NEEDED
    seed: int = 42

    def __post_init__(self):
        """Create output directory after initialization"""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

# ============================================================================
# TEXT CLEANING AND PREPROCESSING
# ============================================================================

class TextCleaner:
    """Text cleaning and normalization utilities"""

    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text"""
        if not isinstance(text, str):
            text = str(text)

        text = text.strip()

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)

        # Fix punctuation spacing
        text = re.sub(r"\s+([?.!,;:])", r"\1", text)

        # Fix contractions spacing
        contractions = [
            (r"\s+n't", "n't"),
            (r"\s+'ll", "'ll"),
            (r"\s+'s", "'s"),
            (r"\s+'re", "'re"),
            (r"\s+'ve", "'ve"),
            (r"\s+'d", "'d"),
            (r"\s+'m", "'m"),
            (r"\s+'t", "'t")  # for don't, can't, etc.
        ]

        for pattern, replacement in contractions:
            text = re.sub(pattern, replacement, text)

        # Remove multiple punctuation
        text = re.sub(r"([!?.])\1+", r"\1", text)

        return text.strip()

    @staticmethod
    def decontractions(text: str) -> str:
        """Expand contractions"""
        contractions = {
            "don't": "do not",
            "doesn't": "does not",
            "didn't": "did not",
            "can't": "cannot",
            "won't": "will not",
            "shouldn't": "should not",
            "wouldn't": "would not",
            "couldn't": "could not",
            "i'm": "i am",
            "you're": "you are",
            "he's": "he is",
            "she's": "she is",
            "it's": "it is",
            "we're": "we are",
            "they're": "they are",
            "i've": "i have",
            "you've": "you have",
            "we've": "we have",
            "they've": "they have",
            "i'll": "i will",
            "you'll": "you will",
            "he'll": "he will",
            "she'll": "she will",
            "it'll": "it will",
            "we'll": "we will",
            "they'll": "they will",
            "i'd": "i would",
            "you'd": "you would",
            "he'd": "he would",
            "she'd": "she would",
            "it'd": "it would",
            "we'd": "we would",
            "they'd": "they would"
        }

        for contraction, expansion in contractions.items():
            text = re.sub(rf"\b{contraction}\b", expansion, text, flags=re.IGNORECASE)

        return text

    @staticmethod
    def remove_special_chars(text: str) -> str:
        """Remove special characters while preserving punctuation"""
        # Keep letters, numbers, and basic punctuation
        text = re.sub(r"[^a-zA-Z0-9\s.,!?;:'\"-]", "", text)
        return text

    @staticmethod
    def normalize_punctuation(text: str) -> str:
        """Normalize punctuation"""
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        # Remove spaces before punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        # Add space after punctuation if not followed by space
        text = re.sub(r'([.,!?;:])([^\s])', r'\1 \2', text)
        return text.strip()

# ============================================================================
# GRAMMAR ERROR DETECTION
# ============================================================================

class GrammarErrorDetector:
    """Detect and classify grammar errors in sentence pairs"""

    def __init__(self):
        # Common grammar error patterns
        self.patterns = [
            # Subject-verb agreement
            (r'\b(I|you|we|they)\s+(is|was|has)\b', 'subject_verb_agreement'),
            (r'\b(he|she|it|this|that)\s+(are|were|have)\b', 'subject_verb_agreement'),
            (r'\b(everyone|everybody|someone|somebody)\s+(are|were)\b', 'subject_verb_agreement'),

            # Articles
            (r'\ba\s+[aeiouAEIOU]\w+\b', 'article'),
            (r'\ban\s+[^aeiouAEIOU\s]\w+\b', 'article'),
            (r'\bthe\s+(a|an)\b', 'article'),

            # Tense errors
            (r'\b(go|goes)\s+.*\s+(yesterday|last\s+\w+|ago)\b', 'tense'),
            (r'\b(went|did)\s+.*\s+(tomorrow|next\s+\w+|now)\b', 'tense'),
            (r'\bwill\s+.*\s+(yesterday|last\s+\w+|ago)\b', 'tense'),

            # Plural/singular
            (r'\b(many|few|several|both)\s+[a-z]+(?<!s)\b', 'plural_singular'),
            (r'\b(each|every|this|that)\s+[a-z]+s\b', 'plural_singular'),
            (r'\ball\s+of\s+the\s+[a-z]+(?<!s)\b', 'plural_singular'),

            # Preposition errors
            (r'\b(at|on)\s+(the\s+)?morning\b', 'preposition'),
            (r'\b(in)\s+Monday\b', 'preposition'),
            (r'\bdepend\s+(of|from)\b', 'preposition'),

            # Missing words
            (r'\b(I|you|he|she|it|we|they)\s+going\b', 'missing_word'),
            (r'\bto\s+store\b', 'missing_article'),
            (r'\blisten\s+music\b', 'missing_preposition'),

            # Double negatives
            (r'\bdoesn\'t\s+have\s+no\b', 'double_negative'),
            (r'\bcan\'t\s+never\b', 'double_negative'),

            # Wrong word order
            (r'\balways\s+(is|are|was|were)\b', 'word_order'),
            (r'\balmost\s+(is|are|was|were)\b', 'word_order'),

            # Spelling/common errors
            (r'\b(dont|doesnt|wasnt|isnt)\b', 'contraction'),
            (r'\b(childrens|fishes|deers)\b', 'plural_form'),
            (r'\b(recieve|seperate|definately)\b', 'spelling'),
        ]

        # Verb forms for tense detection
        self.verb_groups = [
            {'go', 'went', 'going', 'gone'},
            {'do', 'did', 'does', 'done', 'doing'},
            {'see', 'saw', 'seen', 'seeing'},
            {'eat', 'ate', 'eaten', 'eating'},
            {'run', 'ran', 'running'},
            {'buy', 'bought', 'buying'},
            {'have', 'had', 'has', 'having'},
            {'be', 'am', 'is', 'are', 'was', 'were', 'been', 'being'},
            {'make', 'made', 'making'},
            {'take', 'took', 'taken', 'taking'},
            {'come', 'came', 'coming'},
            {'get', 'got', 'gotten', 'getting'},
        ]

        # Common spelling corrections
        self.spelling_corrections = {
            'dont': "don't",
            'doesnt': "doesn't",
            'wasnt': "wasn't",
            'isnt': "isn't",
            'arent': "aren't",
            'werent': "weren't",
            'havent': "haven't",
            'hasnt': "hasn't",
            'hadnt': "hadn't",
            'wont': "won't",
            'wouldnt': "wouldn't",
            'couldnt': "couldn't",
            'shouldnt': "shouldn't",
            'childrens': 'children',
            'fishes': 'fish',
            'deers': 'deer',
            'recieve': 'receive',
            'seperate': 'separate',
            'definately': 'definitely',
            'occured': 'occurred',
            'begining': 'beginning',
            'occassion': 'occasion',
        }

        # Verb agreement pairs
        self.verb_pairs = {
            ('is', 'are'), ('are', 'is'),
            ('was', 'were'), ('were', 'was'),
            ('has', 'have'), ('have', 'has'),
            ('does', 'do'), ('do', 'does'),
        }

    def is_grammar_correction(self, src: str, tgt: str, min_similarity: float = 0.5, max_similarity: float = 0.98) -> bool:
        """Determine if the correction is grammar-related"""
        # Clean texts
        src_clean = src.lower().strip()
        tgt_clean = tgt.lower().strip()

        # Check if sentences are identical
        if src_clean == tgt_clean:
            return False

        # Check similarity
        similarity = SequenceMatcher(None, src_clean, tgt_clean).ratio()
        if similarity < min_similarity or similarity > max_similarity:
            return False

        # Check for known grammar patterns in source
        for pattern, _ in self.patterns:
            if re.search(pattern, src_clean, re.IGNORECASE):
                return True

        # Check word-level differences
        src_words = src_clean.split()
        tgt_words = tgt_clean.split()

        # Find first different word
        min_len = min(len(src_words), len(tgt_words))
        for i in range(min_len):
            if src_words[i] != tgt_words[i]:
                if self._is_grammar_word_pair(src_words[i], tgt_words[i]):
                    return True

        # Check for additions/deletions that look like grammar fixes
        if abs(len(src_words) - len(tgt_words)) <= 2:  # Small changes
            # Check if it's adding articles, prepositions, etc.
            added_words = set(tgt_words) - set(src_words)
            deleted_words = set(src_words) - set(tgt_words)

            grammar_words = {'a', 'an', 'the', 'to', 'in', 'on', 'at', 'of', 'for', 'with'}
            if added_words & grammar_words or deleted_words & grammar_words:
                return True

        return False

    def _is_grammar_word_pair(self, src_word: str, tgt_word: str) -> bool:
        """Check if word pair represents a grammar correction"""
        src_lower = src_word.lower()
        tgt_lower = tgt_word.lower()

        # Check spelling corrections
        if src_lower in self.spelling_corrections:
            return True

        # Check verb forms (tense)
        for group in self.verb_groups:
            if src_lower in group and tgt_lower in group:
                return True

        # Check articles
        if {src_lower, tgt_lower} & {'a', 'an', 'the'}:
            return True

        # Check verb agreement
        if (src_lower, tgt_lower) in self.verb_pairs:
            return True

        # Check plural/singular
        if (src_lower.endswith('s') and not tgt_lower.endswith('s')) or \
                (not src_lower.endswith('s') and tgt_lower.endswith('s')):
            return True

        # Check adjective/adverb (good/well, quick/quickly)
        adverb_pairs = {('good', 'well'), ('quick', 'quickly'), ('slow', 'slowly')}
        if (src_lower, tgt_lower) in adverb_pairs or (tgt_lower, src_lower) in adverb_pairs:
            return True

        # Check prepositions
        prepositions = {'in', 'on', 'at', 'to', 'for', 'with', 'by', 'of', 'from'}
        if src_lower in prepositions or tgt_lower in prepositions:
            return True

        return False

    def get_error_type(self, src: str, tgt: str) -> str:
        """Classify the grammar error type"""
        src_lower = src.lower()

        # Check patterns
        for pattern, error_type in self.patterns:
            if re.search(pattern, src_lower, re.IGNORECASE):
                return error_type

        # Check word-level differences
        src_words = src_lower.split()
        tgt_words = tgt.lower().split()

        min_len = min(len(src_words), len(tgt_words))
        for i in range(min_len):
            if src_words[i] != tgt_words[i]:
                src_word = src_words[i]
                tgt_word = tgt_words[i]

                # Spelling
                if src_word in self.spelling_corrections:
                    return 'spelling'

                # Verb forms
                for group in self.verb_groups:
                    if src_word in group and tgt_word in group:
                        return 'tense'

                # Articles
                if src_word in ['a', 'an', 'the'] or tgt_word in ['a', 'an', 'the']:
                    return 'article'

                # Verb agreement
                if (src_word, tgt_word) in self.verb_pairs:
                    return 'subject_verb_agreement'

                # Adjective/adverb
                if (src_word == 'good' and tgt_word == 'well') or \
                        (src_word == 'well' and tgt_word == 'good'):
                    return 'word_form'

                # Prepositions
                prepositions = {'in', 'on', 'at', 'to', 'for', 'with', 'by', 'of', 'from'}
                if src_word in prepositions or tgt_word in prepositions:
                    return 'preposition'

        return 'other_grammar'

# ============================================================================
# DATASET PROCESSING PIPELINE
# ============================================================================

class DatasetProcessor:
    """Main pipeline for processing datasets"""

    def __init__(self, config: PreprocessingConfig):
        self.config = config
        self.cleaner = TextCleaner()
        self.error_detector = GrammarErrorDetector()
        self.stats = {
            'total_processed': 0,
            'valid_grammar': 0,
            'filtered_too_short': 0,
            'filtered_too_long': 0,
            'filtered_not_grammar': 0,
            'error_types': Counter()
        }

    def load_tsv_data(self, file_path: str) -> pd.DataFrame:
        """Load data from TSV file"""
        logger.info(f"Loading data from {file_path}")

        try:
            # Try different reading strategies
            try:
                df = pd.read_csv(
                    file_path,
                    sep='\t',
                    names=['input', 'label'],
                    nrows=self.config.max_samples,
                    encoding='utf-8',
                    on_bad_lines='skip',
                    quoting=3  # QUOTE_NONE
                )
            except:
                df = pd.read_csv(
                    file_path,
                    sep='\t',
                    names=['input', 'label'],
                    nrows=self.config.max_samples,
                    encoding='latin-1',
                    on_bad_lines='skip'
                )

            logger.info(f"✓ Loaded {len(df):,} samples")
            return df

        except Exception as e:
            logger.error(f"❌ Failed to load {file_path}: {e}")
            return pd.DataFrame()

    def find_tsv_files(self, directory: str) -> List[str]:
        """Find all TSV files in directory"""
        tsv_files = []
        for ext in ['*.tsv', '*.tsv.gz', '*.tsv.bz2']:
            tsv_files.extend(list(Path(directory).glob(ext)))

        # Also check for files with numbers in name (common in C4 dataset)
        for file in Path(directory).iterdir():
            if file.is_file() and ('tsv' in file.name.lower() or '00000' in file.name):
                tsv_files.append(str(file))

        # Remove duplicates and sort
        tsv_files = sorted(list(set(tsv_files)))
        logger.info(f"Found {len(tsv_files)} TSV files: {[Path(f).name for f in tsv_files[:5]]}{'...' if len(tsv_files) > 5 else ''}")
        return tsv_files

    def process_file(self, file_path: str) -> pd.DataFrame:
        """Process a single TSV file"""
        logger.info(f"Processing {Path(file_path).name}")

        df = self.load_tsv_data(file_path)
        if df.empty:
            return pd.DataFrame()

        # Clean text
        df['input'] = df['input'].apply(self.cleaner.clean_text)
        df['label'] = df['label'].apply(self.cleaner.clean_text)

        # Remove empty rows
        df = df.dropna()
        df = df[(df['input'].str.strip() != '') & (df['label'].str.strip() != '')]

        # Filter by length
        df['input_len'] = df['input'].apply(lambda x: len(x.split()))
        df['label_len'] = df['label'].apply(lambda x: len(x.split()))

        initial_len = len(df)
        df = df[
            (df['input_len'] >= self.config.min_sentence_length) &
            (df['input_len'] <= self.config.max_sentence_length) &
            (df['label_len'] >= self.config.min_sentence_length) &
            (df['label_len'] <= self.config.max_sentence_length)
            ]

        self.stats['filtered_too_short'] += (df['input_len'] < self.config.min_sentence_length).sum()
        self.stats['filtered_too_long'] += (df['input_len'] > self.config.max_sentence_length).sum()

        logger.info(f"  After length filtering: {len(df):,} samples ({initial_len - len(df):,} removed)")

        # Detect grammar corrections
        valid_indices = []
        error_types = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Detecting grammar errors", leave=False):
            if self.error_detector.is_grammar_correction(
                    row['input'],
                    row['label'],
                    self.config.min_similarity,
                    self.config.max_similarity
            ):
                valid_indices.append(idx)
                error_type = self.error_detector.get_error_type(row['input'], row['label'])
                error_types.append(error_type)
                self.stats['error_types'][error_type] += 1

        df_filtered = df.loc[valid_indices].copy()
        df_filtered['error_type'] = error_types

        self.stats['total_processed'] += len(df)
        self.stats['valid_grammar'] += len(df_filtered)
        self.stats['filtered_not_grammar'] += len(df) - len(df_filtered)

        logger.info(f"  Grammar corrections: {len(df_filtered):,} samples")

        return df_filtered[['input', 'label', 'error_type']]

    def process_all_files(self, input_dir: str) -> pd.DataFrame:
        """Process all TSV files in directory"""
        tsv_files = self.find_tsv_files(input_dir)

        if not tsv_files:
            logger.error(f"No TSV files found in {input_dir}")
            return pd.DataFrame()

        all_data = []

        # Process files in parallel
        with ThreadPoolExecutor(max_workers=self.config.num_workers) as executor:
            futures = []
            for file_path in tsv_files:
                futures.append(executor.submit(self.process_file, str(file_path)))

            for future in tqdm(futures, desc="Processing files"):
                result = future.result()
                if not result.empty:
                    all_data.append(result)

        if not all_data:
            logger.error("No data processed")
            return pd.DataFrame()

        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=True)

        # Remove duplicates
        initial_len = len(combined_df)
        combined_df = combined_df.drop_duplicates(subset=['input', 'label'])
        logger.info(f"Removed {initial_len - len(combined_df):,} duplicates")

        # Shuffle
        combined_df = combined_df.sample(frac=1, random_state=self.config.seed).reset_index(drop=True)

        # Limit total samples
        if self.config.max_samples and len(combined_df) > self.config.max_samples:
            combined_df = combined_df.head(self.config.max_samples)
            logger.info(f"Limited to {self.config.max_samples:,} samples")

        return combined_df

    def create_splits(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Create train/val/test splits"""
        logger.info("Creating dataset splits...")

        # Calculate split sizes
        val_size = int(len(df) * self.config.val_frac)
        test_size = int(len(df) * self.config.test_frac)

        # Split
        test_df = df.iloc[-test_size:]
        temp_df = df.iloc[:-test_size]
        val_df = temp_df.iloc[-val_size:]
        train_df = temp_df.iloc[:-val_size]

        # Ensure train doesn't exceed train_size
        if self.config.train_size and len(train_df) > self.config.train_size:
            train_df = train_df.head(self.config.train_size)

        logger.info(f"  Train: {len(train_df):,} samples")
        logger.info(f"  Validation: {len(val_df):,} samples")
        logger.info(f"  Test: {len(test_df):,} samples")

        return train_df, val_df, test_df

    def save_datasets(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
        """Save datasets in T5-ready format"""
        logger.info("Saving datasets...")

        def save_split(df, name):
            # Save as JSONL for T5
            jsonl_path = os.path.join(self.config.output_dir, f"{name}.jsonl")
            with open(jsonl_path, 'w', encoding='utf-8') as f:
                for _, row in df.iterrows():
                    f.write(json.dumps({
                        "input": f"grammar: {row['input']}",
                        "target": row['label']
                    }, ensure_ascii=False) + '\n')

            # Save annotated version
            annotated_path = os.path.join(self.config.output_dir, f"{name}_annotated.jsonl")
            with open(annotated_path, 'w', encoding='utf-8') as f:
                for _, row in df.iterrows():
                    f.write(json.dumps({
                        "input": row['input'],
                        "output": row['label'],
                        "error_type": row['error_type']
                    }, ensure_ascii=False) + '\n')

            # Save as CSV for inspection
            csv_path = os.path.join(self.config.output_dir, f"{name}.csv")
            df.to_csv(csv_path, index=False)

            logger.info(f"  ✓ Saved {name}: {len(df):,} samples")
            return jsonl_path

        # Save splits
        train_path = save_split(train_df, "train")
        val_path = save_split(val_df, "val")
        test_path = save_split(test_df, "test")

        # Save statistics
        self.save_statistics(train_df, val_df, test_df)

        return train_path, val_path, test_path

    def save_statistics(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
        """Save processing statistics"""
        stats = {
            'processing': dict(self.stats),
            'splits': {
                'train': len(train_df),
                'validation': len(val_df),
                'test': len(test_df),
                'total': len(train_df) + len(val_df) + len(test_df)
            },
            'error_distribution': dict(self.stats['error_types']),
            'config': {
                'max_samples': self.config.max_samples,
                'max_sentence_length': self.config.max_sentence_length,
                'min_sentence_length': self.config.min_sentence_length,
                'train_size': self.config.train_size,
                'val_frac': self.config.val_frac,
                'test_frac': self.config.test_frac,
                'min_similarity': self.config.min_similarity,
                'max_similarity': self.config.max_similarity,
            },
            'files': {
                'train_jsonl': os.path.join(self.config.output_dir, "train.jsonl"),
                'val_jsonl': os.path.join(self.config.output_dir, "val.jsonl"),
                'test_jsonl': os.path.join(self.config.output_dir, "test.jsonl"),
                'train_csv': os.path.join(self.config.output_dir, "train.csv"),
                'val_csv': os.path.join(self.config.output_dir, "val.csv"),
                'test_csv': os.path.join(self.config.output_dir, "test.csv"),
            }
        }

        # Add percentages
        total_errors = sum(stats['error_distribution'].values())
        if total_errors > 0:
            stats['error_percentages'] = {
                k: (v / total_errors) * 100
                for k, v in stats['error_distribution'].items()
            }

        # Save to file
        stats_path = os.path.join(self.config.output_dir, "dataset_statistics.json")
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        # Print summary
        logger.info("\n" + "="*60)
        logger.info("DATASET STATISTICS")
        logger.info("="*60)
        logger.info(f"Total processed: {self.stats['total_processed']:,}")
        logger.info(f"Valid grammar: {self.stats['valid_grammar']:,}")
        logger.info(f"Filtered (not grammar): {self.stats['filtered_not_grammar']:,}")
        logger.info(f"Filtered (length): {self.stats['filtered_too_short'] + self.stats['filtered_too_long']:,}")
        logger.info(f"\nError distribution:")
        for error_type, count in self.stats['error_types'].most_common():
            percentage = (count / self.stats['valid_grammar']) * 100 if self.stats['valid_grammar'] > 0 else 0
            logger.info(f"  {error_type}: {count:,} ({percentage:.1f}%)")
        logger.info(f"\nOutput directory: {self.config.output_dir}")
        logger.info("="*60)

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""

    # ========================================================================
    # HARDCODED CONFIGURATION - EDIT THESE VALUES AS NEEDED
    # ========================================================================
    INPUT_DIR = "./dataset"           # Directory containing TSV files
    OUTPUT_DIR = "./t5_ready_data"     # Output directory for processed data
    MAX_SAMPLES = 300000               # Maximum number of samples to process
    TRAIN_SIZE = 150000                # Maximum training samples
    MAX_LENGTH = 50                    # Maximum sentence length in words
    MIN_LENGTH = 3                     # Minimum sentence length in words
    VAL_FRAC = 0.05                    # Validation fraction (0-1)
    TEST_FRAC = 0.05                   # Test fraction (0-1)
    NUM_WORKERS = None                 # Number of parallel workers (None = auto)
    SEED = 42                          # Random seed
    # ========================================================================

    # Initialize configuration
    config = PreprocessingConfig(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        max_samples=MAX_SAMPLES,
        train_size=TRAIN_SIZE,
        max_sentence_length=MAX_LENGTH,
        min_sentence_length=MIN_LENGTH,
        val_frac=VAL_FRAC,
        test_frac=TEST_FRAC,
        seed=SEED
    )

    if NUM_WORKERS:
        config.num_workers = NUM_WORKERS

    logger.info("="*60)
    logger.info("GRAMMAR CORRECTION DATASET PREPROCESSOR")
    logger.info("="*60)
    logger.info(f"Input directory: {INPUT_DIR}")
    logger.info(f"Output directory: {OUTPUT_DIR}")
    logger.info(f"Max samples: {MAX_SAMPLES:,}")
    logger.info(f"Train size: {TRAIN_SIZE:,}")
    logger.info(f"Max sentence length: {MAX_LENGTH} words")
    logger.info(f"Min sentence length: {MIN_LENGTH} words")
    logger.info(f"Validation fraction: {VAL_FRAC}")
    logger.info(f"Test fraction: {TEST_FRAC}")
    logger.info(f"Workers: {config.num_workers}")
    logger.info(f"Random seed: {SEED}")
    logger.info("="*60)

    # Check input directory exists
    if not os.path.exists(INPUT_DIR):
        logger.error(f"Input directory does not exist: {INPUT_DIR}")
        return 1

    # Process dataset
    logger.info("Processing dataset...")
    processor = DatasetProcessor(config)

    # Find and process TSV files
    df = processor.process_all_files(INPUT_DIR)

    if df.empty:
        logger.error("No data processed")
        return 1

    # Create splits
    train_df, val_df, test_df = processor.create_splits(df)

    # Save datasets
    # Save datasets
    processor.save_datasets(train_df, val_df, test_df)

    logger.info("="*60)
    logger.info("✓ PREPROCESSING COMPLETE")
    logger.info("="*60)
    logger.info(f"Dataset ready for T5 fine-tuning in: {OUTPUT_DIR}")
    logger.info(f"Files created:")
    logger.info(f"  - train.jsonl: Training data for T5")
    logger.info(f"  - val.jsonl: Validation data")
    logger.info(f"  - test.jsonl: Test data")
    logger.info(f"  - *_annotated.jsonl: Annotated versions with error types")
    logger.info(f"  - *.csv: CSV versions for inspection")
    logger.info(f"  - dataset_statistics.json: Processing statistics")

    return 0

if __name__ == "__main__":
    sys.exit(main())