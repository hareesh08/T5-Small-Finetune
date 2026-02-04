#!/usr/bin/env python3
"""
Grammar correction dataset preprocessor
Processes TSV files and creates JSONL files for T5 fine-tuning
"""

import os
import sys
import json
import time
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import logging
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import numpy as np
from collections import Counter
from difflib import SequenceMatcher
from tqdm.auto import tqdm

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('grammar_preprocessing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class GrammarPreprocessingConfig:
    """Configuration for grammar dataset preprocessing"""
    
    # Paths
    input_dir: str = "./dataset"
    output_dir: str = "./processed_data"
    
    # Processing settings
    max_samples: Optional[int] = 200000
    max_sentence_length: int = 50
    min_sentence_length: int = 3
    train_size: int = 120000
    val_frac: float = 0.1
    test_frac: float = 0.1
    
    # Grammar filtering
    min_similarity: float = 0.5
    max_similarity: float = 0.98
    
    # Parallel processing
    num_workers: int = max(1, mp.cpu_count() - 1)
    batch_size: int = 1000
    
    # Random seed
    seed: int = 42
    
    def __post_init__(self):
        """Create output directory"""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)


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
            (r"\s+'t", "'t")
        ]
        
        for pattern, replacement in contractions:
            text = re.sub(pattern, replacement, text)
        
        # Remove multiple punctuation
        text = re.sub(r"([!?.])\1+", r"\1", text)
        
        return text.strip()
    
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


class GrammarErrorDetector:
    """Detect and classify grammar errors in sentence pairs"""
    
    def __init__(self):
        # Common grammar error patterns
        self.patterns = [
            # Subject-verb agreement
            (r'\b(I|you|we|they)\s+(is|was|has)\b', 'subject_verb_agreement'),
            (r'\b(he|she|it|this|that)\s+(are|were|have)\b', 'subject_verb_agreement'),
            
            # Articles
            (r'\ba\s+[aeiouAEIOU]\w+\b', 'article'),
            (r'\ban\s+[^aeiouAEIOU\s]\w+\b', 'article'),
            
            # Tense errors
            (r'\b(go|goes)\s+.*\s+(yesterday|last\s+\w+|ago)\b', 'tense'),
            (r'\bwill\s+.*\s+(yesterday|last\s+\w+|ago)\b', 'tense'),
            
            # Missing words
            (r'\b(I|you|he|she|it|we|they)\s+going\b', 'missing_word'),
            (r'\bto\s+store\b', 'missing_article'),
            
            # Spelling/common errors
            (r'\b(dont|doesnt|wasnt|isnt)\b', 'contraction'),
        ]
        
        # Spelling corrections
        self.spelling_corrections = {
            'dont': "don't",
            'doesnt': "doesn't",
            'wasnt': "wasn't",
            'isnt': "isn't",
            'arent': "aren't",
            'werent': "weren't",
            'havent': "haven't",
            'hasnt': "hasn't",
            'wont': "won't",
            'wouldnt': "wouldn't",
            'couldnt': "couldn't",
            'shouldnt': "shouldn't",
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
        
        # Check for grammar word changes
        if abs(len(src_words) - len(tgt_words)) <= 2:  # Small changes
            added_words = set(tgt_words) - set(src_words)
            deleted_words = set(src_words) - set(tgt_words)
            
            grammar_words = {'a', 'an', 'the', 'to', 'in', 'on', 'at', 'of', 'for', 'with'}
            if added_words & grammar_words or deleted_words & grammar_words:
                return True
        
        return False
    
    def get_error_type(self, src: str, tgt: str) -> str:
        """Classify the grammar error type"""
        src_lower = src.lower()
        
        # Check patterns
        for pattern, error_type in self.patterns:
            if re.search(pattern, src_lower, re.IGNORECASE):
                return error_type
        
        return 'other_grammar'


class GrammarDatasetProcessor:
    """Main pipeline for processing grammar correction datasets"""
    
    def __init__(self, config: GrammarPreprocessingConfig):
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
    
    def find_tsv_files(self, directory: str) -> List[str]:
        """Find all TSV files in directory"""
        tsv_files = []
        
        # Look for TSV files
        for ext in ['*.tsv', '*.tsv.gz', '*.tsv.bz2']:
            tsv_files.extend(list(Path(directory).glob(ext)))
        
        # Look in subdirectories
        for subdir in Path(directory).iterdir():
            if subdir.is_dir():
                for ext in ['*.tsv', '*.tsv.gz', '*.tsv.bz2']:
                    tsv_files.extend(list(subdir.glob(ext)))
        
        # Also check for files with numbers (common in C4 dataset)
        for file in Path(directory).rglob("*"):
            if file.is_file() and ('tsv' in file.name.lower() or '00000' in file.name):
                tsv_files.append(file)
        
        # Remove duplicates and sort
        tsv_files = sorted(list(set(str(f) for f in tsv_files)))
        logger.info(f"Found {len(tsv_files)} TSV files")
        
        return tsv_files
    
    def load_tsv_data(self, file_path: str) -> pd.DataFrame:
        """Load data from TSV file"""
        try:
            # Try different reading strategies
            try:
                df = pd.read_csv(
                    file_path,
                    sep='\t',
                    names=['input', 'target'],
                    nrows=self.config.max_samples,
                    encoding='utf-8',
                    on_bad_lines='skip',
                    quoting=3  # QUOTE_NONE
                )
            except:
                df = pd.read_csv(
                    file_path,
                    sep='\t',
                    names=['input', 'target'],
                    nrows=self.config.max_samples,
                    encoding='latin-1',
                    on_bad_lines='skip'
                )
            
            logger.info(f"✓ Loaded {len(df):,} samples from {Path(file_path).name}")
            return df
            
        except Exception as e:
            logger.error(f"❌ Failed to load {file_path}: {e}")
            return pd.DataFrame()
    
    def process_file(self, file_path: str) -> pd.DataFrame:
        """Process a single TSV file"""
        df = self.load_tsv_data(file_path)
        if df.empty:
            return pd.DataFrame()
        
        # Clean text
        df['input'] = df['input'].apply(self.cleaner.clean_text)
        df['target'] = df['target'].apply(self.cleaner.clean_text)
        
        # Remove empty rows
        df = df.dropna()
        df = df[(df['input'].str.strip() != '') & (df['target'].str.strip() != '')]
        
        # Filter by length
        df['input_len'] = df['input'].apply(lambda x: len(x.split()))
        df['target_len'] = df['target'].apply(lambda x: len(x.split()))
        
        df = df[
            (df['input_len'] >= self.config.min_sentence_length) &
            (df['input_len'] <= self.config.max_sentence_length) &
            (df['target_len'] >= self.config.min_sentence_length) &
            (df['target_len'] <= self.config.max_sentence_length)
        ]
        
        # Detect grammar corrections
        valid_indices = []
        error_types = []
        
        for idx, row in df.iterrows():
            if self.error_detector.is_grammar_correction(
                row['input'],
                row['target'],
                self.config.min_similarity,
                self.config.max_similarity
            ):
                valid_indices.append(idx)
                error_type = self.error_detector.get_error_type(row['input'], row['target'])
                error_types.append(error_type)
                self.stats['error_types'][error_type] += 1
        
        df_filtered = df.loc[valid_indices].copy()
        if not df_filtered.empty:
            df_filtered['error_type'] = error_types
        
        self.stats['total_processed'] += len(df)
        self.stats['valid_grammar'] += len(df_filtered)
        self.stats['filtered_not_grammar'] += len(df) - len(df_filtered)
        
        return df_filtered[['input', 'target', 'error_type']] if not df_filtered.empty else pd.DataFrame()
    
    def process_all_files(self) -> pd.DataFrame:
        """Process all TSV files in input directory"""
        tsv_files = self.find_tsv_files(self.config.input_dir)
        
        if not tsv_files:
            logger.error(f"No TSV files found in {self.config.input_dir}")
            return pd.DataFrame()
        
        all_data = []
        
        # Process files
        for file_path in tqdm(tsv_files, desc="Processing files"):
            result = self.process_file(file_path)
            if not result.empty:
                all_data.append(result)
        
        if not all_data:
            logger.error("No data processed")
            return pd.DataFrame()
        
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Remove duplicates
        initial_len = len(combined_df)
        combined_df = combined_df.drop_duplicates(subset=['input', 'target'])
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
        test_df = df.iloc[-test_size:] if test_size > 0 else pd.DataFrame()
        temp_df = df.iloc[:-test_size] if test_size > 0 else df
        val_df = temp_df.iloc[-val_size:] if val_size > 0 else pd.DataFrame()
        train_df = temp_df.iloc[:-val_size] if val_size > 0 else temp_df
        
        # Ensure train doesn't exceed train_size
        if self.config.train_size and len(train_df) > self.config.train_size:
            train_df = train_df.head(self.config.train_size)
        
        logger.info(f"  Train: {len(train_df):,} samples")
        logger.info(f"  Validation: {len(val_df):,} samples")
        logger.info(f"  Test: {len(test_df):,} samples")
        
        return train_df, val_df, test_df
    
    def save_datasets(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
        """Save datasets in T5-ready JSONL format"""
        logger.info("Saving datasets...")
        
        def save_split(df, name):
            if df.empty:
                logger.warning(f"Skipping empty {name} split")
                return None
                
            # Save as JSONL for T5
            jsonl_path = os.path.join(self.config.output_dir, f"t5_gec_{name}.jsonl")
            with open(jsonl_path, 'w', encoding='utf-8') as f:
                for _, row in df.iterrows():
                    f.write(json.dumps({
                        "input": f"grammar: {row['input']}",
                        "target": row['target']
                    }, ensure_ascii=False) + '\n')
            
            # Save annotated version
            annotated_path = os.path.join(self.config.output_dir, f"t5_gec_{name}_annotated.jsonl")
            with open(annotated_path, 'w', encoding='utf-8') as f:
                for _, row in df.iterrows():
                    f.write(json.dumps({
                        "input": row['input'],
                        "target": row['target'],
                        "error_type": row['error_type']
                    }, ensure_ascii=False) + '\n')
            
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
            }
        }
        
        # Save to file
        stats_path = os.path.join(self.config.output_dir, "dataset_stats.json")
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        # Print summary
        logger.info("\n" + "="*60)
        logger.info("PREPROCESSING STATISTICS")
        logger.info("="*60)
        logger.info(f"Total processed: {self.stats['total_processed']:,}")
        logger.info(f"Valid grammar: {self.stats['valid_grammar']:,}")
        logger.info(f"Filtered (not grammar): {self.stats['filtered_not_grammar']:,}")
        logger.info(f"\nError distribution:")
        for error_type, count in self.stats['error_types'].most_common():
            percentage = (count / self.stats['valid_grammar']) * 100 if self.stats['valid_grammar'] > 0 else 0
            logger.info(f"  {error_type}: {count:,} ({percentage:.1f}%)")
        logger.info(f"\nOutput directory: {self.config.output_dir}")
        logger.info("="*60)


def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Preprocess grammar correction dataset")
    parser.add_argument("--input-dir", type=str, default="./dataset",
                        help="Input directory with TSV files")
    parser.add_argument("--output-dir", type=str, default="./processed_data",
                        help="Output directory for processed data")
    parser.add_argument("--max-samples", type=int, default=200000,
                        help="Maximum number of samples to process")
    parser.add_argument("--train-size", type=int, default=120000,
                        help="Maximum training samples")
    parser.add_argument("--max-length", type=int, default=50,
                        help="Maximum sentence length in words")
    parser.add_argument("--min-length", type=int, default=3,
                        help="Minimum sentence length in words")
    
    args = parser.parse_args()
    
    # Initialize configuration
    config = GrammarPreprocessingConfig(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        train_size=args.train_size,
        max_sentence_length=args.max_length,
        min_sentence_length=args.min_length,
    )
    
    logger.info("="*60)
    logger.info("GRAMMAR CORRECTION DATASET PREPROCESSOR")
    logger.info("="*60)
    logger.info(f"Input directory: {args.input_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Max samples: {args.max_samples:,}")
    logger.info(f"Train size: {args.train_size:,}")
    logger.info(f"Max sentence length: {args.max_length} words")
    logger.info(f"Min sentence length: {args.min_length} words")
    logger.info("="*60)
    
    # Check input directory exists
    if not os.path.exists(args.input_dir):
        logger.error(f"Input directory does not exist: {args.input_dir}")
        return 1
    
    # Process dataset
    processor = GrammarDatasetProcessor(config)
    
    # Find and process TSV files
    df = processor.process_all_files()
    
    if df.empty:
        logger.error("No data processed")
        return 1
    
    # Create splits
    train_df, val_df, test_df = processor.create_splits(df)
    
    # Save datasets
    processor.save_datasets(train_df, val_df, test_df)
    
    logger.info("="*60)
    logger.info("✓ PREPROCESSING COMPLETE")
    logger.info("="*60)
    logger.info(f"Dataset ready for T5 fine-tuning in: {args.output_dir}")
    logger.info("Files created:")
    logger.info("  - t5_gec_train.jsonl: Training data for T5")
    logger.info("  - t5_gec_val.jsonl: Validation data")
    logger.info("  - t5_gec_test.jsonl: Test data")
    logger.info("  - *_annotated.jsonl: Annotated versions with error types")
    logger.info("  - dataset_stats.json: Processing statistics")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())