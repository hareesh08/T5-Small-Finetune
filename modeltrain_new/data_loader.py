#!/usr/bin/env python3
"""
Data loading module for T5 fine-tuning
"""

import json
import os
import logging
from typing import Dict, List, Tuple

import pandas as pd
from datasets import Dataset as HFDataset
from transformers import T5Tokenizer

logger = logging.getLogger(__name__)


def load_jsonl_dataset(file_path: str) -> List[Dict]:
    """Load JSONL file into list of dictionaries"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def verify_data_files(config) -> Tuple[bool, str]:
    """Verify that required data files exist"""
    train_file = os.path.join(config.data_dir, "t5_gec_train.jsonl")
    val_file = os.path.join(config.data_dir, "t5_gec_val.jsonl")
    
    if not os.path.exists(train_file):
        return False, f"Training file not found: {train_file}"
    
    if not os.path.exists(val_file):
        return False, f"Validation file not found: {val_file}"
    
    return True, "All data files found"


def load_dataset_statistics(config) -> Dict:
    """Load dataset statistics if available"""
    stats_file = os.path.join(config.data_dir, "dataset_stats.json")
    
    if os.path.exists(stats_file):
        with open(stats_file, 'r') as f:
            return json.load(f)
    
    return {}


def print_dataset_stats(stats: Dict):
    """Print dataset statistics"""
    if not stats:
        logger.warning("No statistics available")
        return
    
    logger.info("Dataset Statistics:")
    logger.info(f"  Total samples: {stats.get('total_samples', 'N/A'):,}")
    logger.info(f"  Train samples: {stats.get('train_samples', 'N/A'):,}")
    logger.info(f"  Validation samples: {stats.get('val_samples', 'N/A'):,}")
    
    if 'error_type_distribution' in stats:
        logger.info("\nError Type Distribution:")
        for error_type, count in stats['error_type_distribution'].items():
            logger.info(f"  {error_type}: {count:,}")


def load_datasets(config) -> Tuple[HFDataset, HFDataset]:
    """Load and prepare training and validation datasets"""
    # Verify data files
    files_ok, message = verify_data_files(config)
    if not files_ok:
        raise FileNotFoundError(message)
    
    # Load statistics
    stats = load_dataset_statistics(config)
    print_dataset_stats(stats)
    
    # Load data files
    train_file = os.path.join(config.data_dir, "t5_gec_train.jsonl")
    val_file = os.path.join(config.data_dir, "t5_gec_val.jsonl")
    
    train_data = load_jsonl_dataset(train_file)
    val_data = load_jsonl_dataset(val_file)
    
    logger.info(f"Loaded {len(train_data):,} training samples")
    logger.info(f"Loaded {len(val_data):,} validation samples")
    
    # Show sample
    logger.info("\nSample training data:")
    for i, sample in enumerate(train_data[:2]):
        logger.info(f"\nSample {i+1}:")
        logger.info(f"  Input:  {sample['input']}")
        logger.info(f"  Target: {sample['target']}")
    
    # Convert to HuggingFace datasets
    train_dataset = HFDataset.from_list(train_data)
    val_dataset = HFDataset.from_list(val_data)
    
    logger.info(f"Created HuggingFace datasets")
    logger.info(f"Train dataset: {len(train_dataset):,} samples")
    logger.info(f"Validation dataset: {len(val_dataset):,} samples")
    
    return train_dataset, val_dataset


def preprocess_function(examples, tokenizer: T5Tokenizer, max_length: int):
    """Preprocess function for tokenization"""
    # The input is already prefixed with 'grammar:' in the data
    inputs = examples["input"]
    targets = examples["target"]
    
    model_inputs = tokenizer(
        inputs,
        max_length=max_length,
        padding="max_length",
        truncation=True
    )
    
    labels = tokenizer(
        targets,
        max_length=max_length,
        padding="max_length",
        truncation=True
    )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def tokenize_datasets(
    train_dataset: HFDataset,
    val_dataset: HFDataset,
    tokenizer: T5Tokenizer,
    max_length: int
) -> Tuple[HFDataset, HFDataset]:
    """Tokenize datasets for training"""
    logger.info("Tokenizing datasets...")
    
    tokenized_train = train_dataset.map(
        lambda examples: preprocess_function(examples, tokenizer, max_length),
        batched=True,
        remove_columns=train_dataset.column_names
    )
    
    tokenized_val = val_dataset.map(
        lambda examples: preprocess_function(examples, tokenizer, max_length),
        batched=True,
        remove_columns=val_dataset.column_names
    )
    
    logger.info(f"Tokenized datasets:")
    logger.info(f"  Train: {len(tokenized_train):,} samples")
    logger.info(f"  Validation: {len(tokenized_val):,} samples")
    
    # Show tokenized sample
    logger.info("\nSample tokenized data:")
    for key in tokenized_train[0].keys():
        logger.info(f"  {key}: {tokenized_train[0][key][:10]}...")  # Show first 10 tokens
    
    return tokenized_train, tokenized_val