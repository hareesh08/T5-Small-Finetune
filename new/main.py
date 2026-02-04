#!/usr/bin/env python3
"""
T5 Model Fine-tuning for Grammar Correction
Fine-tunes T5-small on the preprocessed grammar correction dataset
"""

import os
import sys
import argparse
import json
import time
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    get_linear_schedule_with_warmup
)
from datasets import Dataset as HFDataset, load_dataset
import evaluate

from accelerate import Accelerator
from accelerate.utils import set_seed

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('model_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class TrainingConfig:
    """Configuration for model training"""

    # Model settings
    model_name: str = "t5-small"
    tokenizer_name: str = "t5-small"

    # Data settings
    data_dir: str = "./t5_ready_data"
    output_dir: str = "./t5_finetuned"
    cache_dir: str = "./cache"

    # Training hyperparameters
    batch_size: int = 16
    gradient_accumulation_steps: int = 4
    num_epochs: int = 10
    learning_rate: float = 3e-4
    warmup_steps: int = 500
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Model settings
    max_length: int = 64
    num_beams: int = 5
    temperature: float = 0.9
    top_p: float = 0.95
    top_k: int = 50

    # Evaluation
    eval_steps: int = 500
    save_steps: int = 500
    logging_steps: int = 100
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"

    # Early stopping
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.01

    # Mixed precision
    fp16: bool = True
    bf16: bool = False

    # Random seed
    seed: int = 42

    # Hardware
    n_gpu: int = 1
    local_rank: int = -1

    def __post_init__(self):
        """Create directories after initialization"""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Set mixed precision
        if self.bf16:
            self.fp16 = False

# ============================================================================
# DATA LOADING AND PREPARATION
# ============================================================================

class GrammarCorrectionDataset(Dataset):
    """Custom dataset for grammar correction"""

    def __init__(self, data: List[Dict], tokenizer: T5Tokenizer, max_length: int = 64):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Prepare input
        input_text = f"grammar: {item['input']}"
        target_text = item['target']

        # Tokenize
        inputs = self.tokenizer(
            input_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        targets = self.tokenizer(
            target_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": inputs["input_ids"].squeeze(),
            "attention_mask": inputs["attention_mask"].squeeze(),
            "labels": targets["input_ids"].squeeze(),
        }

def load_jsonl_dataset(file_path: str) -> List[Dict]:
    """Load JSONL file into list of dictionaries"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def prepare_datasets(config: TrainingConfig) -> Tuple[HFDataset, HFDataset, HFDataset]:
    """Prepare train, validation, and test datasets"""
    logger.info("Loading datasets...")

    # Load data from JSONL files
    train_data = load_jsonl_dataset(os.path.join(config.data_dir, "train.jsonl"))
    val_data = load_jsonl_dataset(os.path.join(config.data_dir, "val.jsonl"))
    test_data = load_jsonl_dataset(os.path.join(config.data_dir, "test.jsonl"))

    logger.info(f"Train samples: {len(train_data):,}")
    logger.info(f"Validation samples: {len(val_data):,}")
    logger.info(f"Test samples: {len(test_data):,}")

    # Convert to HuggingFace datasets
    train_dataset = HFDataset.from_list(train_data)
    val_dataset = HFDataset.from_list(val_data)
    test_dataset = HFDataset.from_list(test_data)

    return train_dataset, val_dataset, test_dataset

def preprocess_function(examples, tokenizer: T5Tokenizer, max_length: int):
    """Preprocess function for tokenization"""
    inputs = [f"grammar: {text}" for text in examples["input"]]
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

# ============================================================================
# METRICS AND EVALUATION
# ============================================================================

class MetricsCalculator:
    """Calculate and track training metrics"""

    def __init__(self):
        self.rouge = evaluate.load("rouge")
        self.bleu = evaluate.load("bleu")

    def compute_metrics(self, eval_pred, tokenizer: T5Tokenizer):
        """Compute ROUGE and BLEU scores"""
        predictions, labels = eval_pred

        # Decode predictions
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

        # Replace -100 in labels as they are ignored
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Compute ROUGE scores
        rouge_result = self.rouge.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=True,
            use_aggregator=True
        )

        # Compute BLEU score
        try:
            bleu_result = self.bleu.compute(
                predictions=decoded_preds,
                references=[[ref] for ref in decoded_labels]
            )
        except:
            bleu_result = {"bleu": 0.0}

        # Combine results
        result = {
            "rouge1": rouge_result["rouge1"] * 100,
            "rouge2": rouge_result["rouge2"] * 100,
            "rougeL": rouge_result["rougeL"] * 100,
            "bleu": bleu_result["bleu"]
        }

        return {k: round(v, 4) for k, v in result.items()}

# ============================================================================
# MODEL TRAINING
# ============================================================================

class ModelTrainer:
    """Handles model training and evaluation"""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.metrics_calculator = MetricsCalculator()

        # Initialize accelerator for distributed training
        self.accelerator = Accelerator(
            mixed_precision="fp16" if config.fp16 else "bf16" if config.bf16 else "no"
        )

        # Set seed
        set_seed(config.seed)

        # Setup device
        self.device = self.accelerator.device

        # Load tokenizer and model
        self.tokenizer = self.load_tokenizer()
        self.model = self.load_model()

        # Prepare datasets
        self.train_dataset, self.val_dataset, self.test_dataset = self.prepare_datasets()

        # Initialize trainer
        self.trainer = self.create_trainer()

    def load_tokenizer(self) -> T5Tokenizer:
        """Load T5 tokenizer"""
        logger.info(f"Loading tokenizer: {self.config.tokenizer_name}")
        tokenizer = T5Tokenizer.from_pretrained(
            self.config.tokenizer_name,
            cache_dir=self.config.cache_dir
        )

        # Test tokenizer
        test_text = "grammar: I is going to store."
        tokens = tokenizer(test_text, return_tensors="pt")
        logger.info(f"Tokenizer test: {test_text}")
        logger.info(f"Tokenized shape: {tokens['input_ids'].shape}")

        return tokenizer

    def load_model(self) -> T5ForConditionalGeneration:
        """Load T5 model"""
        logger.info(f"Loading model: {self.config.model_name}")

        model = T5ForConditionalGeneration.from_pretrained(
            self.config.model_name,
            cache_dir=self.config.cache_dir
        )

        # Move model to device
        model.to(self.device)

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        logger.info(f"Model device: {next(model.parameters()).device}")

        return model

    def prepare_datasets(self) -> Tuple[HFDataset, HFDataset, HFDataset]:
        """Prepare and tokenize datasets"""
        train_dataset, val_dataset, test_dataset = prepare_datasets(self.config)

        # Tokenize datasets
        logger.info("Tokenizing datasets...")

        tokenized_train = train_dataset.map(
            lambda examples: preprocess_function(examples, self.tokenizer, self.config.max_length),
            batched=True,
            remove_columns=train_dataset.column_names
        )

        tokenized_val = val_dataset.map(
            lambda examples: preprocess_function(examples, self.tokenizer, self.config.max_length),
            batched=True,
            remove_columns=val_dataset.column_names
        )

        tokenized_test = test_dataset.map(
            lambda examples: preprocess_function(examples, self.tokenizer, self.config.max_length),
            batched=True,
            remove_columns=test_dataset.column_names
        )

        logger.info(f"Tokenized train: {len(tokenized_train):,}")
        logger.info(f"Tokenized validation: {len(tokenized_val):,}")
        logger.info(f"Tokenized test: {len(tokenized_test):,}")

        return tokenized_train, tokenized_val, tokenized_test

    def create_trainer(self) -> Trainer:
        """Create HuggingFace Trainer"""

        # Define compute_metrics function
        def compute_metrics_wrapper(eval_pred):
            return self.metrics_calculator.compute_metrics(eval_pred, self.tokenizer)

        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            overwrite_output_dir=True,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size * 2,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            evaluation_strategy=self.config.eval_strategy,
            save_strategy=self.config.save_strategy,
            logging_strategy="steps",
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="rougeL",
            greater_is_better=True,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_steps=self.config.warmup_steps,
            max_grad_norm=self.config.max_grad_norm,
            fp16=self.config.fp16,
            bf16=self.config.bf16,
            report_to="none",  # Change to "wandb" for logging
            seed=self.config.seed,
            dataloader_num_workers=4,
            gradient_checkpointing=True,
            optim="adamw_torch",
            lr_scheduler_type="linear",
            group_by_length=True,
            length_column_name="length",
            prediction_loss_only=False,
        )

        # Data collator
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.model,
            pad_to_multiple_of=8 if self.config.fp16 or self.config.bf16 else None,
        )

        # Early stopping callback
        early_stopping = EarlyStoppingCallback(
            early_stopping_patience=self.config.early_stopping_patience,
            early_stopping_threshold=self.config.early_stopping_threshold,
        )

        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics_wrapper,
            callbacks=[early_stopping],
        )

        # Prepare with accelerator
        trainer = self.accelerator.prepare(trainer)

        return trainer

    def train(self) -> Dict[str, Any]:
        """Train the model"""
        logger.info("="*60)
        logger.info("STARTING TRAINING")
        logger.info("="*60)
        logger.info(f"Model: {self.config.model_name}")
        logger.info(f"Training samples: {len(self.train_dataset):,}")
        logger.info(f"Validation samples: {len(self.val_dataset):,}")
        logger.info(f"Batch size: {self.config.batch_size}")
        logger.info(f"Gradient accumulation: {self.config.gradient_accumulation_steps}")
        logger.info(f"Effective batch size: {self.config.batch_size * self.config.gradient_accumulation_steps}")
        logger.info(f"Epochs: {self.config.num_epochs}")
        logger.info(f"Learning rate: {self.config.learning_rate}")
        logger.info(f"Device: {self.device}")
        logger.info("="*60)

        # Start timer
        start_time = time.time()

        # Train the model
        train_result = self.trainer.train()

        # Calculate training time
        training_time = time.time() - start_time
        hours = int(training_time // 3600)
        minutes = int((training_time % 3600) // 60)
        seconds = int(training_time % 60)

        logger.info(f"\nTraining completed in {hours:02d}:{minutes:02d}:{seconds:02d}")

        # Save the model
        self.trainer.save_model()
        self.tokenizer.save_pretrained(self.config.output_dir)

        # Save training metrics
        metrics_path = os.path.join(self.config.output_dir, "training_metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(train_result.metrics, f, indent=2)

        logger.info(f"✓ Model saved to: {self.config.output_dir}")
        logger.info(f"✓ Training metrics saved to: {metrics_path}")

        return train_result.metrics

    def evaluate(self) -> Dict[str, Any]:
        """Evaluate the model on test set"""
        logger.info("Evaluating on test set...")

        test_results = self.trainer.evaluate(self.test_dataset, metric_key_prefix="test")

        logger.info("\n" + "="*60)
        logger.info("TEST SET RESULTS")
        logger.info("="*60)
        for key, value in test_results.items():
            if isinstance(value, float):
                logger.info(f"{key:30s}: {value:.4f}")
            else:
                logger.info(f"{key:30s}: {value}")
        logger.info("="*60)

        # Save test results
        test_results_path = os.path.join(self.config.output_dir, "test_results.json")
        with open(test_results_path, 'w') as f:
            json.dump(test_results, f, indent=2)

        logger.info(f"✓ Test results saved to: {test_results_path}")

        return test_results

    def generate_examples(self, num_examples: int = 10):
        """Generate correction examples"""
        logger.info(f"\nGenerating {num_examples} example corrections...")

        # Load sample data
        test_data = load_jsonl_dataset(os.path.join(self.config.data_dir, "test.jsonl"))
        examples = test_data[:num_examples]

        self.model.eval()
        corrections = []

        with torch.no_grad():
            for example in tqdm(examples, desc="Generating corrections"):
                input_text = f"grammar: {example['input']}"

                # Tokenize input
                inputs = self.tokenizer(
                    input_text,
                    return_tensors="pt",
                    max_length=self.config.max_length,
                    padding="max_length",
                    truncation=True
                ).to(self.device)

                # Generate
                outputs = self.model.generate(
                    **inputs,
                    max_length=self.config.max_length,
                    num_beams=self.config.num_beams,
                    temperature=self.config.temperature,
                    do_sample=True,
                    top_p=self.config.top_p,
                    top_k=self.config.top_k,
                    early_stopping=True
                )

                # Decode
                correction = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

                corrections.append({
                    "input": example['input'],
                    "expected": example['target'],
                    "generated": correction,
                    "match": correction.lower() == example['target'].lower()
                })

        # Save examples
        examples_path = os.path.join(self.config.output_dir, "generated_examples.json")
        with open(examples_path, 'w') as f:
            json.dump(corrections, f, indent=2)

        # Calculate accuracy
        matches = sum(1 for c in corrections if c['match'])
        accuracy = (matches / len(corrections)) * 100

        logger.info(f"\nExample Corrections:")
        logger.info(f"Accuracy: {accuracy:.1f}% ({matches}/{len(corrections)})")

        for i, correction in enumerate(corrections[:5]):
            logger.info(f"\nExample {i+1}:")
            logger.info(f"  Input:     {correction['input']}")
            logger.info(f"  Expected:  {correction['expected']}")
            logger.info(f"  Generated: {correction['generated']}")
            logger.info(f"  Match:     {correction['match']}")

        logger.info(f"\n✓ Generated examples saved to: {examples_path}")

        return corrections, accuracy

# ============================================================================
# MODEL INFERENCE
# ============================================================================

class GrammarCorrector:
    """Grammar correction inference class"""

    def __init__(self, model_path: str, device: str = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.model_path = model_path

        # Load tokenizer and model
        self.tokenizer = T5Tokenizer.from_pretrained(model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(model_path).to(self.device)

        # Set model to evaluation mode
        self.model.eval()

        logger.info(f"✓ Loaded model from: {model_path}")
        logger.info(f"✓ Device: {self.device}")

    def correct(self, text: str, max_length: int = 64, num_beams: int = 5) -> str:
        """Correct grammar in a single text"""
        input_text = f"grammar: {text}"

        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=max_length,
            padding="max_length",
            truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                temperature=0.9,
                do_sample=True,
                early_stopping=True
            )

        correction = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return correction

    def batch_correct(self, texts: List[str], batch_size: int = 8, **kwargs) -> List[str]:
        """Correct grammar in multiple texts"""
        corrections = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            batch_corrections = [self.correct(text, **kwargs) for text in batch]
            corrections.extend(batch_corrections)

        return corrections

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description="Fine-tune T5 model for grammar correction")
    parser.add_argument("--data-dir", type=str, default="./t5_ready_data",
                        help="Directory with processed data")
    parser.add_argument("--output-dir", type=str, default="./t5_finetuned",
                        help="Output directory for model")
    parser.add_argument("--model-name", type=str, default="t5-small",
                        help="Base model name")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Training batch size")
    parser.add_argument("--learning-rate", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--max-length", type=int, default=64,
                        help="Maximum sequence length")
    parser.add_argument("--train-only", action="store_true",
                        help="Only train, don't evaluate")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only evaluate, don't train")
    parser.add_argument("--inference", action="store_true",
                        help="Run inference on test examples")
    parser.add_argument("--check-gpu", action="store_true",
                        help="Check GPU availability")

    args = parser.parse_args()

    # Check GPU if requested
    if args.check_gpu:
        logger.info("="*60)
        logger.info("GPU CHECK")
        logger.info("="*60)
        if torch.cuda.is_available():
            logger.info(f"GPU available: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            logger.info(f"CUDA Version: {torch.version.cuda}")
        else:
            logger.warning("No GPU available, using CPU (training will be slow)")
        logger.info("="*60)
        return 0

    # Initialize configuration
    config = TrainingConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
    )

    logger.info("="*60)
    logger.info("T5 GRAMMAR CORRECTION FINE-TUNING")
    logger.info("="*60)
    logger.info(f"Model: {args.model_name}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Learning rate: {args.learning_rate}")
    logger.info(f"Max length: {args.max_length}")
    logger.info("="*60)

    # Initialize trainer
    trainer = ModelTrainer(config)

    # Train model
    if not args.eval_only:
        training_metrics = trainer.train()

    # Evaluate model
    if not args.train_only:
        test_results = trainer.evaluate()

    # Generate examples
    if args.inference or (not args.train_only and not args.eval_only):
        corrections, accuracy = trainer.generate_examples(num_examples=20)

    # Create inference model
    if not args.eval_only:
        logger.info("\nCreating inference model...")
        inference_dir = os.path.join(config.output_dir, "inference_model")
        os.makedirs(inference_dir, exist_ok=True)

        # Create inference script
        inference_script = '''#!/usr/bin/env python3
"""
Grammar Correction Inference Script
Usage: python correct.py "I is going to store."
"""

import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import sys

class GrammarCorrector:
    def __init__(self, model_path="./inference_model", device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = torch.device(device)
        self.tokenizer = T5Tokenizer.from_pretrained(model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(model_path).to(self.device)
        self.model.eval()
        
    def correct(self, text, max_length=64, num_beams=5):
        input_text = f"grammar: {text}"
        
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=max_length,
            padding="max_length",
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                temperature=0.9,
                do_sample=True,
                early_stopping=True
            )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python correct.py \"sentence to correct\"")
        print("Example: python correct.py \"I is going to store.\"")
        sys.exit(1)
    
    corrector = GrammarCorrector()
    sentence = " ".join(sys.argv[1:])
    corrected = corrector.correct(sentence)
    
    print(f"Input: {sentence}")
    print(f"Corrected: {corrected}")
'''

        # Save inference script
        script_path = os.path.join(inference_dir, "correct.py")
        with open(script_path, 'w') as f:
            f.write(inference_script)

        # Make it executable
        os.chmod(script_path, 0o755)

        logger.info(f"✓ Inference script created: {script_path}")

    # Create final report
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE")
    logger.info("="*60)
    logger.info(f"Model saved to: {config.output_dir}")
    logger.info(f"Inference script: {os.path.join(config.output_dir, 'inference_model', 'correct.py')}")
    logger.info("\nTo use the model:")
    logger.info(f"  python {os.path.join(config.output_dir, 'inference_model', 'correct.py')} \"I is going to store.\"")
    logger.info("="*60)

    return 0

if __name__ == "__main__":
    sys.exit(main())