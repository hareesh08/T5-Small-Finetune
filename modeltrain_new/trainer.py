#!/usr/bin/env python3
"""
Model training module for T5 fine-tuning with ROCm
"""

import json
import logging
import os
import time
from typing import Dict, List, Tuple, Any

import numpy as np
import torch
from datasets import Dataset as HFDataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
from accelerate import Accelerator
from accelerate.utils import set_seed

from .config import TrainingConfig
from .evaluation import compute_metrics

logger = logging.getLogger(__name__)


class T5Trainer:
    """T5 model trainer with ROCm support"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        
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
        
        # Initialize trainer
        self.trainer = None
    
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
        logger.info(f"Vocabulary size: {tokenizer.vocab_size:,}")
        
        return tokenizer
    
    def load_model(self) -> T5ForConditionalGeneration:
        """Load T5 model"""
        logger.info(f"Loading model: {self.config.model_name}")
        
        model = T5ForConditionalGeneration.from_pretrained(
            self.config.model_name,
            cache_dir=self.config.cache_dir
        )
        
        # Move model to device (ROCm GPU)
        model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        logger.info(f"Model loaded successfully:")
        logger.info(f"  Total parameters: {total_params:,}")
        logger.info(f"  Trainable parameters: {trainable_params:,}")
        logger.info(f"  Model device: {next(model.parameters()).device}")
        logger.info(f"  Model dtype: {model.dtype}")
        
        return model
    
    def create_trainer(
        self,
        train_dataset: HFDataset,
        eval_dataset: HFDataset
    ) -> Trainer:
        """Create HuggingFace Trainer"""
        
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
        
        # Training arguments optimized for ROCm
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
            fp16=self.config.fp16,  # FP16 for ROCm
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
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=lambda eval_pred: compute_metrics(eval_pred, self.tokenizer),
            callbacks=[early_stopping],
        )
        
        # Prepare with accelerator
        trainer = self.accelerator.prepare(trainer)
        
        return trainer
    
    def train(
        self,
        train_dataset: HFDataset,
        eval_dataset: HFDataset
    ) -> Tuple[Dict[str, Any], float]:
        """Train the model"""
        # Create trainer
        self.trainer = self.create_trainer(train_dataset, eval_dataset)
        
        # Display training configuration
        logger.info("="*60)
        logger.info("TRAINING CONFIGURATION")
        logger.info("="*60)
        logger.info(f"Model: {self.config.model_name}")
        logger.info(f"Training samples: {len(train_dataset):,}")
        logger.info(f"Validation samples: {len(eval_dataset):,}")
        logger.info(f"Batch size: {self.config.batch_size}")
        logger.info(f"Gradient accumulation: {self.config.gradient_accumulation_steps}")
        logger.info(f"Effective batch size: {self.config.batch_size * self.config.gradient_accumulation_steps}")
        logger.info(f"Epochs: {self.config.num_epochs}")
        logger.info(f"Learning rate: {self.config.learning_rate}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Mixed precision: {'FP16' if self.config.fp16 else 'BF16' if self.config.bf16 else 'None'}")
        logger.info("="*60)
        
        # Start training
        logger.info("\nStarting training...")
        start_time = time.time()
        
        # Train the model
        train_result = self.trainer.train()
        
        # Calculate training time
        training_time = time.time() - start_time
        hours = int(training_time // 3600)
        minutes = int((training_time % 3600) // 60)
        seconds = int(training_time % 60)
        
        logger.info(f"\n✓ Training completed in {hours:02d}:{minutes:02d}:{seconds:02d}")
        logger.info(f"Final training loss: {train_result.training_loss:.4f}")
        
        # Save the model
        self.save_model(train_result)
        
        return train_result.metrics, training_time
    
    def save_model(self, train_result):
        """Save model and training metrics"""
        logger.info("Saving model...")
        self.trainer.save_model()
        self.tokenizer.save_pretrained(self.config.output_dir)
        
        # Save training metrics
        metrics_path = os.path.join(self.config.output_dir, "training_metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(train_result.metrics, f, indent=2)
        
        logger.info(f"✓ Model saved to: {self.config.output_dir}")
        logger.info(f"✓ Training metrics saved to: {metrics_path}")
    
    def evaluate(self, eval_dataset: HFDataset) -> Dict[str, Any]:
        """Evaluate model on validation set"""
        if self.trainer is None:
            raise ValueError("Trainer not initialized. Call train() first.")
        
        logger.info("Evaluating model on validation set...")
        eval_results = self.trainer.evaluate()
        
        logger.info("\n" + "="*60)
        logger.info("VALIDATION RESULTS")
        logger.info("="*60)
        for key, value in eval_results.items():
            if isinstance(value, float):
                logger.info(f"{key:30s}: {value:.4f}")
            else:
                logger.info(f"{key:30s}: {value}")
        logger.info("="*60)
        
        # Save evaluation results
        eval_results_path = os.path.join(self.config.output_dir, "validation_results.json")
        with open(eval_results_path, 'w') as f:
            json.dump(eval_results, f, indent=2)
        
        logger.info(f"\n✓ Validation results saved to: {eval_results_path}")
        
        return eval_results