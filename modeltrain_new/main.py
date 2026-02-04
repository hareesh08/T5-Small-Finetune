#!/usr/bin/env python3
"""
Main training script for T5 fine-tuning with ROCm
"""

import argparse
import logging
import sys
import time
from typing import Dict, Any

import torch

from config import TrainingConfig
from data_loader import load_datasets, tokenize_datasets
from trainer import T5Trainer
from evaluation import generate_examples, save_examples, create_inference_script, print_final_summary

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


def check_rocm_environment(config: TrainingConfig) -> bool:
    """Check if running in ROCm environment"""
    logger.info("="*60)
    logger.info("ROCM ENVIRONMENT CHECK")
    logger.info("="*60)
    
    # Check for ROCm environment
    if not config.verify_rocm_environment():
        logger.warning("⚠️ Warning: May not be running in ROCm container")
        logger.warning("Access with: docker exec -it rocm /bin/bash")
    else:
        logger.info("✓ Running inside ROCm container")
    
    # Check PyTorch ROCm installation
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    
    if not torch.cuda.is_available():
        logger.error("❌ No GPU available - check ROCm installation")
        logger.error("This script requires GPU acceleration")
        return False
    
    logger.info(f"CUDA device count: {torch.cuda.device_count()}")
    logger.info(f"Current device: {torch.cuda.current_device()}")
    logger.info(f"Device name: {torch.cuda.get_device_name(0)}")
    
    # Check if it's actually ROCm
    if 'hip' in torch.version.cuda or 'rocm' in torch.version.cuda.lower():
        logger.info("✓ ROCm backend detected")
    else:
        logger.info("CUDA backend (should be ROCm mapped)")
    
    # Memory info
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    logger.info(f"Total GPU memory: {total_memory:.2f} GB")
    
    # Test ROCm with a simple tensor operation
    device = torch.device('cuda')
    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)
    
    start = time.time()
    z = torch.mm(x, y)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    logger.info(f"✓ GPU test successful")
    logger.info(f"Matrix multiplication (1000x1000) took {elapsed:.4f} seconds")
    logger.info("="*60)
    
    return True


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="Fine-tune T5 model for grammar correction with ROCm")
    parser.add_argument("--data-dir", type=str, default="./processed_best",
                        help="Directory with processed data")
    parser.add_argument("--output-dir", type=str, default="./t5_finetuned_rocm",
                        help="Output directory for model")
    parser.add_argument("--model-name", type=str, default="t5-small",
                        help="Base model name")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Training batch size")
    parser.add_argument("--learning-rate", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--max-length", type=int, default=64,
                        help="Maximum sequence length")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only evaluate, don't train")
    parser.add_argument("--check-gpu", action="store_true",
                        help="Check GPU availability and exit")
    
    args = parser.parse_args()
    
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
    
    # Print configuration
    config.print_config()
    
    # Check GPU if requested
    if args.check_gpu:
        if not check_rocm_environment(config):
            sys.exit(1)
        return
    
    # Check ROCm environment
    if not check_rocm_environment(config):
        logger.error("ROCm environment check failed")
        sys.exit(1)
    
    try:
        # Load and tokenize datasets
        train_dataset, val_dataset = load_datasets(config)
        tokenized_train, tokenized_val = tokenize_datasets(
            train_dataset, val_dataset, config.tokenizer, config.max_length
        )
        
        # Initialize trainer
        trainer = T5Trainer(config)
        
        # Train model
        if not args.eval_only:
            train_metrics, training_time = trainer.train(tokenized_train, tokenized_val)
        else:
            training_time = 0
            trainer.trainer = trainer.create_trainer(tokenized_train, tokenized_val)
        
        # Evaluate model
        eval_results = trainer.evaluate(tokenized_val)
        
        # Generate examples
        logger.info(f"\nGenerating example corrections...")
        val_data = load_datasets(config)[1]  # Get raw validation data
        corrections, accuracy = generate_examples(
            trainer.model, trainer.tokenizer, val_data, config, num_examples=10
        )
        
        # Save examples
        save_examples(corrections, config.output_dir)
        
        # Create inference script
        create_inference_script(config)
        
        # Print final summary
        print_final_summary(config, eval_results, accuracy, training_time)
        
    except FileNotFoundError as e:
        logger.error(f"\n❌ ERROR: {e}")
        logger.error("Please ensure data preprocessing has been completed.")
        logger.error("Run data_preprocessor_combined.py first.")
        sys.exit(1)
        
    except Exception as e:
        logger.error(f"\n❌ ERROR in training pipeline: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()