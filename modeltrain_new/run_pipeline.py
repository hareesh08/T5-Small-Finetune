#!/usr/bin/env python3
"""
Simple script to run the complete grammar correction pipeline
"""

import sys
import logging
from pipeline import GrammarCorrectionPipeline

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Run the complete pipeline with default settings"""
    
    print("="*60)
    print("GRAMMAR CORRECTION MODEL TRAINING")
    print("="*60)
    print("This script will:")
    print("1. Download the C4 200M dataset from Kaggle")
    print("2. Preprocess it for grammar correction")
    print("3. Train a T5-small model")
    print("="*60)
    
    # Initialize pipeline with default settings
    pipeline = GrammarCorrectionPipeline(
        dataset_dir="./dataset",
        processed_dir="./processed_data", 
        model_output_dir="./t5_finetuned"
    )
    
    # Check prerequisites
    if not pipeline.check_prerequisites():
        logger.error("Prerequisites check failed. Please install missing packages.")
        return 1
    
    # Run complete pipeline
    success = pipeline.run_complete_pipeline(
        dataset_name="c4200m",      # Kaggle dataset
        max_samples=200000,         # Process up to 200k samples
        train_size=120000,          # Use up to 120k for training
        model_name="t5-small",      # Use T5-small model
        epochs=5,                   # Train for 5 epochs
        batch_size=16               # Batch size of 16
    )
    
    if success:
        print("\n" + "="*60)
        print("✓ PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("Your grammar correction model is ready!")
        print("Model location: ./t5_finetuned")
        print("\nTo use the model:")
        print("  python ./t5_finetuned/correct.py \"I is going to store.\"")
        print("="*60)
        return 0
    else:
        print("\n" + "="*60)
        print("❌ PIPELINE FAILED")
        print("="*60)
        print("Check the logs above for error details.")
        return 1


if __name__ == "__main__":
    sys.exit(main())