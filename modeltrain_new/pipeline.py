#!/usr/bin/env python3
"""
Complete pipeline for grammar correction model training
Downloads dataset, preprocesses it, and trains T5 model
"""

import os
import sys
import time
import logging
from pathlib import Path
from typing import Optional

from dataset_downloader import DatasetDownloader
from grammar_preprocessor import GrammarDatasetProcessor, GrammarPreprocessingConfig
from config import TrainingConfig
from data_loader import load_datasets, tokenize_datasets
from trainer import T5Trainer
from evaluation import generate_examples, save_examples, create_inference_script, print_final_summary

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class GrammarCorrectionPipeline:
    """Complete pipeline for grammar correction model training"""
    
    def __init__(self, 
                 dataset_dir: str = "./dataset",
                 processed_dir: str = "./processed_data", 
                 model_output_dir: str = "./t5_finetuned"):
        self.dataset_dir = dataset_dir
        self.processed_dir = processed_dir
        self.model_output_dir = model_output_dir
        
        # Create directories
        Path(dataset_dir).mkdir(parents=True, exist_ok=True)
        Path(processed_dir).mkdir(parents=True, exist_ok=True)
        Path(model_output_dir).mkdir(parents=True, exist_ok=True)
    
    def step1_download_dataset(self, dataset_name: str = "c4200m") -> bool:
        """Step 1: Download dataset"""
        logger.info("="*60)
        logger.info("STEP 1: DOWNLOADING DATASET")
        logger.info("="*60)
        
        downloader = DatasetDownloader(self.dataset_dir)
        
        # Check if dataset already exists
        if downloader.verify_dataset():
            logger.info("✓ Dataset already exists and is valid")
            return True
        
        # Download dataset
        if dataset_name == "c4200m":
            success = downloader.download_c4_dataset()
        else:
            success = downloader.download_custom_dataset(dataset_name)
        
        if success:
            success = downloader.verify_dataset()
        
        if success:
            logger.info("✓ Dataset download completed successfully")
        else:
            logger.error("❌ Dataset download failed")
        
        return success
    
    def step2_preprocess_data(self, 
                             max_samples: int = 200000,
                             train_size: int = 120000,
                             max_length: int = 50) -> bool:
        """Step 2: Preprocess data into T5-ready format"""
        logger.info("="*60)
        logger.info("STEP 2: PREPROCESSING DATA")
        logger.info("="*60)
        
        # Check if processed data already exists
        train_file = Path(self.processed_dir) / "t5_gec_train.jsonl"
        val_file = Path(self.processed_dir) / "t5_gec_val.jsonl"
        
        if train_file.exists() and val_file.exists():
            logger.info("✓ Processed data already exists")
            return True
        
        # Initialize preprocessing config
        config = GrammarPreprocessingConfig(
            input_dir=self.dataset_dir,
            output_dir=self.processed_dir,
            max_samples=max_samples,
            train_size=train_size,
            max_sentence_length=max_length
        )
        
        # Process dataset
        processor = GrammarDatasetProcessor(config)
        
        # Find and process TSV files
        df = processor.process_all_files()
        
        if df.empty:
            logger.error("❌ No data processed")
            return False
        
        # Create splits and save
        train_df, val_df, test_df = processor.create_splits(df)
        processor.save_datasets(train_df, val_df, test_df)
        
        logger.info("✓ Data preprocessing completed successfully")
        return True
    
    def step3_train_model(self,
                         model_name: str = "t5-small",
                         epochs: int = 5,
                         batch_size: int = 16,
                         learning_rate: float = 3e-4) -> bool:
        """Step 3: Train T5 model"""
        logger.info("="*60)
        logger.info("STEP 3: TRAINING MODEL")
        logger.info("="*60)
        
        # Check if model already exists
        model_file = Path(self.model_output_dir) / "pytorch_model.bin"
        if model_file.exists():
            logger.info("✓ Trained model already exists")
            return True
        
        try:
            # Initialize training config
            config = TrainingConfig(
                data_dir=self.processed_dir,
                output_dir=self.model_output_dir,
                model_name=model_name,
                num_epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate
            )
            
            # Load and tokenize datasets
            train_dataset, val_dataset = load_datasets(config)
            tokenized_train, tokenized_val = tokenize_datasets(
                train_dataset, val_dataset, config.tokenizer, config.max_length
            )
            
            # Initialize trainer
            trainer = T5Trainer(config)
            
            # Train model
            train_metrics, training_time = trainer.train(tokenized_train, tokenized_val)
            
            # Evaluate model
            eval_results = trainer.evaluate(tokenized_val)
            
            # Generate examples
            corrections, accuracy = generate_examples(
                trainer.model, trainer.tokenizer, val_dataset, config, num_examples=10
            )
            
            # Save examples and create inference script
            save_examples(corrections, config.output_dir)
            create_inference_script(config)
            
            logger.info("✓ Model training completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"❌ Model training failed: {e}")
            return False
    
    def run_complete_pipeline(self,
                             dataset_name: str = "c4200m",
                             max_samples: int = 200000,
                             train_size: int = 120000,
                             model_name: str = "t5-small",
                             epochs: int = 5,
                             batch_size: int = 16) -> bool:
        """Run the complete pipeline"""
        logger.info("="*80)
        logger.info("GRAMMAR CORRECTION MODEL TRAINING PIPELINE")
        logger.info("="*80)
        logger.info(f"Dataset: {dataset_name}")
        logger.info(f"Max samples: {max_samples:,}")
        logger.info(f"Train size: {train_size:,}")
        logger.info(f"Model: {model_name}")
        logger.info(f"Epochs: {epochs}")
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Dataset dir: {self.dataset_dir}")
        logger.info(f"Processed dir: {self.processed_dir}")
        logger.info(f"Model output dir: {self.model_output_dir}")
        logger.info("="*80)
        
        start_time = time.time()
        
        # Step 1: Download dataset
        if not self.step1_download_dataset(dataset_name):
            logger.error("❌ Pipeline failed at step 1: Dataset download")
            return False
        
        # Step 2: Preprocess data
        if not self.step2_preprocess_data(max_samples, train_size):
            logger.error("❌ Pipeline failed at step 2: Data preprocessing")
            return False
        
        # Step 3: Train model
        if not self.step3_train_model(model_name, epochs, batch_size):
            logger.error("❌ Pipeline failed at step 3: Model training")
            return False
        
        # Calculate total time
        total_time = time.time() - start_time
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)
        seconds = int(total_time % 60)
        
        logger.info("="*80)
        logger.info("✓ PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("="*80)
        logger.info(f"Total time: {hours:02d}:{minutes:02d}:{seconds:02d}")
        logger.info(f"Model saved to: {self.model_output_dir}")
        logger.info(f"Ready for inference!")
        logger.info("="*80)
        
        return True
    
    def check_prerequisites(self) -> bool:
        """Check if all prerequisites are met"""
        logger.info("Checking prerequisites...")
        
        # Check Python packages
        required_packages = [
            'torch', 'transformers', 'datasets', 'pandas', 'numpy', 
            'tqdm', 'evaluate', 'kagglehub'
        ]
        
        missing_packages = []
        for package in required_packages:
            try:
                __import__(package)
            except ImportError:
                missing_packages.append(package)
        
        if missing_packages:
            logger.error(f"Missing packages: {missing_packages}")
            logger.error("Install with: pip install " + " ".join(missing_packages))
            return False
        
        # Check GPU availability
        try:
            import torch
            if torch.cuda.is_available():
                logger.info(f"✓ GPU available: {torch.cuda.get_device_name(0)}")
            else:
                logger.warning("⚠️ No GPU available - training will be slow")
        except:
            logger.warning("⚠️ Could not check GPU availability")
        
        logger.info("✓ Prerequisites check passed")
        return True


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Grammar correction model training pipeline")
    parser.add_argument("--dataset", type=str, default="c4200m",
                        help="Dataset to download (c4200m or custom kaggle dataset)")
    parser.add_argument("--dataset-dir", type=str, default="./dataset",
                        help="Directory for raw dataset")
    parser.add_argument("--processed-dir", type=str, default="./processed_data",
                        help="Directory for processed data")
    parser.add_argument("--output-dir", type=str, default="./t5_finetuned",
                        help="Output directory for trained model")
    parser.add_argument("--max-samples", type=int, default=200000,
                        help="Maximum number of samples to process")
    parser.add_argument("--train-size", type=int, default=120000,
                        help="Maximum training samples")
    parser.add_argument("--model-name", type=str, default="t5-small",
                        help="Base model name")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Training batch size")
    parser.add_argument("--step", type=str, choices=['download', 'preprocess', 'train', 'all'],
                        default='all', help="Which step to run")
    parser.add_argument("--check-prereqs", action="store_true",
                        help="Check prerequisites and exit")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = GrammarCorrectionPipeline(
        dataset_dir=args.dataset_dir,
        processed_dir=args.processed_dir,
        model_output_dir=args.output_dir
    )
    
    # Check prerequisites if requested
    if args.check_prereqs:
        if pipeline.check_prerequisites():
            print("✓ All prerequisites met")
            return 0
        else:
            print("❌ Prerequisites check failed")
            return 1
    
    # Run specified step(s)
    success = False
    
    if args.step == 'download':
        success = pipeline.step1_download_dataset(args.dataset)
    elif args.step == 'preprocess':
        success = pipeline.step2_preprocess_data(args.max_samples, args.train_size)
    elif args.step == 'train':
        success = pipeline.step3_train_model(args.model_name, args.epochs, args.batch_size)
    elif args.step == 'all':
        success = pipeline.run_complete_pipeline(
            dataset_name=args.dataset,
            max_samples=args.max_samples,
            train_size=args.train_size,
            model_name=args.model_name,
            epochs=args.epochs,
            batch_size=args.batch_size
        )
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())