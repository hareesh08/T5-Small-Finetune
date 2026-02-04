#!/usr/bin/env python3
"""
Example usage of the grammar correction pipeline components
"""

import os
import json
from pathlib import Path

def example_dataset_download():
    """Example: Download dataset"""
    print("="*50)
    print("EXAMPLE: Dataset Download")
    print("="*50)
    
    from dataset_downloader import DatasetDownloader
    
    # Initialize downloader
    downloader = DatasetDownloader("./example_dataset")
    
    # Check if dataset exists
    if downloader.verify_dataset():
        print("✓ Dataset already exists")
    else:
        print("Dataset not found. To download:")
        print("  downloader.download_c4_dataset()")
        print("  (Requires kaggle API credentials)")
    
    # List files in dataset directory
    files = downloader.list_files()
    print(f"Files in dataset directory: {len(files)}")
    for file in files[:5]:  # Show first 5
        print(f"  {file}")
    if len(files) > 5:
        print(f"  ... and {len(files) - 5} more")

def example_text_cleaning():
    """Example: Text cleaning"""
    print("\n" + "="*50)
    print("EXAMPLE: Text Cleaning")
    print("="*50)
    
    from grammar_preprocessor import TextCleaner
    
    cleaner = TextCleaner()
    
    # Example texts to clean
    examples = [
        "I  am   going  to   store .",
        "Hello , world !",
        "She don 't like it .",
        "I 'm happy to see you .",
        "This   is    a    test !!!"
    ]
    
    print("Text cleaning examples:")
    for text in examples:
        cleaned = cleaner.clean_text(text)
        print(f"  '{text}' -> '{cleaned}'")

def example_grammar_detection():
    """Example: Grammar error detection"""
    print("\n" + "="*50)
    print("EXAMPLE: Grammar Error Detection")
    print("="*50)
    
    from grammar_preprocessor import GrammarErrorDetector
    
    detector = GrammarErrorDetector()
    
    # Example sentence pairs
    examples = [
        ("I is going to store", "I am going to the store"),
        ("He are happy", "He is happy"),
        ("A apple is red", "An apple is red"),
        ("She don't like it", "She doesn't like it"),
        ("They was here yesterday", "They were here yesterday"),
        ("Hello world", "Goodbye world"),  # Not grammar correction
        ("Perfect sentence", "Perfect sentence"),  # Identical
    ]
    
    print("Grammar correction detection:")
    for src, tgt in examples:
        is_grammar = detector.is_grammar_correction(src, tgt)
        error_type = detector.get_error_type(src, tgt) if is_grammar else "N/A"
        status = "✓" if is_grammar else "✗"
        print(f"  {status} '{src}' -> '{tgt}' ({error_type})")

def example_create_sample_data():
    """Example: Create sample training data"""
    print("\n" + "="*50)
    print("EXAMPLE: Create Sample Training Data")
    print("="*50)
    
    # Sample grammar correction pairs
    sample_data = [
        {"input": "grammar: I is going to store", "target": "I am going to the store"},
        {"input": "grammar: He are happy", "target": "He is happy"},
        {"input": "grammar: A apple is red", "target": "An apple is red"},
        {"input": "grammar: She don't like it", "target": "She doesn't like it"},
        {"input": "grammar: They was here", "target": "They were here"},
        {"input": "grammar: I have went there", "target": "I have gone there"},
        {"input": "grammar: She sing good", "target": "She sings well"},
        {"input": "grammar: We was playing", "target": "We were playing"},
    ]
    
    # Create sample directory
    sample_dir = Path("./sample_data")
    sample_dir.mkdir(exist_ok=True)
    
    # Save as JSONL
    train_file = sample_dir / "sample_train.jsonl"
    with open(train_file, 'w') as f:
        for item in sample_data:
            f.write(json.dumps(item) + '\n')
    
    print(f"Created sample training data: {train_file}")
    print(f"Contains {len(sample_data)} examples")
    
    # Show first few examples
    print("\nSample data:")
    for i, item in enumerate(sample_data[:3]):
        print(f"  {i+1}. Input:  {item['input']}")
        print(f"     Target: {item['target']}")

def example_configuration():
    """Example: Configuration usage"""
    print("\n" + "="*50)
    print("EXAMPLE: Configuration")
    print("="*50)
    
    from config import TrainingConfig, InferenceConfig
    from grammar_preprocessor import GrammarPreprocessingConfig
    
    # Training configuration
    train_config = TrainingConfig(
        model_name="t5-small",
        data_dir="./sample_data",
        output_dir="./sample_model",
        batch_size=8,
        num_epochs=3,
        learning_rate=5e-4
    )
    
    print("Training Configuration:")
    print(f"  Model: {train_config.model_name}")
    print(f"  Data dir: {train_config.data_dir}")
    print(f"  Output dir: {train_config.output_dir}")
    print(f"  Batch size: {train_config.batch_size}")
    print(f"  Epochs: {train_config.num_epochs}")
    print(f"  Learning rate: {train_config.learning_rate}")
    print(f"  Device: {train_config.device}")
    
    # Preprocessing configuration
    prep_config = GrammarPreprocessingConfig(
        input_dir="./dataset",
        output_dir="./processed_data",
        max_samples=50000,
        train_size=30000
    )
    
    print("\nPreprocessing Configuration:")
    print(f"  Input dir: {prep_config.input_dir}")
    print(f"  Output dir: {prep_config.output_dir}")
    print(f"  Max samples: {prep_config.max_samples}")
    print(f"  Train size: {prep_config.train_size}")

def example_pipeline_usage():
    """Example: Pipeline usage"""
    print("\n" + "="*50)
    print("EXAMPLE: Pipeline Usage")
    print("="*50)
    
    from pipeline import GrammarCorrectionPipeline
    
    # Initialize pipeline
    pipeline = GrammarCorrectionPipeline(
        dataset_dir="./example_dataset",
        processed_dir="./example_processed",
        model_output_dir="./example_model"
    )
    
    print("Pipeline initialized with:")
    print(f"  Dataset dir: {pipeline.dataset_dir}")
    print(f"  Processed dir: {pipeline.processed_dir}")
    print(f"  Model output dir: {pipeline.model_output_dir}")
    
    # Check prerequisites
    print("\nChecking prerequisites...")
    prereqs_ok = pipeline.check_prerequisites()
    if prereqs_ok:
        print("✓ Prerequisites check passed")
    else:
        print("❌ Prerequisites check failed")
    
    print("\nTo run the complete pipeline:")
    print("  pipeline.run_complete_pipeline()")
    print("\nOr run individual steps:")
    print("  pipeline.step1_download_dataset('c4200m')")
    print("  pipeline.step2_preprocess_data(max_samples=100000)")
    print("  pipeline.step3_train_model(epochs=5)")

def main():
    """Run all examples"""
    print("GRAMMAR CORRECTION PIPELINE - USAGE EXAMPLES")
    print("="*60)
    
    try:
        example_dataset_download()
        example_text_cleaning()
        example_grammar_detection()
        example_create_sample_data()
        example_configuration()
        example_pipeline_usage()
        
        print("\n" + "="*60)
        print("✓ ALL EXAMPLES COMPLETED")
        print("="*60)
        print("\nNext steps:")
        print("1. Set up Kaggle API credentials")
        print("2. Run: python run_pipeline.py")
        print("3. Or run: python pipeline.py --step all")
        
    except ImportError as e:
        print(f"\n❌ Import error: {e}")
        print("Please install required packages: pip install -r requirements.txt")
    except Exception as e:
        print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()