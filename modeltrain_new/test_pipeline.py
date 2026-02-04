#!/usr/bin/env python3
"""
Test script for the grammar correction pipeline
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path

def test_imports():
    """Test that all required modules can be imported"""
    print("Testing imports...")
    
    try:
        from dataset_downloader import DatasetDownloader
        from grammar_preprocessor import GrammarDatasetProcessor, GrammarPreprocessingConfig
        from pipeline import GrammarCorrectionPipeline
        print("✓ All modules imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_config():
    """Test configuration classes"""
    print("Testing configuration...")
    
    try:
        from config import TrainingConfig, InferenceConfig
        from grammar_preprocessor import GrammarPreprocessingConfig
        
        # Test training config
        train_config = TrainingConfig()
        print(f"✓ TrainingConfig created: {train_config.model_name}")
        
        # Test inference config
        inf_config = InferenceConfig()
        print(f"✓ InferenceConfig created: {inf_config.model_path}")
        
        # Test preprocessing config
        prep_config = GrammarPreprocessingConfig()
        print(f"✓ GrammarPreprocessingConfig created: {prep_config.input_dir}")
        
        return True
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def test_text_cleaning():
    """Test text cleaning functionality"""
    print("Testing text cleaning...")
    
    try:
        from grammar_preprocessor import TextCleaner
        
        cleaner = TextCleaner()
        
        # Test cases
        test_cases = [
            ("I  am   going", "I am going"),
            ("Hello , world !", "Hello, world!"),
            ("don't", "don't"),
            ("I 'm happy", "I'm happy"),
        ]
        
        for input_text, expected in test_cases:
            result = cleaner.clean_text(input_text)
            if result == expected:
                print(f"✓ '{input_text}' -> '{result}'")
            else:
                print(f"❌ '{input_text}' -> '{result}' (expected '{expected}')")
                return False
        
        return True
    except Exception as e:
        print(f"❌ Text cleaning error: {e}")
        return False

def test_grammar_detection():
    """Test grammar error detection"""
    print("Testing grammar error detection...")
    
    try:
        from grammar_preprocessor import GrammarErrorDetector
        
        detector = GrammarErrorDetector()
        
        # Test cases (source, target, should_be_grammar)
        test_cases = [
            ("I is going", "I am going", True),
            ("He are happy", "He is happy", True),
            ("A apple", "An apple", True),
            ("Hello world", "Goodbye world", False),  # Not grammar
            ("Same sentence", "Same sentence", False),  # Identical
        ]
        
        for src, tgt, expected in test_cases:
            result = detector.is_grammar_correction(src, tgt)
            if result == expected:
                print(f"✓ '{src}' -> '{tgt}': {result}")
            else:
                print(f"❌ '{src}' -> '{tgt}': {result} (expected {expected})")
                return False
        
        return True
    except Exception as e:
        print(f"❌ Grammar detection error: {e}")
        return False

def test_pipeline_init():
    """Test pipeline initialization"""
    print("Testing pipeline initialization...")
    
    try:
        from pipeline import GrammarCorrectionPipeline
        
        # Create temporary directories
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = GrammarCorrectionPipeline(
                dataset_dir=os.path.join(temp_dir, "dataset"),
                processed_dir=os.path.join(temp_dir, "processed"),
                model_output_dir=os.path.join(temp_dir, "model")
            )
            
            # Check directories were created
            assert os.path.exists(pipeline.dataset_dir)
            assert os.path.exists(pipeline.processed_dir)
            assert os.path.exists(pipeline.model_output_dir)
            
            print("✓ Pipeline initialized successfully")
            return True
            
    except Exception as e:
        print(f"❌ Pipeline initialization error: {e}")
        return False

def test_prerequisites():
    """Test prerequisites check"""
    print("Testing prerequisites...")
    
    try:
        from pipeline import GrammarCorrectionPipeline
        
        pipeline = GrammarCorrectionPipeline()
        result = pipeline.check_prerequisites()
        
        if result:
            print("✓ Prerequisites check passed")
        else:
            print("⚠️ Prerequisites check failed (may be expected)")
        
        return True  # Don't fail the test if prereqs are missing
        
    except Exception as e:
        print(f"❌ Prerequisites check error: {e}")
        return False

def create_sample_tsv():
    """Create a sample TSV file for testing"""
    sample_data = [
        "I is going to store\tI am going to the store",
        "He are happy\tHe is happy", 
        "A apple is red\tAn apple is red",
        "She don't like it\tShe doesn't like it",
        "They was here\tThey were here"
    ]
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
        for line in sample_data:
            f.write(line + '\n')
        return f.name

def test_preprocessing():
    """Test data preprocessing with sample data"""
    print("Testing data preprocessing...")
    
    try:
        from grammar_preprocessor import GrammarDatasetProcessor, GrammarPreprocessingConfig
        
        # Create sample TSV file
        tsv_file = create_sample_tsv()
        
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                # Copy TSV to temp input dir
                input_dir = os.path.join(temp_dir, "input")
                output_dir = os.path.join(temp_dir, "output")
                os.makedirs(input_dir)
                
                shutil.copy(tsv_file, os.path.join(input_dir, "sample.tsv"))
                
                # Configure preprocessing
                config = GrammarPreprocessingConfig(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    max_samples=10,
                    train_size=3,
                    val_frac=0.2,
                    test_frac=0.2
                )
                
                # Process data
                processor = GrammarDatasetProcessor(config)
                df = processor.process_all_files()
                
                if not df.empty:
                    print(f"✓ Processed {len(df)} samples")
                    
                    # Create splits
                    train_df, val_df, test_df = processor.create_splits(df)
                    print(f"✓ Created splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
                    
                    # Save datasets
                    processor.save_datasets(train_df, val_df, test_df)
                    
                    # Check output files
                    train_file = os.path.join(output_dir, "t5_gec_train.jsonl")
                    if os.path.exists(train_file):
                        print("✓ JSONL files created successfully")
                        return True
                    else:
                        print("❌ JSONL files not created")
                        return False
                else:
                    print("❌ No data processed")
                    return False
                    
        finally:
            # Clean up
            os.unlink(tsv_file)
            
    except Exception as e:
        print(f"❌ Preprocessing error: {e}")
        return False

def main():
    """Run all tests"""
    print("="*60)
    print("GRAMMAR CORRECTION PIPELINE TESTS")
    print("="*60)
    
    tests = [
        ("Imports", test_imports),
        ("Configuration", test_config),
        ("Text Cleaning", test_text_cleaning),
        ("Grammar Detection", test_grammar_detection),
        ("Pipeline Initialization", test_pipeline_init),
        ("Prerequisites", test_prerequisites),
        ("Data Preprocessing", test_preprocessing),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n--- {test_name} ---")
        try:
            if test_func():
                passed += 1
            else:
                print(f"❌ {test_name} failed")
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
    
    print("\n" + "="*60)
    print(f"TEST RESULTS: {passed}/{total} tests passed")
    print("="*60)
    
    if passed == total:
        print("✓ All tests passed! Pipeline is ready to use.")
        return 0
    else:
        print("❌ Some tests failed. Check the output above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())