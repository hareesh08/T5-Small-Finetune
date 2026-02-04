# T5 Fine-tuning for Grammar Correction with ROCm

This package provides a complete pipeline for downloading datasets, preprocessing them, and fine-tuning T5 models on grammar correction tasks using ROCm on AMD MI300X GPUs.

## Features

- **Complete Pipeline**: Automated dataset download, preprocessing, and model training
- **Dataset Download**: Automatic download of C4 200M dataset from Kaggle
- **Grammar Rule Processing**: Intelligent detection and filtering of grammar corrections
- **JSONL Output**: Creates T5-ready JSONL files for training
- **ROCm Optimization**: Specifically configured for AMD MI300X GPUs through ROCm
- **Modular Design**: Separate modules for each pipeline step
- **Mixed Precision**: FP16 support for improved performance on ROCm
- **Comprehensive Evaluation**: ROUGE and BLEU metrics with example generation

## Quick Start

### Option 1: Run Complete Pipeline (Recommended)

```bash
# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline (download + preprocess + train)
python run_pipeline.py
```

This will:
1. Download the C4 200M dataset from Kaggle
2. Preprocess it into grammar correction pairs
3. Create JSONL files for T5 training
4. Train a T5-small model for grammar correction

### Option 2: Run Individual Steps

```bash
# Step 1: Download dataset
python pipeline.py --step download --dataset c4200m

# Step 2: Preprocess data
python pipeline.py --step preprocess --max-samples 200000

# Step 3: Train model
python pipeline.py --step train --epochs 5 --batch-size 16
```

### Option 3: Use Individual Modules

```bash
# Download dataset only
python dataset_downloader.py --dataset c4200m --target-dir ./dataset

# Preprocess data only
python grammar_preprocessor.py --input-dir ./dataset --output-dir ./processed_data

# Train model (original method)
python main.py --data-dir ./processed_data --epochs 5
```

## Installation

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set up Kaggle API credentials (for dataset download):
   ```bash
   # Place kaggle.json in ~/.kaggle/ or current directory
   # Get it from https://www.kaggle.com/settings -> API -> Create New API Token
   ```

## Pipeline Components

### 1. Dataset Downloader (`dataset_downloader.py`)
- Downloads C4 200M dataset from Kaggle
- Supports custom Kaggle datasets
- Verifies download integrity
- Manages dataset storage

### 2. Grammar Preprocessor (`grammar_preprocessor.py`)
- Processes TSV files into grammar correction pairs
- Applies grammar rules and filtering
- Creates train/validation/test splits
- Outputs T5-ready JSONL files
- Generates processing statistics

### 3. Complete Pipeline (`pipeline.py`)
- Orchestrates the entire workflow
- Handles dependencies between steps
- Provides progress tracking
- Supports step-by-step execution

### 4. Training Components
- `config.py`: Configuration classes for training and inference
- `data_loader.py`: Data loading and preprocessing utilities
- `trainer.py`: Model training implementation with ROCm optimizations
- `evaluation.py`: Model evaluation and metrics computation
- `inference.py`: Inference utilities for trained models
- `main.py`: Main training script

## Usage Examples

### Training

```bash
# Complete pipeline with custom settings
python pipeline.py --dataset c4200m --max-samples 300000 --train-size 150000 --epochs 10

# Train with larger batch size (if you have more GPU memory)
python pipeline.py --step train --batch-size 32 --epochs 8

# Use a different model
python pipeline.py --step train --model-name t5-base --batch-size 8
```

### Inference

After training, use the model for grammar correction:

```bash
# Single sentence correction
python ./t5_finetuned/correct.py "I is going to store."

# Batch correction from file
python -m modeltrain_new.inference --input-file sentences.txt --output-file corrections.txt

# Interactive mode
python -m modeltrain_new.inference
```

## Configuration

### Pipeline Parameters

- `--dataset`: Dataset to download (default: c4200m)
- `--max-samples`: Maximum samples to process (default: 200000)
- `--train-size`: Maximum training samples (default: 120000)
- `--model-name`: Base model (default: t5-small)
- `--epochs`: Number of training epochs (default: 5)
- `--batch-size`: Training batch size (default: 16)

### Grammar Processing Parameters

- `--max-length`: Maximum sentence length in words (default: 50)
- `--min-length`: Minimum sentence length in words (default: 3)
- `--min-similarity`: Minimum similarity for grammar pairs (default: 0.5)
- `--max-similarity`: Maximum similarity for grammar pairs (default: 0.98)

## Output Files

The pipeline creates several output files:

### Processed Data (`./processed_data/`)
- `t5_gec_train.jsonl`: Training data in T5 format
- `t5_gec_val.jsonl`: Validation data
- `t5_gec_test.jsonl`: Test data
- `*_annotated.jsonl`: Annotated versions with error types
- `dataset_stats.json`: Processing statistics

### Trained Model (`./t5_finetuned/`)
- `pytorch_model.bin`: Trained model weights
- `config.json`: Model configuration
- `tokenizer.json`: Tokenizer files
- `correct.py`: Inference script
- `training_metrics.json`: Training metrics
- `generated_examples.json`: Example corrections

## ROCm Requirements

- Must run inside ROCm Docker container
- Access container with: `docker exec -it rocm /bin/bash`
- ROCm maps to CUDA in PyTorch, so we use `cuda` device

## Performance Tips

1. **Memory Management**:
   - Use FP16 to reduce memory usage
   - Adjust batch size based on GPU memory
   - Enable gradient checkpointing for large models

2. **Dataset Size**:
   - Start with smaller datasets (50k-100k samples) for testing
   - Increase `--max-samples` for better model quality
   - Balance `--train-size` with available training time

3. **Training Speed**:
   - Increase batch size if memory allows
   - Use gradient accumulation for larger effective batches
   - Monitor GPU utilization with `rocm-smi`

## Troubleshooting

### Common Issues

1. **Kaggle API Error**:
   - Ensure kaggle.json is in ~/.kaggle/ or current directory
   - Check Kaggle API credentials are valid
   - Verify internet connection

2. **Out of Memory**:
   - Reduce `--batch-size` (try 8 or 4)
   - Reduce `--max-samples` or `--train-size`
   - Enable gradient checkpointing

3. **No Grammar Corrections Found**:
   - Check TSV file format (tab-separated, two columns)
   - Verify input directory contains TSV files
   - Adjust similarity thresholds

4. **Slow Processing**:
   - Reduce `--max-samples` for faster testing
   - Use fewer workers if CPU is limited
   - Check disk I/O performance

## Example Output

```
============================================================================
GRAMMAR CORRECTION MODEL TRAINING PIPELINE
============================================================================
Dataset: c4200m
Max samples: 200,000
Train size: 120,000
Model: t5-small
Epochs: 5
Batch size: 16
============================================================================

STEP 1: DOWNLOADING DATASET
✓ Dataset download completed successfully

STEP 2: PREPROCESSING DATA
Found 12 TSV files
✓ Loaded 1,234,567 samples
✓ Valid grammar: 156,789 samples
✓ Data preprocessing completed successfully

STEP 3: TRAINING MODEL
✓ Model training completed successfully
Final validation ROUGE-L: 0.6543
Example accuracy: 75.0%

✓ PIPELINE COMPLETED SUCCESSFULLY
Total time: 02:15:30
Model saved to: ./t5_finetuned
Ready for inference!
```

## License

This project is licensed under the MIT License.