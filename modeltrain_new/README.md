# T5 Fine-tuning for Grammar Correction with ROCm

This package provides a modular implementation for fine-tuning T5 models on grammar correction tasks using ROCm on AMD MI300X GPUs.

## Features

- **ROCm Optimization**: Specifically configured for AMD MI300X GPUs through ROCm
- **Modular Design**: Separate modules for configuration, data loading, training, evaluation, and inference
- **Mixed Precision**: FP16 support for improved performance on ROCm
- **Comprehensive Evaluation**: ROUGE and BLEU metrics with example generation
- **Easy Deployment**: Includes inference script for model deployment

## Installation

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training

To train a T5 model for grammar correction:

```bash
# Inside ROCm container
docker exec -it rocm /bin/bash

# Run training with default settings
python main.py

# Or with custom parameters
python main.py --data-dir ./processed_best --output-dir ./my_model --epochs 10 --batch-size 32
```

### Inference

After training, use the model for grammar correction:

```bash
# Single sentence correction
python correct.py "I is going to store."

# Batch correction from file
python -m modeltrain_new.inference --input-file sentences.txt --output-file corrections.txt

# Interactive mode
python -m modeltrain_new.inference
```

## Module Structure

- `config.py`: Configuration classes for training and inference
- `data_loader.py`: Data loading and preprocessing utilities
- `trainer.py`: Model training implementation with ROCm optimizations
- `evaluation.py`: Model evaluation and metrics computation
- `inference.py`: Inference utilities for trained models
- `main.py`: Main training script

## ROCm Requirements

- Must run inside ROCm Docker container
- Access container with: `docker exec -it rocm /bin/bash`
- ROCm maps to CUDA in PyTorch, so we use `cuda` device

## Configuration

### Training Parameters

- `model_name`: Base model (default: t5-small)
- `data_dir`: Directory with processed data
- `output_dir`: Output directory for model
- `batch_size`: Training batch size
- `num_epochs`: Number of training epochs
- `learning_rate`: Learning rate
- `fp16`: Use mixed precision (recommended for ROCm)

### Inference Parameters

- `model_path`: Path to trained model
- `device`: Device to use (cuda/cpu)
- `max_length`: Maximum sequence length
- `num_beams`: Number of beams for generation

## Performance Tips

1. **Memory Management**:
   - Use FP16 to reduce memory usage
   - Enable gradient checkpointing for large models
   - Adjust batch size based on GPU memory

2. **ROCm Optimization**:
   - Use `group_by_length=True` to minimize padding
   - Enable `gradient_accumulation_steps` for larger effective batches
   - Monitor GPU memory with `rocm-smi`

3. **Training Speed**:
   - Increase `dataloader_num_workers` for faster data loading
   - Use `optim="adamw_torch"` for better ROCm performance

## Troubleshooting

### Common Issues

1. **Out of Memory**:
   - Reduce batch size
   - Enable gradient checkpointing
   - Use FP16 mixed precision

2. **Slow Training**:
   - Check ROCm driver version
   - Verify GPU is being used (not CPU)
   - Increase batch size if memory allows

3. **Environment Issues**:
   - Ensure running inside ROCm container
   - Verify PyTorch was built with ROCm support
   - Check GPU is visible to PyTorch

## Example Output

```
============================================================================
TRAINING COMPLETE
============================================================================
Model saved to: ./t5_finetuned_rocm
Training time: 01:23:45
Final validation ROUGE-L: 0.6543
Example accuracy: 75.0%

Files created:
  - config.json
  - pytorch_model.bin
  - training_args.bin
  - tokenizer.json
  - correct.py
  - generated_examples.json
  - training_metrics.json
  - validation_results.json
```

## License

This project is licensed under the MIT License.