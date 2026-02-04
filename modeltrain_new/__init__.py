"""
T5 Fine-tuning Package for Grammar Correction with ROCm Support

This package provides modular components for fine-tuning T5 models on grammar correction
tasks using ROCm on AMD MI300X GPUs.

Modules:
- config: Configuration classes for training and inference
- data_loader: Data loading and preprocessing utilities
- trainer: Model training implementation with ROCm optimizations
- evaluation: Model evaluation and metrics computation
- inference: Inference utilities for trained models

Usage:
    from modeltrain_new import main
    
    # Run training
    main.main()
"""

__version__ = "1.0.0"
__author__ = "T5 Fine-tuning Team"