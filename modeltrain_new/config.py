#!/usr/bin/env python3
"""
Configuration module for T5 fine-tuning with ROCm support
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainingConfig:
    """Configuration for model training with ROCm"""
    
    # Model settings
    model_name: str = "t5-small"
    tokenizer_name: str = "t5-small"
    
    # Data settings
    data_dir: str = "./processed_best"
    output_dir: str = "./t5_finetuned_rocm"
    cache_dir: str = "./cache"
    
    # Training hyperparameters
    batch_size: int = 16
    gradient_accumulation_steps: int = 4
    num_epochs: int = 5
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
    
    # Mixed precision (FP16 for ROCm)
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
        
        # Set device (ROCm maps to CUDA in PyTorch)
        import torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Set mixed precision
        if self.bf16:
            self.fp16 = False
    
    def verify_rocm_environment(self) -> bool:
        """Verify running in ROCm environment"""
        # Check for ROCm environment indicators
        rocm_indicators = [
            '/opt/rocm' in os.environ.get('PATH', ''),
            'HIP_VISIBLE_DEVICES' in os.environ,
            os.path.exists('/opt/rocm')
        ]
        
        return any(rocm_indicators)
    
    def print_config(self):
        """Print configuration details"""
        print("="*60)
        print("TRAINING CONFIGURATION")
        print("="*60)
        print(f"Model: {self.model_name}")
        print(f"Data directory: {self.data_dir}")
        print(f"Output directory: {self.output_dir}")
        print(f"Batch size: {self.batch_size}")
        print(f"Gradient accumulation: {self.gradient_accumulation_steps}")
        print(f"Effective batch size: {self.batch_size * self.gradient_accumulation_steps}")
        print(f"Epochs: {self.num_epochs}")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Device: {self.device}")
        print(f"Mixed precision: {'FP16' if self.fp16 else 'BF16' if self.bf16 else 'None'}")
        print("="*60)


@dataclass
class InferenceConfig:
    """Configuration for model inference"""
    
    model_path: str = "./t5_finetuned_rocm"
    device: Optional[str] = None
    max_length: int = 64
    num_beams: int = 5
    temperature: float = 0.9
    top_p: float = 0.95
    top_k: int = 50
    do_sample: bool = True
    early_stopping: bool = True
    
    def __post_init__(self):
        """Set device if not provided"""
        if self.device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"