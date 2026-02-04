#!/usr/bin/env python3
"""
PyTorch and Dataset Setup Script

This script contains:
1. PyTorch/ROCm environment check
2. Kaggle dataset download
3. Dataset preprocessing utilities
"""

import torch
import os
import json
import kagglehub
import shutil


def check_environment():
    """Verify PyTorch installation and GPU availability"""
    print("=== Environment Check ===")
    print("Torch version:", torch.__version__)
    print("ROCm version:", torch.version.hip)
    print("CUDA available:", torch.cuda.is_available())
    print("Device count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("Device name:", torch.cuda.get_device_name(0))
    print()


def setup_kaggle_credentials():
    """Configure Kaggle credentials"""
    print("=== Kaggle API Setup ===")
    
    # Kaggle credentials
    kaggle_credentials = {
        "username": "balaji48738",
        "key": "53581e62b682acb768bf9b2c824aff8a"
    }

    # Create .kaggle directory if it doesn't exist
    kaggle_dir = os.path.expanduser('~/.kaggle')
    os.makedirs(kaggle_dir, exist_ok=True)

    # Write credentials
    with open(os.path.join(kaggle_dir, 'kaggle.json'), 'w') as f:
        json.dump(kaggle_credentials, f)

    # Set proper permissions
    os.chmod(os.path.join(kaggle_dir, 'kaggle.json'), 0o600)

    print("Kaggle credentials configured")
    print()


def download_dataset(target_path="/root/p1/dataset"):
    """Download the C4-200M dataset from Kaggle"""
    print("=== Download Dataset ===")
    
    # Download latest version
    path = kagglehub.dataset_download("dariocioni/c4200m")
    print("Path to dataset files:", path)

    # Copy to target location
    shutil.copytree(path, target_path, dirs_exist_ok=True)
    print("Dataset copied to:", target_path)
    print()


def main():
    """Main execution function"""
    print("Starting PyTorch and Dataset Setup\n")
    
    # 1. Environment check
    check_environment()
    
    # 2. Setup Kaggle credentials
    setup_kaggle_credentials()
    
    # 3. Download dataset
    download_dataset()
    
    print("Setup completed successfully!")


if __name__ == "__main__":
    main()