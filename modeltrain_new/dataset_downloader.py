#!/usr/bin/env python3
"""
Dataset downloader for grammar correction
Downloads and extracts datasets for T5 fine-tuning
"""

import os
import shutil
import logging
from pathlib import Path
from typing import Optional

try:
    import kagglehub
except ImportError:
    kagglehub = None

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('dataset_download.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class DatasetDownloader:
    """Download and manage datasets for grammar correction"""
    
    def __init__(self, target_dir: str = "./dataset"):
        self.target_dir = Path(target_dir)
        self.target_dir.mkdir(parents=True, exist_ok=True)
        
    def download_c4_dataset(self) -> bool:
        """Download C4 200M dataset from Kaggle"""
        if kagglehub is None:
            logger.error("kagglehub not installed. Install with: pip install kagglehub")
            return False
            
        try:
            logger.info("Downloading C4 200M dataset from Kaggle...")
            logger.info("This may take several minutes...")
            
            # Download latest version
            path = kagglehub.dataset_download("dariocioni/c4200m")
            logger.info(f"Dataset downloaded to: {path}")
            
            # Copy to target directory
            if os.path.exists(self.target_dir):
                shutil.rmtree(self.target_dir)
                
            shutil.copytree(path, self.target_dir, dirs_exist_ok=True)
            logger.info(f"✓ Dataset copied to: {self.target_dir}")
            
            # List downloaded files
            files = list(self.target_dir.glob("*"))
            logger.info(f"Downloaded files ({len(files)}):")
            for file in files[:10]:  # Show first 10 files
                size_mb = file.stat().st_size / (1024 * 1024) if file.is_file() else 0
                logger.info(f"  {file.name} ({size_mb:.1f} MB)")
            if len(files) > 10:
                logger.info(f"  ... and {len(files) - 10} more files")
                
            return True
            
        except Exception as e:
            logger.error(f"Failed to download dataset: {e}")
            return False
    
    def download_custom_dataset(self, dataset_id: str, target_subdir: Optional[str] = None) -> bool:
        """Download a custom dataset from Kaggle"""
        if kagglehub is None:
            logger.error("kagglehub not installed. Install with: pip install kagglehub")
            return False
            
        try:
            logger.info(f"Downloading dataset: {dataset_id}")
            
            # Download dataset
            path = kagglehub.dataset_download(dataset_id)
            logger.info(f"Dataset downloaded to: {path}")
            
            # Determine target directory
            if target_subdir:
                target = self.target_dir / target_subdir
            else:
                target = self.target_dir / dataset_id.replace("/", "_")
                
            target.mkdir(parents=True, exist_ok=True)
            
            # Copy files
            for item in Path(path).iterdir():
                if item.is_file():
                    shutil.copy2(item, target)
                elif item.is_dir():
                    shutil.copytree(item, target / item.name, dirs_exist_ok=True)
                    
            logger.info(f"✓ Dataset copied to: {target}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to download dataset {dataset_id}: {e}")
            return False
    
    def verify_dataset(self) -> bool:
        """Verify that dataset files exist and are readable"""
        if not self.target_dir.exists():
            logger.error(f"Dataset directory does not exist: {self.target_dir}")
            return False
            
        # Look for TSV files
        tsv_files = list(self.target_dir.glob("*.tsv*"))
        if not tsv_files:
            # Look in subdirectories
            for subdir in self.target_dir.iterdir():
                if subdir.is_dir():
                    tsv_files.extend(list(subdir.glob("*.tsv*")))
                    
        if not tsv_files:
            logger.error("No TSV files found in dataset directory")
            return False
            
        logger.info(f"✓ Found {len(tsv_files)} TSV files")
        
        # Check file sizes
        total_size = 0
        for file in tsv_files:
            size = file.stat().st_size
            total_size += size
            logger.info(f"  {file.name}: {size / (1024*1024):.1f} MB")
            
        logger.info(f"Total dataset size: {total_size / (1024*1024*1024):.2f} GB")
        return True
    
    def list_files(self) -> list:
        """List all files in the dataset directory"""
        if not self.target_dir.exists():
            return []
            
        files = []
        for item in self.target_dir.rglob("*"):
            if item.is_file():
                files.append(str(item.relative_to(self.target_dir)))
                
        return sorted(files)


def main():
    """Main function for dataset downloading"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Download datasets for grammar correction")
    parser.add_argument("--dataset", type=str, default="c4200m",
                        help="Dataset to download (c4200m or custom kaggle dataset)")
    parser.add_argument("--target-dir", type=str, default="./dataset",
                        help="Target directory for dataset")
    parser.add_argument("--verify-only", action="store_true",
                        help="Only verify existing dataset")
    parser.add_argument("--list-files", action="store_true",
                        help="List files in dataset directory")
    
    args = parser.parse_args()
    
    # Initialize downloader
    downloader = DatasetDownloader(args.target_dir)
    
    if args.list_files:
        files = downloader.list_files()
        print(f"\nFiles in {args.target_dir}:")
        for file in files:
            print(f"  {file}")
        print(f"\nTotal: {len(files)} files")
        return
    
    if args.verify_only:
        success = downloader.verify_dataset()
        if success:
            print("✓ Dataset verification successful")
        else:
            print("❌ Dataset verification failed")
        return
    
    # Download dataset
    logger.info("="*60)
    logger.info("DATASET DOWNLOADER")
    logger.info("="*60)
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Target directory: {args.target_dir}")
    logger.info("="*60)
    
    if args.dataset == "c4200m":
        success = downloader.download_c4_dataset()
    else:
        success = downloader.download_custom_dataset(args.dataset)
    
    if success:
        # Verify download
        if downloader.verify_dataset():
            logger.info("="*60)
            logger.info("✓ DOWNLOAD COMPLETE")
            logger.info("="*60)
            logger.info(f"Dataset ready in: {args.target_dir}")
            logger.info("Next step: Run preprocessing script")
        else:
            logger.error("Download completed but verification failed")
    else:
        logger.error("Download failed")


if __name__ == "__main__":
    main()