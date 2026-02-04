#!/usr/bin/env python3
"""
Inference module for T5 grammar correction
"""

import logging
import os
import sys
from typing import List, Optional

import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

from .config import InferenceConfig

logger = logging.getLogger(__name__)


class GrammarCorrector:
    """Grammar correction inference class"""
    
    def __init__(self, config: InferenceConfig):
        """Initialize the grammar corrector"""
        self.config = config
        
        # Load tokenizer and model
        logger.info(f"Loading model from: {config.model_path}")
        self.tokenizer = T5Tokenizer.from_pretrained(config.model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(config.model_path).to(config.device)
        
        # Set model to evaluation mode
        self.model.eval()
        
        logger.info(f"✓ Loaded model from: {config.model_path}")
        logger.info(f"✓ Device: {config.device}")
    
    def correct(self, text: str) -> str:
        """Correct grammar in a single text"""
        input_text = f"grammar: {text}"
        
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=self.config.max_length,
            padding="max_length",
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=self.config.max_length,
                num_beams=self.config.num_beams,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                do_sample=self.config.do_sample,
                early_stopping=self.config.early_stopping
            )
        
        correction = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return correction
    
    def batch_correct(self, texts: List[str], batch_size: int = 8) -> List[str]:
        """Correct grammar in multiple texts"""
        corrections = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            batch_corrections = [self.correct(text) for text in batch]
            corrections.extend(batch_corrections)
        
        return corrections
    
    def correct_from_file(self, input_file: str, output_file: str):
        """Correct grammar from input file and save to output file"""
        logger.info(f"Reading sentences from: {input_file}")
        
        # Read sentences from file
        with open(input_file, 'r', encoding='utf-8') as f:
            sentences = [line.strip() for line in f if line.strip()]
        
        logger.info(f"Processing {len(sentences)} sentences...")
        
        # Correct sentences
        corrections = self.batch_correct(sentences)
        
        # Save corrections
        with open(output_file, 'w', encoding='utf-8') as f:
            for original, corrected in zip(sentences, corrections):
                f.write(f"Original: {original}\n")
                f.write(f"Corrected: {corrected}\n\n")
        
        logger.info(f"✓ Corrections saved to: {output_file}")


def main():
    """Main function for command-line inference"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Grammar correction inference")
    parser.add_argument("text", nargs="*", help="Text to correct")
    parser.add_argument("--model-path", default="./t5_finetuned_rocm", 
                       help="Path to trained model")
    parser.add_argument("--device", default=None, 
                       help="Device to use (cuda/cpu)")
    parser.add_argument("--input-file", help="Input file with sentences")
    parser.add_argument("--output-file", help="Output file for corrections")
    parser.add_argument("--batch-size", type=int, default=8, 
                       help="Batch size for processing")
    
    args = parser.parse_args()
    
    # Create config
    config = InferenceConfig(
        model_path=args.model_path,
        device=args.device
    )
    
    # Initialize corrector
    corrector = GrammarCorrector(config)
    
    # Process based on arguments
    if args.input_file:
        if not args.output_file:
            logger.error("Output file required when using input file")
            sys.exit(1)
        corrector.correct_from_file(args.input_file, args.output_file)
    elif args.text:
        # Join text arguments
        text = " ".join(args.text)
        corrected = corrector.correct(text)
        print(f"Input: {text}")
        print(f"Corrected: {corrected}")
    else:
        # Interactive mode
        print("Grammar Correction Interactive Mode")
        print("Enter sentences to correct (type 'quit' to exit)")
        print("-" * 50)
        
        while True:
            try:
                text = input("Enter sentence: ")
                if text.lower() == 'quit':
                    break
                
                if not text.strip():
                    continue
                
                corrected = corrector.correct(text)
                print(f"Corrected: {corrected}")
                print()
            except KeyboardInterrupt:
                print("\nExiting...")
                break


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    main()