#!/usr/bin/env python3
"""
Evaluation module for T5 fine-tuning
"""

import json
import logging
import os
from typing import Dict, List, Tuple, Any

import numpy as np
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration

logger = logging.getLogger(__name__)


def compute_metrics(eval_pred, tokenizer: T5Tokenizer) -> Dict[str, float]:
    """Compute ROUGE and BLEU scores"""
    predictions, labels = eval_pred
    
    # Initialize metrics
    try:
        import evaluate
        rouge = evaluate.load("rouge")
        bleu = evaluate.load("bleu")
    except ImportError:
        logger.error("Please install evaluate package: pip install evaluate")
        return {}
    
    # Decode predictions
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    
    # Replace -100 in labels as they are ignored
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Compute ROUGE scores
    rouge_result = rouge.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        use_stemmer=True,
        use_aggregator=True
    )
    
    # Compute BLEU score
    try:
        bleu_result = bleu.compute(
            predictions=decoded_preds,
            references=[[ref] for ref in decoded_labels]
        )
    except:
        bleu_result = {"bleu": 0.0}
    
    # Combine results
    result = {
        "rouge1": rouge_result["rouge1"] * 100,
        "rouge2": rouge_result["rouge2"] * 100,
        "rougeL": rouge_result["rougeL"] * 100,
        "bleu": bleu_result["bleu"]
    }
    
    return {k: round(v, 4) for k, v in result.items()}


def generate_examples(
    model: T5ForConditionalGeneration,
    tokenizer: T5Tokenizer,
    examples: List[Dict],
    config,
    num_examples: int = 10
) -> Tuple[List[Dict], float]:
    """Generate corrections for example inputs"""
    model.eval()
    corrections = []
    
    with torch.no_grad():
        for i, example in enumerate(examples[:num_examples]):
            input_text = example['input']
            
            # Tokenize input
            inputs = tokenizer(
                input_text,
                return_tensors="pt",
                max_length=config.max_length,
                padding="max_length",
                truncation=True
            ).to(config.device)
            
            # Generate
            outputs = model.generate(
                **inputs,
                max_length=config.max_length,
                num_beams=config.num_beams,
                temperature=config.temperature,
                do_sample=True,
                top_p=config.top_p,
                top_k=config.top_k,
                early_stopping=True
            )
            
            # Decode
            correction = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            corrections.append({
                "input": example['input'],
                "expected": example['target'],
                "generated": correction,
                "match": correction.lower() == example['target'].lower()
            })
    
    # Calculate accuracy
    matches = sum(1 for c in corrections if c['match'])
    accuracy = (matches / len(corrections)) * 100
    
    logger.info(f"\nExample Corrections:")
    logger.info(f"Accuracy: {accuracy:.1f}% ({matches}/{len(corrections)})")
    
    for i, correction in enumerate(corrections[:5]):
        logger.info(f"\nExample {i+1}:")
        logger.info(f"  Input:     {correction['input']}")
        logger.info(f"  Expected:  {correction['expected']}")
        logger.info(f"  Generated: {correction['generated']}")
        logger.info(f"  Match:     {correction['match']}")
    
    return corrections, accuracy


def save_examples(corrections: List[Dict], output_dir: str):
    """Save generated examples to file"""
    examples_path = os.path.join(output_dir, "generated_examples.json")
    with open(examples_path, 'w') as f:
        json.dump(corrections, f, indent=2)
    
    logger.info(f"✓ Generated examples saved to: {examples_path}")


def create_inference_script(config):
    """Create inference script for model deployment"""
    inference_script = '''#!/usr/bin/env python3
"""
Grammar Correction Inference Script
Usage: python correct.py "I is going to store."
"""

import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import sys
import os

class GrammarCorrector:
    def __init__(self, model_path="./t5_finetuned_rocm", device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = torch.device(device)
        self.tokenizer = T5Tokenizer.from_pretrained(model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(model_path).to(self.device)
        self.model.eval()
        
    def correct(self, text, max_length=64, num_beams=5):
        input_text = f"grammar: {text}"
        
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=max_length,
            padding="max_length",
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                temperature=0.9,
                do_sample=True,
                early_stopping=True
            )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python correct.py \\"sentence to correct\\"")
        print("Example: python correct.py \\"I is going to store.\\"")
        sys.exit(1)
    
    corrector = GrammarCorrector()
    sentence = " ".join(sys.argv[1:])
    corrected = corrector.correct(sentence)
    
    print(f"Input: {sentence}")
    print(f"Corrected: {corrected}")
'''
    
    # Save inference script
    script_path = os.path.join(config.output_dir, "correct.py")
    with open(script_path, 'w') as f:
        f.write(inference_script)
    
    # Make it executable
    os.chmod(script_path, 0o755)
    
    logger.info(f"✓ Inference script created: {script_path}")
    logger.info("\nTo use the model:")
    logger.info(f"  python {script_path} \\"I is going to store.\\"")


def print_final_summary(
    config,
    eval_results: Dict[str, Any],
    accuracy: float,
    training_time: float
):
    """Print final training summary"""
    hours = int(training_time // 3600)
    minutes = int((training_time % 3600) // 60)
    seconds = int(training_time % 60)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Model saved to: {config.output_dir}")
    print(f"Training time: {hours:02d}:{minutes:02d}:{seconds:02d}")
    print(f"Final validation ROUGE-L: {eval_results.get('eval_rougeL', 0):.4f}")
    print(f"Example accuracy: {accuracy:.1f}%")
    
    print("\nFiles created:")
    for file in os.listdir(config.output_dir):
        if os.path.isfile(os.path.join(config.output_dir, file)):
            print(f"  - {file}")
    
    print("\n" + "="*60)
    print("NEXT STEPS")
    print("="*60)
    print("1. Test the model with new sentences:")
    print(f"   python {os.path.join(config.output_dir, 'correct.py')} \\"Your sentence here\\"")
    print("\n2. For batch processing, modify the inference script")
    print("\n3. To improve performance:")
    print("   - Increase training epochs")
    print("   - Use more training data")
    print("   - Experiment with learning rate")
    print("\n4. For deployment:")
    print("   - Export model to ONNX format")
    print("   - Create API endpoint")
    print("="*60)