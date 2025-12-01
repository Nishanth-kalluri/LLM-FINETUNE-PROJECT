"""
Inference script for LLM Classification Finetuning.
Run this script to generate predictions on test data.

Usage:
    python inference.py --checkpoint path/to/checkpoint.ckpt
    python inference.py --checkpoint checkpoints/llm-classification-epoch=00-val_acc=0.44.ckpt
"""

import warnings
warnings.filterwarnings('ignore', message='.*overflowing tokens.*')

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm

# Local imports
from src.config import Config, set_seed, get_device
from src.model import LLMClassificationModel
from src.dataset import TestDataset, TestCollateFunction
from src.data_module import load_test_data


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Run inference with trained model')
    
    # Required arguments
    parser.add_argument(
        '--checkpoint', 
        type=str, 
        required=True,
        help='Path to model checkpoint'
    )
    
    # Optional arguments
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for inference')
    parser.add_argument('--max_length', type=int, default=512, help='Max sequence length')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--data_path', type=str, default=None, help='Path to data directory')
    parser.add_argument('--output_file', type=str, default=None, help='Output submission file')
    
    return parser.parse_args()


def run_inference(
    checkpoint_path: str,
    test_data: pd.DataFrame,
    tokenizer,
    batch_size: int = 32,
    max_length: int = 512,
    num_workers: int = 4,
    device: torch.device = None
) -> pd.DataFrame:
    """
    Run inference on test data.
    
    Args:
        checkpoint_path: Path to model checkpoint
        test_data: Test DataFrame
        tokenizer: HuggingFace tokenizer
        batch_size: Batch size for inference
        max_length: Maximum sequence length
        num_workers: Number of workers for DataLoader
        device: Device to run inference on
        
    Returns:
        DataFrame with predictions
    """
    print("🔍 Starting inference...")
    
    # Determine device
    if device is None:
        device = get_device()
    
    # Load the model checkpoint
    print(f"📥 Loading model from: {checkpoint_path}")
    model = LLMClassificationModel.load_from_checkpoint(checkpoint_path)
    model.eval()
    model.freeze()
    model.to(device)
    print(f"✅ Model loaded and moved to {device}")
    
    # Create test dataset and dataloader
    test_dataset = TestDataset(test_data, tokenizer, max_length=max_length)
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=TestCollateFunction(tokenizer, max_length),
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Perform inference
    print(f"🔍 Running inference on {len(test_dataset)} samples...")
    all_predictions = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Get logits
            logits = model(
                batch['prompt_input_ids'], batch['prompt_attention_mask'],
                batch['model_a_input_ids'], batch['model_a_attention_mask'],
                batch['model_b_input_ids'], batch['model_b_attention_mask']
            )
            
            # Apply softmax to get probabilities
            probabilities = F.softmax(logits, dim=-1)
            all_predictions.append(probabilities.cpu())
    
    # Concatenate all predictions
    all_predictions = torch.cat(all_predictions, dim=0)
    
    # Extract probabilities for each class
    winner_model_a_probs = all_predictions[:, 0].numpy()  # Class 0: model_a wins
    winner_model_b_probs = all_predictions[:, 1].numpy()  # Class 1: model_b wins
    winner_tie_probs = all_predictions[:, 2].numpy()      # Class 2: tie
    
    # Create submission dataframe
    submission = pd.DataFrame({
        'id': test_data['id'],
        'winner_model_a': winner_model_a_probs,
        'winner_model_b': winner_model_b_probs,
        'winner_tie': winner_tie_probs
    })
    
    return submission


def validate_submission(submission: pd.DataFrame) -> bool:
    """
    Validate the submission DataFrame.
    
    Args:
        submission: Submission DataFrame
        
    Returns:
        True if valid, False otherwise
    """
    print("\n🔍 Validating submission...")
    
    # Check for NaN values
    has_nan = submission.isnull().any().any()
    if has_nan:
        print("❌ Submission contains NaN values!")
        return False
    
    # Check probability ranges
    prob_cols = ['winner_model_a', 'winner_model_b', 'winner_tie']
    all_positive = (submission[prob_cols] >= 0).all().all()
    all_bounded = (submission[prob_cols] <= 1).all().all()
    
    if not all_positive or not all_bounded:
        print("❌ Probabilities out of [0, 1] range!")
        return False
    
    # Check probability sums
    prob_sums = submission[prob_cols].sum(axis=1)
    sums_valid = ((prob_sums - 1.0).abs() < 1e-5).all()
    
    if not sums_valid:
        print(f"⚠️ Warning: Probability sums not exactly 1.0")
        print(f"   Min: {prob_sums.min():.6f}, Max: {prob_sums.max():.6f}")
    
    print("✅ Submission validation passed!")
    return True


def print_submission_stats(submission: pd.DataFrame) -> None:
    """Print statistics about the submission."""
    print("\n📈 Submission Statistics:")
    print(f"   Total samples: {len(submission)}")
    print("\n📊 Probability distributions:")
    print(f"   Model A wins - Mean: {submission['winner_model_a'].mean():.4f}, "
          f"Std: {submission['winner_model_a'].std():.4f}")
    print(f"   Model B wins - Mean: {submission['winner_model_b'].mean():.4f}, "
          f"Std: {submission['winner_model_b'].std():.4f}")
    print(f"   Ties        - Mean: {submission['winner_tie'].mean():.4f}, "
          f"Std: {submission['winner_tie'].std():.4f}")
    
    # Predicted class distribution
    predicted_classes = submission[['winner_model_a', 'winner_model_b', 'winner_tie']].idxmax(axis=1)
    print("\n🏷️ Predicted class distribution:")
    print(predicted_classes.value_counts())


def main():
    """Main inference function."""
    # Parse arguments
    args = parse_args()
    
    # Initialize configuration
    config = Config()
    if args.data_path is not None:
        config.DATA_PATH = Path(args.data_path)
    
    # Set random seed
    set_seed(config.SEED)
    
    print("\n" + "=" * 60)
    print("🔮 LLM Classification Finetuning - Inference")
    print("=" * 60)
    
    # Check checkpoint exists
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return
    
    # Check test data exists
    if not config.test_file.exists():
        print(f"❌ Test data not found: {config.test_file}")
        print("Please place test.csv in the data/ directory.")
        return
    
    # Load test data
    test_data = load_test_data(config.test_file)
    
    # Initialize tokenizer
    print(f"\n🔤 Loading tokenizer: {config.MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    
    # Run inference
    submission = run_inference(
        checkpoint_path=str(checkpoint_path),
        test_data=test_data,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers
    )
    
    # Validate submission
    validate_submission(submission)
    
    # Print statistics
    print_submission_stats(submission)
    
    # Preview submission
    print("\n📋 Submission preview:")
    print(submission.head())
    
    # Save submission
    output_file = args.output_file if args.output_file else config.submission_file
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    submission.to_csv(output_path, index=False)
    print(f"\n✅ Submission saved to: {output_path}")
    
    print("\n" + "=" * 60)
    print("🎉 Inference completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
