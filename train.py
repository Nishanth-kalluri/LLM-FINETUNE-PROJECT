"""
Training script for LLM Classification Finetuning.
Run this script to train the model on your local machine.

Usage:
    python train.py
    python train.py --epochs 5 --batch_size 8
"""

import warnings
warnings.filterwarnings('ignore')  # Suppress all warnings for cleaner output

import argparse
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from transformers import AutoTokenizer

# Local imports
from src.config import Config, set_seed, print_config, get_device
from src.model import LLMClassificationModel
from src.data_module import LLMDataModule, load_and_split_data


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train LLM Classification Model')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--max_length', type=int, default=None, help='Max sequence length')
    
    # Model parameters
    parser.add_argument('--model_name', type=str, default=None, help='BERT model name')
    parser.add_argument('--hidden_dim', type=int, default=None, help='Hidden dimension')
    parser.add_argument('--dropout', type=float, default=None, help='Dropout rate')
    
    # Other settings
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--num_workers', type=int, default=None, help='Number of workers')
    parser.add_argument('--no_mixed_precision', action='store_true', help='Disable mixed precision')
    parser.add_argument('--early_stopping', action='store_true', help='Enable early stopping')
    parser.add_argument('--patience', type=int, default=3, help='Early stopping patience')
    
    # Paths
    parser.add_argument('--data_path', type=str, default=None, help='Path to data directory')
    parser.add_argument('--output_dir', type=str, default=None, help='Path to output directory')
    
    return parser.parse_args()


def update_config_from_args(config: Config, args) -> Config:
    """Update configuration from command line arguments."""
    if args.epochs is not None:
        config.MAX_EPOCHS = args.epochs
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.lr is not None:
        config.LEARNING_RATE = args.lr
    if args.max_length is not None:
        config.MAX_LENGTH = args.max_length
    if args.model_name is not None:
        config.MODEL_NAME = args.model_name
    if args.hidden_dim is not None:
        config.HIDDEN_DIM = args.hidden_dim
    if args.dropout is not None:
        config.DROPOUT_RATE = args.dropout
    if args.seed is not None:
        config.SEED = args.seed
    if args.num_workers is not None:
        config.NUM_WORKERS = args.num_workers
    if args.no_mixed_precision:
        config.USE_MIXED_PRECISION = False
    if args.data_path is not None:
        config.DATA_PATH = Path(args.data_path)
    if args.output_dir is not None:
        config.OUTPUT_DIR = Path(args.output_dir)
        
    return config


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    # Initialize configuration
    config = Config()
    config = update_config_from_args(config, args)
    
    # Set random seed
    set_seed(config.SEED)
    
    # Print configuration
    print("\n" + "=" * 60)
    print("🚀 LLM Classification Finetuning - Training")
    print("=" * 60)
    print_config(config)
    
    # Check device
    device = get_device()
    print(f"\n🖥️ Using device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Check for training data
    if not config.train_file.exists():
        print(f"\n❌ Training data not found at: {config.train_file}")
        print("Please download the data from Kaggle and place it in the data/ directory.")
        print("Expected files: train.csv, test.csv")
        return
    
    # Load and split data
    print("\n" + "-" * 60)
    train_df, val_df = load_and_split_data(
        config.train_file,
        test_size=config.TEST_SIZE,
        seed=config.SEED
    )
    
    # Initialize tokenizer
    print("\n" + "-" * 60)
    print(f"🔤 Loading tokenizer: {config.MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    print(f"   Vocabulary size: {len(tokenizer)}")
    
    # Initialize data module
    print("\n" + "-" * 60)
    data_module = LLMDataModule(
        train_df=train_df,
        val_df=val_df,
        tokenizer=tokenizer,
        batch_size=config.BATCH_SIZE,
        max_length=config.MAX_LENGTH,
        num_workers=config.NUM_WORKERS
    )
    
    # Initialize model
    print("\n" + "-" * 60)
    model = LLMClassificationModel(
        model_name=config.MODEL_NAME,
        learning_rate=config.LEARNING_RATE,
        hidden_dim=config.HIDDEN_DIM,
        num_classes=config.NUM_CLASSES,
        dropout_rate=config.DROPOUT_RATE,
        scheduler_step_size=config.SCHEDULER_STEP_SIZE,
        scheduler_gamma=config.SCHEDULER_GAMMA
    )
    
    # Set up callbacks
    callbacks = []
    
    # Model checkpoint
    checkpoint_callback = ModelCheckpoint(
        monitor='val_acc',
        dirpath=str(config.CHECKPOINT_DIR),
        filename='llm-classification-{epoch:02d}-{val_acc:.4f}',
        save_top_k=3,
        mode='max',
        verbose=True
    )
    callbacks.append(checkpoint_callback)
    
    # Early stopping (optional)
    if args.early_stopping:
        early_stopping = EarlyStopping(
            monitor='val_acc',
            patience=args.patience,
            mode='max',
            verbose=True
        )
        callbacks.append(early_stopping)
        print(f"⏹️ Early stopping enabled with patience={args.patience}")
    
    # Set up logger
    logger = TensorBoardLogger(
        save_dir=str(config.OUTPUT_DIR),
        name='tb_logs',
        version='llm_classification'
    )
    
    # Initialize trainer - auto-detect GPU
    print("\n" + "-" * 60)
    print("🏋️ Initializing PyTorch Lightning Trainer...")
    
    # Use GPU if available, otherwise CPU
    accelerator = 'gpu' if torch.cuda.is_available() else 'cpu'
    
    trainer = pl.Trainer(
        max_epochs=config.MAX_EPOCHS,
        accelerator=accelerator,
        devices=1,
        precision='16-mixed' if torch.cuda.is_available() else 32,  # Mixed precision on GPU
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=config.LOG_EVERY_N_STEPS,
        val_check_interval=config.VAL_CHECK_INTERVAL,
        gradient_clip_val=1.0,  # Clip gradients to prevent instability
        accumulate_grad_batches=config.ACCUMULATE_GRAD_BATCHES,  # Gradient accumulation
        enable_progress_bar=True,
        enable_model_summary=False,
    )
    
    print(f"   Max epochs: {config.MAX_EPOCHS}")
    print(f"   Accelerator: {accelerator.upper()}")
    print(f"   Batch size: {config.BATCH_SIZE} (effective: {config.BATCH_SIZE * config.ACCUMULATE_GRAD_BATCHES})")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Mixed precision: Enabled (FP16)")
    print(f"   Gradient clipping: 1.0")
    print(f"   Validation: Once per epoch")
    
    # Train the model
    print("\n" + "=" * 60)
    print("🚀 Starting training...")
    print("=" * 60 + "\n")
    
    trainer.fit(model, data_module)
    
    # Print results
    print("\n" + "=" * 60)
    print("✅ Training completed!")
    print("=" * 60)
    print(f"📁 Best model saved at: {checkpoint_callback.best_model_path}")
    print(f"🎯 Best validation accuracy: {checkpoint_callback.best_model_score:.4f}")
    print(f"📊 TensorBoard logs: {config.OUTPUT_DIR / 'tb_logs'}")
    print("\nTo view TensorBoard logs, run:")
    print(f"   tensorboard --logdir {config.OUTPUT_DIR / 'tb_logs'}")
    
    return checkpoint_callback.best_model_path


if __name__ == "__main__":
    main()
