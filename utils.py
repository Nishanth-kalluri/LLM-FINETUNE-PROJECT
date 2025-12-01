"""
Utility functions for LLM Classification Finetuning.
"""

from pathlib import Path
import pandas as pd
import torch
from transformers import BertTokenizer

from src.config import Config, get_device


def check_environment():
    """Check the environment setup and print diagnostic information."""
    print("=" * 60)
    print("🔍 Environment Check")
    print("=" * 60)
    
    # Python packages
    print("\n📦 Package Versions:")
    print(f"   PyTorch: {torch.__version__}")
    
    try:
        import pytorch_lightning as pl
        print(f"   PyTorch Lightning: {pl.__version__}")
    except ImportError:
        print("   PyTorch Lightning: NOT INSTALLED")
    
    try:
        import transformers
        print(f"   Transformers: {transformers.__version__}")
    except ImportError:
        print("   Transformers: NOT INSTALLED")
    
    # Device info
    print("\n🖥️ Device Information:")
    device = get_device()
    print(f"   Available device: {device}")
    
    if device.type == 'cuda':
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"   GPU Count: {torch.cuda.device_count()}")
    elif device.type == 'mps':
        print("   Using Apple Silicon (MPS)")
    else:
        print("   No GPU available, using CPU")
    
    # Data files
    config = Config()
    print("\n📁 Data Files:")
    print(f"   Data directory: {config.DATA_PATH}")
    print(f"   train.csv exists: {config.train_file.exists()}")
    print(f"   test.csv exists: {config.test_file.exists()}")
    
    # Model availability
    print("\n🤖 Model Check:")
    try:
        print(f"   Checking BERT model: {config.MODEL_NAME}")
        tokenizer = BertTokenizer.from_pretrained(config.MODEL_NAME)
        print(f"   ✅ Model available (vocab size: {len(tokenizer)})")
    except Exception as e:
        print(f"   ❌ Error loading model: {e}")
    
    print("\n" + "=" * 60)


def preview_data(file_path: str, n_rows: int = 5):
    """Preview data from a CSV file."""
    path = Path(file_path)
    if not path.exists():
        print(f"❌ File not found: {file_path}")
        return
    
    df = pd.read_csv(path)
    print(f"\n📊 Preview of {path.name}")
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {df.columns.tolist()}")
    print(f"\nFirst {n_rows} rows:")
    print(df.head(n_rows))
    
    if 'winner_model_a' in df.columns:
        print("\n🏷️ Label distribution:")
        print(f"   Model A wins: {df['winner_model_a'].sum()}")
        print(f"   Model B wins: {df['winner_model_b'].sum()}")
        print(f"   Ties: {df['winner_tie'].sum()}")


def estimate_training_time(n_samples: int, batch_size: int = 16, epochs: int = 2):
    """Estimate training time based on sample count."""
    # Rough estimates based on typical hardware
    device = get_device()
    
    batches_per_epoch = n_samples // batch_size
    
    if device.type == 'cuda':
        # Estimate ~0.5-1 second per batch on modern GPU
        seconds_per_batch = 0.75
    else:
        # Estimate ~3-5 seconds per batch on CPU
        seconds_per_batch = 4.0
    
    total_seconds = batches_per_epoch * epochs * seconds_per_batch
    
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    
    print(f"\n⏱️ Estimated Training Time")
    print(f"   Samples: {n_samples}")
    print(f"   Batches per epoch: {batches_per_epoch}")
    print(f"   Total epochs: {epochs}")
    print(f"   Device: {device}")
    print(f"   Estimated time: ~{hours}h {minutes}m")


if __name__ == "__main__":
    check_environment()
    
    # Preview data if available
    config = Config()
    if config.train_file.exists():
        preview_data(str(config.train_file))
        
        # Estimate training time
        df = pd.read_csv(config.train_file)
        estimate_training_time(len(df))
