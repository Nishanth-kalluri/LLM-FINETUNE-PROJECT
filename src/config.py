"""
Configuration module for LLM Classification Finetuning.
Contains all hyperparameters and configuration settings.
"""

import os
import sys
import random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch


# Default num_workers: 0 on Windows (multiprocessing issues), 4 on Linux/Mac
DEFAULT_NUM_WORKERS = 0 if sys.platform == 'win32' else 4


@dataclass
class Config:
    """Configuration class for LLM Classification Finetuning."""
    
    # Paths - Local format (adjust these for your setup)
    BASE_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    DATA_PATH: Optional[Path] = None
    OUTPUT_DIR: Optional[Path] = None
    CHECKPOINT_DIR: Optional[Path] = None
    
    # Model - Will download from HuggingFace if not found locally
    MODEL_NAME: str = "microsoft/deberta-v3-base"  # DeBERTa-v3-base for better performance
    
    # Training parameters
    BATCH_SIZE: int = 4  # Reduced for VRAM constraints
    MAX_LENGTH: int = 384  # Reduced to fit in memory (still better than 256)
    LEARNING_RATE: float = 2e-5  # Lower LR for fine-tuning
    MAX_EPOCHS: int = 5  # More epochs for better convergence
    NUM_WORKERS: int = DEFAULT_NUM_WORKERS  # 0 on Windows to avoid multiprocessing issues
    HIDDEN_DIM: int = 512  # Larger classifier head for better capacity
    NUM_CLASSES: int = 3
    DROPOUT_RATE: float = 0.2  # Moderate dropout
    GRADIENT_CLIP_VAL: float = 1.0
    ACCUMULATE_GRAD_BATCHES: int = 4  # Effective batch size = 16 (4 * 4)
    
    # Scheduler parameters
    SCHEDULER_STEP_SIZE: int = 2
    SCHEDULER_GAMMA: float = 0.1
    
    # Other settings
    SEED: int = 42
    TEST_SIZE: float = 0.2
    LOG_EVERY_N_STEPS: int = 50
    VAL_CHECK_INTERVAL: float = 1.0  # Validate once per epoch
    
    # Mixed precision
    USE_MIXED_PRECISION: bool = True
    
    def __post_init__(self):
        """Initialize paths after dataclass creation."""
        if self.DATA_PATH is None:
            self.DATA_PATH = self.BASE_DIR / "data"
        if self.OUTPUT_DIR is None:
            self.OUTPUT_DIR = self.BASE_DIR / "output"
        if self.CHECKPOINT_DIR is None:
            self.CHECKPOINT_DIR = self.BASE_DIR / "checkpoints"
        
        # Create directories if they don't exist
        self.DATA_PATH.mkdir(parents=True, exist_ok=True)
        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    
    @property
    def train_file(self) -> Path:
        """Path to training data file."""
        return self.DATA_PATH / "train.csv"
    
    @property
    def test_file(self) -> Path:
        """Path to test data file."""
        return self.DATA_PATH / "test.csv"
    
    @property
    def submission_file(self) -> Path:
        """Path to submission output file."""
        return self.OUTPUT_DIR / "submission.csv"
    
    @property
    def precision(self) -> str:
        """Get precision string for PyTorch Lightning trainer."""
        return "16-mixed" if self.USE_MIXED_PRECISION else "32"


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # For full reproducibility (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """
    Get the best available device (CUDA, MPS, or CPU).
    
    Returns:
        torch.device: The best available device
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def print_config(config: Config) -> None:
    """
    Print configuration settings.
    
    Args:
        config: Configuration object
    """
    print("=" * 60)
    print("🔧 Configuration Settings")
    print("=" * 60)
    print(f"📁 Data path: {config.DATA_PATH}")
    print(f"📁 Output dir: {config.OUTPUT_DIR}")
    print(f"📁 Checkpoint dir: {config.CHECKPOINT_DIR}")
    print(f"🤖 Model: {config.MODEL_NAME}")
    print(f"🎲 Random seed: {config.SEED}")
    print("-" * 60)
    print("Training Parameters:")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Max length: {config.MAX_LENGTH}")
    print(f"  Learning rate: {config.LEARNING_RATE}")
    print(f"  Max epochs: {config.MAX_EPOCHS}")
    print(f"  Hidden dim: {config.HIDDEN_DIM}")
    print(f"  Dropout rate: {config.DROPOUT_RATE}")
    print(f"  Mixed precision: {config.USE_MIXED_PRECISION}")
    print("=" * 60)


if __name__ == "__main__":
    # Test configuration
    config = Config()
    set_seed(config.SEED)
    print_config(config)
    print(f"\n🖥️ Device: {get_device()}")
