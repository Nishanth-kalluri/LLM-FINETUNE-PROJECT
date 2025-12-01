"""
Data Module for LLM Classification Finetuning.
Contains PyTorch Lightning DataModule for handling data loading.
"""

from typing import Optional

import pandas as pd
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizer
from sklearn.model_selection import train_test_split

from .dataset import (
    LLMClassificationDataset, 
    TestDataset,
    CollateFunction,
    TestCollateFunction
)


class LLMDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for LLM Classification.
    
    Handles:
    - Dataset initialization
    - DataLoader creation with proper batch processing
    - Train/validation data management
    
    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        tokenizer: HuggingFace tokenizer
        batch_size: Batch size for DataLoaders
        max_length: Maximum sequence length
        num_workers: Number of workers for DataLoaders
    """
    
    def __init__(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        tokenizer: PreTrainedTokenizer,
        batch_size: int = 16,
        max_length: int = 512,
        num_workers: int = 4
    ):
        super().__init__()
        self.train_df = train_df
        self.val_df = val_df
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_length = max_length
        self.num_workers = num_workers
        
        # Will be initialized in setup()
        self.train_dataset = None
        self.val_dataset = None
        
    def setup(self, stage: Optional[str] = None) -> None:
        """
        Set up datasets for training and validation.
        
        Args:
            stage: Current stage ('fit', 'validate', 'test', or 'predict')
        """
        if stage == 'fit' or stage is None:
            self.train_dataset = LLMClassificationDataset(
                self.train_df, 
                self.tokenizer, 
                self.max_length
            )
            self.val_dataset = LLMClassificationDataset(
                self.val_df, 
                self.tokenizer, 
                self.max_length
            )
            print(f"📊 Datasets initialized:")
            print(f"   Training samples: {len(self.train_dataset)}")
            print(f"   Validation samples: {len(self.val_dataset)}")
    
    def train_dataloader(self) -> DataLoader:
        """Create training DataLoader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=CollateFunction(self.tokenizer, self.max_length),
            pin_memory=self.num_workers > 0,  # Only pin memory when using workers
            persistent_workers=self.num_workers > 0
        )
    
    def val_dataloader(self) -> DataLoader:
        """Create validation DataLoader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=CollateFunction(self.tokenizer, self.max_length),
            pin_memory=self.num_workers > 0,  # Only pin memory when using workers
            persistent_workers=self.num_workers > 0
        )


def load_and_split_data(
    train_file: str,
    test_size: float = 0.2,
    seed: int = 42
) -> tuple:
    """
    Load training data and split into train/validation sets.
    
    Args:
        train_file: Path to training CSV file
        test_size: Fraction of data for validation
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_df, val_df)
    """
    print("📊 Loading training data...")
    train_data = pd.read_csv(train_file)
    print(f"   Total samples: {len(train_data)}")
    print(f"   Columns: {train_data.columns.tolist()}")
    
    # Create stratification labels
    # We need to stratify based on the winner columns
    stratify_labels = train_data[['winner_model_a', 'winner_model_b', 'winner_tie']].values
    
    # Split the data
    train_df, val_df = train_test_split(
        train_data,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_labels
    )
    
    print(f"\n📈 Data split completed:")
    print(f"   Training samples: {len(train_df)}")
    print(f"   Validation samples: {len(val_df)}")
    
    # Print label distribution
    print("\n🏷️ Training set label distribution:")
    print(f"   Model A wins: {train_df['winner_model_a'].sum()}")
    print(f"   Model B wins: {train_df['winner_model_b'].sum()}")
    print(f"   Ties: {train_df['winner_tie'].sum()}")
    
    print("\n🏷️ Validation set label distribution:")
    print(f"   Model A wins: {val_df['winner_model_a'].sum()}")
    print(f"   Model B wins: {val_df['winner_model_b'].sum()}")
    print(f"   Ties: {val_df['winner_tie'].sum()}")
    
    return train_df, val_df


def load_test_data(test_file: str) -> pd.DataFrame:
    """
    Load test data for inference.
    
    Args:
        test_file: Path to test CSV file
        
    Returns:
        Test DataFrame
    """
    print("🔍 Loading test data...")
    test_data = pd.read_csv(test_file)
    print(f"   Test samples: {len(test_data)}")
    print(f"   Columns: {test_data.columns.tolist()}")
    
    return test_data


def create_test_dataloader(
    test_df: pd.DataFrame,
    tokenizer: PreTrainedTokenizer,
    batch_size: int = 32,
    max_length: int = 512,
    num_workers: int = 4
) -> DataLoader:
    """
    Create a DataLoader for test data inference.
    
    Args:
        test_df: Test DataFrame
        tokenizer: HuggingFace tokenizer
        batch_size: Batch size
        max_length: Maximum sequence length
        num_workers: Number of workers
        
    Returns:
        Test DataLoader
    """
    test_dataset = TestDataset(test_df, tokenizer, max_length)
    
    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=TestCollateFunction(tokenizer, max_length),
        pin_memory=True
    )
