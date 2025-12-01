"""Quick test to verify DataLoader works"""
import warnings
warnings.filterwarnings('ignore')

print("Testing DataLoader...")

from pathlib import Path
import pandas as pd
from transformers import BertTokenizer
from torch.utils.data import DataLoader

from src.dataset import LLMClassificationDataset, CollateFunction

# Load a small subset of data
print("Loading data...")
data_path = Path("data/train.csv")
df = pd.read_csv(data_path).head(100)  # Just 100 samples
print(f"Loaded {len(df)} samples")

# Load tokenizer
print("Loading tokenizer...")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
print("Tokenizer loaded")

# Create dataset
print("Creating dataset...")
dataset = LLMClassificationDataset(df, tokenizer, max_length=128)
print(f"Dataset created with {len(dataset)} samples")

# Create dataloader with num_workers=0
print("Creating DataLoader (num_workers=0)...")
dataloader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0,
    collate_fn=CollateFunction(tokenizer, 128)
)
print("DataLoader created")

# Try to get one batch
print("Fetching first batch...")
batch = next(iter(dataloader))
print(f"✅ Success! Batch keys: {batch.keys()}")
print(f"   prompt_input_ids shape: {batch['prompt_input_ids'].shape}")
print(f"   labels: {batch['labels']}")
