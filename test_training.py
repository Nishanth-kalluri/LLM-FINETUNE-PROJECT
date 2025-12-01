"""Minimal training test with small data subset"""
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("🧪 Minimal Training Test")
print("=" * 60)

from pathlib import Path
import pandas as pd
import torch
import pytorch_lightning as pl
from transformers import BertTokenizer

from src.model import LLMClassificationModel
from src.data_module import LLMDataModule

# Load small subset
print("\n📊 Loading small data subset (500 train, 100 val)...")
df = pd.read_csv("data/train.csv")
train_df = df.head(500)
val_df = df.tail(100)
print(f"   Train: {len(train_df)}, Val: {len(val_df)}")

# Tokenizer
print("\n🔤 Loading tokenizer...")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# Data module
print("\n📦 Creating data module...")
data_module = LLMDataModule(
    train_df=train_df,
    val_df=val_df,
    tokenizer=tokenizer,
    batch_size=8,
    max_length=128,  # Shorter for speed
    num_workers=0
)

# Model
print("\n🤖 Loading model...")
model = LLMClassificationModel(
    model_name="bert-base-uncased",
    learning_rate=5e-5,
    hidden_dim=256,
    num_classes=3,
    dropout_rate=0.1
)

# Trainer - simple setup
print("\n🏋️ Creating trainer...")
trainer = pl.Trainer(
    max_epochs=1,
    accelerator='cpu',
    devices=1,
    enable_progress_bar=True,
    log_every_n_steps=10,
    val_check_interval=1.0,
    enable_model_summary=False,  # Skip model summary
)

# Train
print("\n🚀 Starting training (this should show a progress bar)...")
print("-" * 60)
trainer.fit(model, data_module)

print("\n" + "=" * 60)
print("✅ Training test completed!")
print("=" * 60)
