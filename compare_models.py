"""
Model Comparison Script for LLM Classification Finetuning.
Trains BERT, DeBERTa, and Longformer models and compares their performance.

Usage:
    python compare_models.py
    python compare_models.py --models bert deberta
    python compare_models.py --epochs 10
"""

import warnings
warnings.filterwarnings('ignore')

import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from transformers import AutoModel, AutoTokenizer
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Set float32 matmul precision for better performance
torch.set_float32_matmul_precision('medium')


# ============================================================
# Configuration for each model
# ============================================================

MODEL_CONFIGS = {
    'bert': {
        'model_name': 'bert-base-uncased',
        'display_name': 'BERT-base',
        'batch_size': 8,
        'max_length': 256,
        'accumulate_grad_batches': 2,  # effective batch = 16
        'learning_rate': 2e-5,
        'unfreeze_layers': 4,
    },
    'deberta': {
        'model_name': 'microsoft/deberta-v3-base',
        'display_name': 'DeBERTa-v3-base',
        'batch_size': 4,
        'max_length': 384,
        'accumulate_grad_batches': 4,  # effective batch = 16
        'learning_rate': 2e-5,
        'unfreeze_layers': 4,
    },
    'longformer': {
        'model_name': 'allenai/longformer-base-4096',
        'display_name': 'Longformer-base',
        'batch_size': 2,
        'max_length': 1024,  # Can use longer context
        'accumulate_grad_batches': 8,  # effective batch = 16
        'learning_rate': 1e-5,  # Lower LR for stability
        'unfreeze_layers': 4,
    },
}


# ============================================================
# Metrics Tracking Callback
# ============================================================

class MetricsTracker(Callback):
    """Callback to track training and validation metrics per epoch."""
    
    def __init__(self):
        super().__init__()
        self.train_losses = []
        self.train_accs = []
        self.val_losses = []
        self.val_accs = []
        self.epoch_times = []
        self.current_epoch_start = None
    
    def on_train_epoch_start(self, trainer, pl_module):
        import time
        self.current_epoch_start = time.time()
    
    def on_train_epoch_end(self, trainer, pl_module):
        import time
        if self.current_epoch_start:
            epoch_time = time.time() - self.current_epoch_start
            self.epoch_times.append(epoch_time)
        
        # Get logged metrics
        metrics = trainer.callback_metrics
        if 'train_loss_epoch' in metrics:
            self.train_losses.append(metrics['train_loss_epoch'].item())
        if 'train_acc_epoch' in metrics:
            self.train_accs.append(metrics['train_acc_epoch'].item())
    
    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        if 'val_loss' in metrics:
            self.val_losses.append(metrics['val_loss'].item())
        if 'val_acc' in metrics:
            self.val_accs.append(metrics['val_acc'].item())
    
    def get_metrics(self) -> Dict[str, List[float]]:
        return {
            'train_loss': self.train_losses,
            'train_acc': self.train_accs,
            'val_loss': self.val_losses,
            'val_acc': self.val_accs,
            'epoch_times': self.epoch_times,
        }


# ============================================================
# Model Definition
# ============================================================

class ComparisonModel(pl.LightningModule):
    """Unified model for comparing different transformer backbones."""
    
    def __init__(
        self,
        model_name: str,
        learning_rate: float = 2e-5,
        hidden_dim: int = 512,
        num_classes: int = 3,
        dropout_rate: float = 0.2,
        unfreeze_layers: int = 4,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Detect model type
        self.is_longformer = 'longformer' in model_name.lower()
        self.is_deberta = 'deberta' in model_name.lower()
        
        # Load model
        print(f"   Loading model: {model_name}")
        self.encoder = AutoModel.from_pretrained(model_name)
        
        # Freeze early layers
        self._freeze_layers(unfreeze_layers)
        
        # Get encoder hidden size
        encoder_dim = self.encoder.config.hidden_size
        
        # Classification head
        self.comparison = nn.Sequential(
            nn.Linear(encoder_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        
        self.diff_layer = nn.Sequential(
            nn.Linear(encoder_dim * 2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"   Trainable parameters: {trainable:,}")
    
    def _freeze_layers(self, unfreeze_layers: int):
        """Freeze early layers, unfreeze last N layers."""
        # Freeze embeddings
        if hasattr(self.encoder, 'embeddings'):
            for param in self.encoder.embeddings.parameters():
                param.requires_grad = False
        
        # Get encoder layers
        if hasattr(self.encoder, 'encoder') and hasattr(self.encoder.encoder, 'layer'):
            encoder_layers = self.encoder.encoder.layer
        elif hasattr(self.encoder, 'encoder') and hasattr(self.encoder.encoder, 'layers'):
            encoder_layers = self.encoder.encoder.layers
        else:
            encoder_layers = []
        
        # Freeze early layers
        num_layers = len(encoder_layers)
        for i, layer in enumerate(encoder_layers):
            if i < num_layers - unfreeze_layers:
                for param in layer.parameters():
                    param.requires_grad = False
    
    def _get_embedding(self, input_ids, attention_mask):
        """Get [CLS] embedding, handling different model types."""
        if self.is_longformer:
            # Longformer needs global attention on [CLS]
            global_attention_mask = torch.zeros_like(attention_mask)
            global_attention_mask[:, 0] = 1
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                global_attention_mask=global_attention_mask
            )
        else:
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        return outputs.last_hidden_state[:, 0, :]
    
    def forward(self, prompt_ids, prompt_mask, a_ids, a_mask, b_ids, b_mask):
        # Get embeddings
        prompt_emb = self._get_embedding(prompt_ids, prompt_mask)
        a_emb = self._get_embedding(a_ids, a_mask)
        b_emb = self._get_embedding(b_ids, b_mask)
        
        # Comparison features
        concat = torch.cat([prompt_emb, a_emb, b_emb], dim=1)
        comparison_features = self.comparison(concat)
        
        # Difference features
        diff_ab = a_emb - b_emb
        diff_ba = b_emb - a_emb
        diff_features = self.diff_layer(torch.cat([diff_ab, diff_ba], dim=1))
        
        # Classify
        combined = torch.cat([comparison_features, diff_features], dim=1)
        return self.classifier(combined)
    
    def training_step(self, batch, batch_idx):
        logits = self.forward(
            batch['prompt_input_ids'], batch['prompt_attention_mask'],
            batch['model_a_input_ids'], batch['model_a_attention_mask'],
            batch['model_b_input_ids'], batch['model_b_attention_mask']
        )
        loss = self.loss_fn(logits, batch['labels'])
        acc = (logits.argmax(dim=1) == batch['labels']).float().mean()
        
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_acc', acc, on_step=True, on_epoch=True, prog_bar=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        logits = self.forward(
            batch['prompt_input_ids'], batch['prompt_attention_mask'],
            batch['model_a_input_ids'], batch['model_a_attention_mask'],
            batch['model_b_input_ids'], batch['model_b_attention_mask']
        )
        loss = self.loss_fn(logits, batch['labels'])
        acc = (logits.argmax(dim=1) == batch['labels']).float().mean()
        
        self.log('val_loss', loss, on_epoch=True, prog_bar=True)
        self.log('val_acc', acc, on_epoch=True, prog_bar=True)
        return {'val_loss': loss, 'val_acc': acc}
    
    def configure_optimizers(self):
        encoder_params = [p for n, p in self.named_parameters() if 'encoder' in n and p.requires_grad]
        classifier_params = [p for n, p in self.named_parameters() if 'encoder' not in n and p.requires_grad]
        
        optimizer = torch.optim.AdamW([
            {'params': encoder_params, 'lr': self.hparams.learning_rate / 10},
            {'params': classifier_params, 'lr': self.hparams.learning_rate}
        ], weight_decay=0.01)
        
        total_steps = self.trainer.estimated_stepping_batches
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[self.hparams.learning_rate / 10, self.hparams.learning_rate],
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos',
        )
        
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'}}


# ============================================================
# Dataset and DataLoader
# ============================================================

class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, df):
        self.data = df.reset_index(drop=True)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        label = 0 if row['winner_model_a'] == 1 else (1 if row['winner_model_b'] == 1 else 2)
        return {
            'prompt': str(row['prompt']),
            'response_a': str(row['response_a']),
            'response_b': str(row['response_b']),
            'label': label
        }


class CollateFunction:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, batch):
        prompts = [x['prompt'] for x in batch]
        resp_a = [x['response_a'] for x in batch]
        resp_b = [x['response_b'] for x in batch]
        labels = torch.tensor([x['label'] for x in batch])
        
        prompt_enc = self.tokenizer(prompts, padding=True, truncation=True, 
                                     max_length=self.max_length, return_tensors='pt')
        a_enc = self.tokenizer(resp_a, padding=True, truncation=True,
                               max_length=self.max_length, return_tensors='pt')
        b_enc = self.tokenizer(resp_b, padding=True, truncation=True,
                               max_length=self.max_length, return_tensors='pt')
        
        return {
            'prompt_input_ids': prompt_enc['input_ids'],
            'prompt_attention_mask': prompt_enc['attention_mask'],
            'model_a_input_ids': a_enc['input_ids'],
            'model_a_attention_mask': a_enc['attention_mask'],
            'model_b_input_ids': b_enc['input_ids'],
            'model_b_attention_mask': b_enc['attention_mask'],
            'labels': labels
        }


# ============================================================
# Training Function
# ============================================================

def train_model(
    model_key: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    epochs: int,
    output_dir: Path,
) -> Tuple[Dict[str, Any], str]:
    """Train a single model and return metrics."""
    
    config = MODEL_CONFIGS[model_key]
    print(f"\n{'='*60}")
    print(f"🚀 Training {config['display_name']}")
    print(f"{'='*60}")
    print(f"   Model: {config['model_name']}")
    print(f"   Batch size: {config['batch_size']} (effective: {config['batch_size'] * config['accumulate_grad_batches']})")
    print(f"   Max length: {config['max_length']}")
    print(f"   Learning rate: {config['learning_rate']}")
    
    # Load tokenizer
    print(f"\n📝 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    
    # Create datasets
    train_dataset = SimpleDataset(train_df)
    val_dataset = SimpleDataset(val_df)
    
    collate_fn = CollateFunction(tokenizer, config['max_length'])
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True,
        num_workers=0, collate_fn=collate_fn
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=config['batch_size'], shuffle=False,
        num_workers=0, collate_fn=collate_fn
    )
    
    # Create model
    print(f"\n🤖 Initializing model...")
    model = ComparisonModel(
        model_name=config['model_name'],
        learning_rate=config['learning_rate'],
        unfreeze_layers=config['unfreeze_layers'],
    )
    
    # Callbacks
    metrics_tracker = MetricsTracker()
    
    checkpoint_callback = ModelCheckpoint(
        monitor='val_acc',
        dirpath=str(output_dir / 'checkpoints' / model_key),
        filename=f'{model_key}-{{epoch:02d}}-{{val_acc:.4f}}',
        save_top_k=1,
        mode='max',
    )
    
    # Logger
    logger = TensorBoardLogger(
        save_dir=str(output_dir / 'tb_logs'),
        name=model_key,
    )
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        precision='16-mixed' if torch.cuda.is_available() else 32,
        callbacks=[metrics_tracker, checkpoint_callback],
        logger=logger,
        log_every_n_steps=50,
        val_check_interval=1.0,
        gradient_clip_val=1.0,
        accumulate_grad_batches=config['accumulate_grad_batches'],
        enable_progress_bar=True,
        enable_model_summary=False,
    )
    
    # Train
    print(f"\n🏋️ Starting training for {epochs} epochs...")
    trainer.fit(model, train_loader, val_loader)
    
    # Get metrics
    metrics = metrics_tracker.get_metrics()
    metrics['model_name'] = config['display_name']
    metrics['best_val_acc'] = checkpoint_callback.best_model_score.item() if checkpoint_callback.best_model_score else 0
    metrics['config'] = config
    
    print(f"\n✅ {config['display_name']} training completed!")
    print(f"   Best validation accuracy: {metrics['best_val_acc']:.4f}")
    
    return metrics, checkpoint_callback.best_model_path


# ============================================================
# Plotting Functions
# ============================================================

def plot_comparison(all_metrics: Dict[str, Dict], output_dir: Path):
    """Create comparison plots for all models."""
    
    print(f"\n📊 Creating comparison plots...")
    
    # Set up the figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = {'bert': '#1f77b4', 'deberta': '#ff7f0e', 'longformer': '#2ca02c'}
    
    # Plot 1: Validation Accuracy over Epochs
    ax1 = axes[0, 0]
    for model_key, metrics in all_metrics.items():
        epochs = range(1, len(metrics['val_acc']) + 1)
        ax1.plot(epochs, metrics['val_acc'], 'o-', label=metrics['model_name'], 
                color=colors.get(model_key, 'gray'), linewidth=2, markersize=6)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation Accuracy', fontsize=12)
    ax1.set_title('Validation Accuracy over Epochs', fontsize=14, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0.3, 0.7])
    
    # Plot 2: Validation Loss over Epochs
    ax2 = axes[0, 1]
    for model_key, metrics in all_metrics.items():
        epochs = range(1, len(metrics['val_loss']) + 1)
        ax2.plot(epochs, metrics['val_loss'], 'o-', label=metrics['model_name'],
                color=colors.get(model_key, 'gray'), linewidth=2, markersize=6)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('Validation Loss over Epochs', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Training Accuracy over Epochs
    ax3 = axes[1, 0]
    for model_key, metrics in all_metrics.items():
        epochs = range(1, len(metrics['train_acc']) + 1)
        ax3.plot(epochs, metrics['train_acc'], 'o-', label=metrics['model_name'],
                color=colors.get(model_key, 'gray'), linewidth=2, markersize=6)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Training Accuracy', fontsize=12)
    ax3.set_title('Training Accuracy over Epochs', fontsize=14, fontweight='bold')
    ax3.legend(loc='lower right', fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0.3, 0.7])
    
    # Plot 4: Best Accuracy Comparison (Bar Chart)
    ax4 = axes[1, 1]
    model_names = [m['model_name'] for m in all_metrics.values()]
    best_accs = [m['best_val_acc'] for m in all_metrics.values()]
    bar_colors = [colors.get(k, 'gray') for k in all_metrics.keys()]
    
    bars = ax4.bar(model_names, best_accs, color=bar_colors, edgecolor='black', linewidth=1.2)
    ax4.set_ylabel('Best Validation Accuracy', fontsize=12)
    ax4.set_title('Best Validation Accuracy Comparison', fontsize=14, fontweight='bold')
    ax4.set_ylim([0.3, 0.7])
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, acc in zip(bars, best_accs):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    # Save plot
    plot_path = output_dir / 'model_comparison.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"   Plot saved to: {plot_path}")
    
    # Also save as PDF for better quality
    pdf_path = output_dir / 'model_comparison.pdf'
    plt.savefig(pdf_path, bbox_inches='tight')
    print(f"   PDF saved to: {pdf_path}")
    
    plt.close()
    
    # Create a summary table
    create_summary_table(all_metrics, output_dir)


def create_summary_table(all_metrics: Dict[str, Dict], output_dir: Path):
    """Create a summary table of all results."""
    
    summary_data = []
    for model_key, metrics in all_metrics.items():
        config = metrics['config']
        summary_data.append({
            'Model': metrics['model_name'],
            'Best Val Acc': f"{metrics['best_val_acc']:.4f}",
            'Final Train Acc': f"{metrics['train_acc'][-1]:.4f}" if metrics['train_acc'] else 'N/A',
            'Final Val Loss': f"{metrics['val_loss'][-1]:.4f}" if metrics['val_loss'] else 'N/A',
            'Batch Size': config['batch_size'],
            'Max Length': config['max_length'],
            'Avg Epoch Time (s)': f"{np.mean(metrics['epoch_times']):.1f}" if metrics['epoch_times'] else 'N/A',
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Save to CSV
    csv_path = output_dir / 'model_comparison_summary.csv'
    summary_df.to_csv(csv_path, index=False)
    print(f"   Summary saved to: {csv_path}")
    
    # Print table
    print(f"\n{'='*80}")
    print("📊 MODEL COMPARISON SUMMARY")
    print('='*80)
    print(summary_df.to_string(index=False))
    print('='*80)


# ============================================================
# Main Function
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Compare transformer models')
    parser.add_argument('--models', nargs='+', default=['bert', 'deberta', 'longformer'],
                       choices=['bert', 'deberta', 'longformer'],
                       help='Models to compare')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--data_path', type=str, default='data', help='Path to data directory')
    parser.add_argument('--output_dir', type=str, default='comparison_results', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed
    pl.seed_everything(args.seed)
    
    # Setup paths
    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("🔬 LLM Classification - Model Comparison")
    print("="*60)
    print(f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🎯 Models to compare: {', '.join(args.models)}")
    print(f"📈 Epochs per model: {args.epochs}")
    print(f"📁 Output directory: {output_dir}")
    
    # Check GPU
    if torch.cuda.is_available():
        print(f"\n🖥️ GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("\n⚠️ No GPU detected, using CPU (will be slow!)")
    
    # Load data
    train_file = data_path / 'train.csv'
    if not train_file.exists():
        print(f"\n❌ Training data not found at: {train_file}")
        return
    
    print(f"\n📊 Loading data from {train_file}...")
    df = pd.read_csv(train_file)
    print(f"   Total samples: {len(df)}")
    
    # Split data
    stratify = df[['winner_model_a', 'winner_model_b', 'winner_tie']].values
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=args.seed, stratify=stratify)
    print(f"   Training: {len(train_df)}, Validation: {len(val_df)}")
    
    # Train each model
    all_metrics = {}
    
    for model_key in args.models:
        try:
            # Clear GPU memory before each model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            metrics, best_path = train_model(
                model_key=model_key,
                train_df=train_df,
                val_df=val_df,
                epochs=args.epochs,
                output_dir=output_dir,
            )
            all_metrics[model_key] = metrics
            
            # Save metrics to JSON
            metrics_path = output_dir / f'{model_key}_metrics.json'
            with open(metrics_path, 'w') as f:
                # Convert non-serializable items
                save_metrics = {k: v for k, v in metrics.items() if k != 'config'}
                save_metrics['config'] = {k: str(v) if not isinstance(v, (int, float, str)) else v 
                                          for k, v in metrics['config'].items()}
                json.dump(save_metrics, f, indent=2)
            
        except Exception as e:
            print(f"\n❌ Error training {model_key}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Create comparison plots
    if len(all_metrics) > 0:
        plot_comparison(all_metrics, output_dir)
    
    print(f"\n🎉 Comparison completed!")
    print(f"📁 Results saved to: {output_dir}")
    print(f"📅 Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
