"""
Model Experiments Script - Systematic testing of different models.
Tracks all metrics per epoch and saves to structured files for final report.

Usage:
    python model_experiments.py --model bert-base
    python model_experiments.py --model deberta-base
    python model_experiments.py --model modernbert-base
    python model_experiments.py --model all  # Run all models sequentially
"""

import warnings
warnings.filterwarnings('ignore')

import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from transformers import AutoModel, AutoTokenizer
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Set float32 matmul precision
torch.set_float32_matmul_precision('medium')


# ============================================================
# Model Configurations - Simple to Complex
# ============================================================

MODEL_CONFIGS = {
    # Tier 3: Fast Experimentation (1-2 hours)
    'bert-base': {
        'model_name': 'bert-base-uncased',
        'display_name': 'BERT-base',
        'tier': 3,
        'batch_size': 8,
        'max_length': 256,
        'accumulate_grad_batches': 2,
        'learning_rate': 2e-5,
        'unfreeze_layers': 4,
        'gradient_checkpointing': False,
        'description': 'Fast baseline model for quick experiments',
    },
    'distilbert': {
        'model_name': 'distilbert-base-uncased',
        'display_name': 'DistilBERT',
        'tier': 3,
        'batch_size': 16,
        'max_length': 256,
        'accumulate_grad_batches': 1,
        'learning_rate': 3e-5,
        'unfreeze_layers': 2,
        'gradient_checkpointing': False,
        'description': 'Fastest model, good for pipeline testing',
    },
    
    # Tier 2: Balanced (4-8 hours)
    'deberta-base': {
        'model_name': 'microsoft/deberta-v3-base',
        'display_name': 'DeBERTa-v3-base',
        'tier': 2,
        'batch_size': 4,
        'max_length': 384,
        'accumulate_grad_batches': 4,
        'learning_rate': 2e-5,
        'unfreeze_layers': 4,
        'gradient_checkpointing': False,
        'description': 'Strong baseline, good accuracy-speed tradeoff',
    },
    'deberta-large': {
        'model_name': 'microsoft/deberta-v3-large',
        'display_name': 'DeBERTa-v3-large',
        'tier': 2,
        'batch_size': 2,
        'max_length': 384,
        'accumulate_grad_batches': 8,
        'learning_rate': 1e-5,
        'unfreeze_layers': 4,
        'gradient_checkpointing': True,
        'description': 'Larger DeBERTa, higher accuracy potential',
    },
    'roberta-base': {
        'model_name': 'roberta-base',
        'display_name': 'RoBERTa-base',
        'tier': 2,
        'batch_size': 8,
        'max_length': 384,
        'accumulate_grad_batches': 2,
        'learning_rate': 2e-5,
        'unfreeze_layers': 4,
        'gradient_checkpointing': False,
        'description': 'Robust BERT variant, good for comparison',
    },
    'longformer': {
        'model_name': 'allenai/longformer-base-4096',
        'display_name': 'Longformer-base',
        'tier': 2,
        'batch_size': 2,
        'max_length': 1024,
        'accumulate_grad_batches': 8,
        'learning_rate': 1e-5,
        'unfreeze_layers': 4,
        'gradient_checkpointing': True,
        'description': 'Long context model (4096 tokens)',
    },
    
    # Tier 2+: Modern architectures
    'modernbert-base': {
        'model_name': 'answerdotai/ModernBERT-base',
        'display_name': 'ModernBERT-base',
        'tier': 2,
        'batch_size': 4,
        'max_length': 512,
        'accumulate_grad_batches': 4,
        'learning_rate': 2e-5,
        'unfreeze_layers': 4,
        'gradient_checkpointing': False,
        'description': 'Modern BERT with 8k context, state-of-the-art encoder',
    },
    'modernbert-large': {
        'model_name': 'answerdotai/ModernBERT-large',
        'display_name': 'ModernBERT-large',
        'tier': 2,
        'batch_size': 2,
        'max_length': 512,
        'accumulate_grad_batches': 8,
        'learning_rate': 1e-5,
        'unfreeze_layers': 4,
        'gradient_checkpointing': True,
        'description': 'Larger ModernBERT, highest encoder accuracy potential',
    },
}

# Define order from simple to complex
MODEL_ORDER = [
    'distilbert',      # Fastest
    'bert-base',       # Fast baseline
    'roberta-base',    # BERT variant
    'deberta-base',    # Current best
    'modernbert-base', # Modern architecture
    'longformer',      # Long context
    'deberta-large',   # Larger model
    'modernbert-large', # Best encoder
]


# ============================================================
# Metrics Logger - Saves per-epoch data
# ============================================================

class ExperimentMetricsLogger(Callback):
    """
    Callback that logs detailed metrics per epoch to JSON files.
    Creates a comprehensive record for final report generation.
    """
    
    def __init__(self, model_key: str, output_dir: Path, config: dict):
        super().__init__()
        self.model_key = model_key
        self.output_dir = output_dir
        self.config = config
        
        # Create timestamp for this run
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.run_id = f"{model_key}_{self.timestamp}"
        
        # Storage for metrics
        self.epoch_data = []
        self.current_epoch_start = None
        self.training_start = None
        
        # Ensure output directory exists
        self.metrics_dir = output_dir / 'experiment_metrics'
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        
    def on_fit_start(self, trainer, pl_module):
        self.training_start = time.time()
        print(f"\n📊 Metrics will be saved to: {self.metrics_dir}")
        
    def on_train_epoch_start(self, trainer, pl_module):
        self.current_epoch_start = time.time()
        
    def on_validation_epoch_end(self, trainer, pl_module):
        epoch_time = time.time() - self.current_epoch_start if self.current_epoch_start else 0
        
        metrics = trainer.callback_metrics
        
        epoch_record = {
            'epoch': trainer.current_epoch,
            'timestamp': datetime.now().isoformat(),
            'epoch_time_seconds': round(epoch_time, 2),
            'train_loss': float(metrics.get('train_loss_epoch', 0)),
            'train_acc': float(metrics.get('train_acc_epoch', 0)),
            'val_loss': float(metrics.get('val_loss', 0)),
            'val_acc': float(metrics.get('val_acc', 0)),
            'learning_rate': trainer.optimizers[0].param_groups[0]['lr'] if trainer.optimizers else 0,
        }
        
        self.epoch_data.append(epoch_record)
        
        # Save after each epoch (so we don't lose data if training stops)
        self._save_metrics()
        
        # Print detailed epoch summary to terminal
        print(f"\n")
        print(f"   ┌{'─'*60}┐")
        print(f"   │ 📊 {self.config['display_name']} - Epoch {trainer.current_epoch + 1}/{trainer.max_epochs}".ljust(63) + "│")
        print(f"   ├{'─'*60}┤")
        print(f"   │   Train Loss: {epoch_record['train_loss']:.4f}    Train Acc: {epoch_record['train_acc']:.4f}".ljust(63) + "│")
        print(f"   │   Val Loss:   {epoch_record['val_loss']:.4f}    Val Acc:   {epoch_record['val_acc']:.4f}".ljust(63) + "│")
        print(f"   │   Epoch Time: {epoch_record['epoch_time_seconds']:.1f}s".ljust(63) + "│")
        print(f"   └{'─'*60}┘")
        
    def on_fit_end(self, trainer, pl_module):
        total_time = time.time() - self.training_start if self.training_start else 0
        
        # Add summary info
        self.summary = {
            'run_id': self.run_id,
            'model_key': self.model_key,
            'model_name': self.config['model_name'],
            'display_name': self.config['display_name'],
            'tier': self.config['tier'],
            'description': self.config['description'],
            'timestamp': self.timestamp,
            'total_training_time_seconds': round(total_time, 2),
            'total_training_time_minutes': round(total_time / 60, 2),
            'total_epochs': len(self.epoch_data),
            'best_val_acc': max([e['val_acc'] for e in self.epoch_data]) if self.epoch_data else 0,
            'best_val_acc_epoch': max(range(len(self.epoch_data)), 
                                       key=lambda i: self.epoch_data[i]['val_acc']) if self.epoch_data else 0,
            'final_val_acc': self.epoch_data[-1]['val_acc'] if self.epoch_data else 0,
            'final_train_acc': self.epoch_data[-1]['train_acc'] if self.epoch_data else 0,
            'config': {
                'batch_size': self.config['batch_size'],
                'max_length': self.config['max_length'],
                'learning_rate': self.config['learning_rate'],
                'accumulate_grad_batches': self.config['accumulate_grad_batches'],
                'effective_batch_size': self.config['batch_size'] * self.config['accumulate_grad_batches'],
            }
        }
        
        self._save_metrics()
        
        # Print final training summary table
        print(f"\n")
        print(f"   ╔{'═'*62}╗")
        print(f"   ║ 🏁 {self.config['display_name']} - TRAINING COMPLETE".ljust(65) + "║")
        print(f"   ╠{'═'*62}╣")
        print(f"   ║  📊 ALL EPOCHS SUMMARY:".ljust(65) + "║")
        print(f"   ╟{'─'*62}╢")
        print(f"   ║  {'Epoch':<8}{'Train Loss':<14}{'Train Acc':<14}{'Val Loss':<14}{'Val Acc':<12}║")
        print(f"   ╟{'─'*62}╢")
        for e in self.epoch_data:
            best_marker = " 🏆" if e['val_acc'] == self.summary['best_val_acc'] else ""
            print(f"   ║  {e['epoch']+1:<8}{e['train_loss']:<14.4f}{e['train_acc']:<14.4f}{e['val_loss']:<14.4f}{e['val_acc']:<10.4f}{best_marker:<2}║")
        print(f"   ╟{'─'*62}╢")
        print(f"   ║  🎯 Best Val Acc: {self.summary['best_val_acc']:.4f} (Epoch {self.summary['best_val_acc_epoch']+1})".ljust(65) + "║")
        print(f"   ║  ⏱️  Total Time: {self.summary['total_training_time_minutes']:.1f} minutes".ljust(65) + "║")
        print(f"   ╚{'═'*62}╝")
        print(f"\n   💾 Metrics saved: {self._get_filepath()}")
        
    def _get_filepath(self) -> Path:
        return self.metrics_dir / f"{self.run_id}.json"
    
    def _save_metrics(self):
        data = {
            'summary': getattr(self, 'summary', {}),
            'config': self.config,
            'epochs': self.epoch_data,
        }
        
        with open(self._get_filepath(), 'w') as f:
            json.dump(data, f, indent=2)
            
    def get_summary(self) -> dict:
        return getattr(self, 'summary', {})


# ============================================================
# Model Definition
# ============================================================

class ExperimentModel(pl.LightningModule):
    """Unified model for experiments with different transformer backbones."""
    
    def __init__(
        self,
        model_name: str,
        learning_rate: float = 2e-5,
        hidden_dim: int = 512,
        num_classes: int = 3,
        dropout_rate: float = 0.2,
        unfreeze_layers: int = 4,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Detect model type
        self.is_longformer = 'longformer' in model_name.lower()
        self.is_deberta = 'deberta' in model_name.lower()
        self.is_modernbert = 'modernbert' in model_name.lower()
        
        # Load model
        print(f"   🤖 Loading: {model_name}")
        self.encoder = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        
        # Enable gradient checkpointing if requested
        if gradient_checkpointing:
            if hasattr(self.encoder, 'gradient_checkpointing_enable'):
                self.encoder.gradient_checkpointing_enable()
                print(f"   ✅ Gradient checkpointing enabled")
        
        # Freeze early layers
        self._freeze_layers(unfreeze_layers)
        
        # Get encoder hidden size
        encoder_dim = self.encoder.config.hidden_size
        
        # Classification head (same architecture for all models)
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
        total = sum(p.numel() for p in self.parameters())
        print(f"   📊 Parameters: {trainable:,} trainable / {total:,} total")
    
    def _freeze_layers(self, unfreeze_layers: int):
        """Freeze early layers, unfreeze last N layers."""
        # Freeze embeddings
        if hasattr(self.encoder, 'embeddings'):
            for param in self.encoder.embeddings.parameters():
                param.requires_grad = False
        
        # Get encoder layers (handle different architectures)
        encoder_layers = None
        if hasattr(self.encoder, 'encoder'):
            if hasattr(self.encoder.encoder, 'layer'):
                encoder_layers = self.encoder.encoder.layer
            elif hasattr(self.encoder.encoder, 'layers'):
                encoder_layers = self.encoder.encoder.layers
        elif hasattr(self.encoder, 'layers'):
            encoder_layers = self.encoder.layers
        
        if encoder_layers is not None:
            num_layers = len(encoder_layers)
            frozen = 0
            for i, layer in enumerate(encoder_layers):
                if i < num_layers - unfreeze_layers:
                    for param in layer.parameters():
                        param.requires_grad = False
                    frozen += 1
            print(f"   ❄️ Frozen {frozen}/{num_layers} encoder layers")
    
    def _get_embedding(self, input_ids, attention_mask):
        """Get [CLS] embedding, handling different model types."""
        if self.is_longformer:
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
        prompt_emb = self._get_embedding(prompt_ids, prompt_mask)
        a_emb = self._get_embedding(a_ids, a_mask)
        b_emb = self._get_embedding(b_ids, b_mask)
        
        concat = torch.cat([prompt_emb, a_emb, b_emb], dim=1)
        comparison_features = self.comparison(concat)
        
        diff_ab = a_emb - b_emb
        diff_ba = b_emb - a_emb
        diff_features = self.diff_layer(torch.cat([diff_ab, diff_ba], dim=1))
        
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

class ExperimentDataset(torch.utils.data.Dataset):
    def __init__(self, df, swap_augment: bool = False):
        self.data = df.reset_index(drop=True)
        self.swap_augment = swap_augment
        
    def __len__(self):
        # Double length if using swap augmentation
        return len(self.data) * 2 if self.swap_augment else len(self.data)
    
    def __getitem__(self, idx):
        # Handle swap augmentation
        if self.swap_augment and idx >= len(self.data):
            # This is a swapped sample
            real_idx = idx - len(self.data)
            row = self.data.iloc[real_idx]
            
            # Swap A and B
            prompt = str(row['prompt'])
            response_a = str(row['response_b'])  # Swapped!
            response_b = str(row['response_a'])  # Swapped!
            
            # Swap labels: 0 (A wins) <-> 1 (B wins), 2 (tie) stays same
            if row['winner_model_a'] == 1:
                label = 1  # Now B wins
            elif row['winner_model_b'] == 1:
                label = 0  # Now A wins
            else:
                label = 2  # Tie stays tie
        else:
            row = self.data.iloc[idx]
            prompt = str(row['prompt'])
            response_a = str(row['response_a'])
            response_b = str(row['response_b'])
            label = 0 if row['winner_model_a'] == 1 else (1 if row['winner_model_b'] == 1 else 2)
        
        return {
            'prompt': prompt,
            'response_a': response_a,
            'response_b': response_b,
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

def run_experiment(
    model_key: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    epochs: int,
    output_dir: Path,
    use_swap_augment: bool = True,
) -> Dict[str, Any]:
    """Run a single model experiment."""
    
    if model_key not in MODEL_CONFIGS:
        print(f"❌ Unknown model: {model_key}")
        print(f"   Available: {list(MODEL_CONFIGS.keys())}")
        return {}
    
    config = MODEL_CONFIGS[model_key]
    
    print(f"\n{'='*70}")
    print(f"🚀 EXPERIMENT: {config['display_name']}")
    print(f"{'='*70}")
    print(f"   📝 {config['description']}")
    print(f"   🏷️ Tier: {config['tier']}")
    print(f"   📦 Model: {config['model_name']}")
    print(f"   📊 Batch: {config['batch_size']} × {config['accumulate_grad_batches']} = {config['batch_size'] * config['accumulate_grad_batches']} effective")
    print(f"   📏 Max length: {config['max_length']}")
    print(f"   🔧 Learning rate: {config['learning_rate']}")
    print(f"   🔄 Swap augmentation: {use_swap_augment}")
    
    # Clear GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    
    try:
        # Load tokenizer
        print(f"\n📝 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(config['model_name'], trust_remote_code=True)
        
        # Create datasets
        train_dataset = ExperimentDataset(train_df, swap_augment=use_swap_augment)
        val_dataset = ExperimentDataset(val_df, swap_augment=False)  # No augmentation for validation
        
        print(f"   Training samples: {len(train_dataset)} {'(with swap augmentation)' if use_swap_augment else ''}")
        print(f"   Validation samples: {len(val_dataset)}")
        
        collate_fn = CollateFunction(tokenizer, config['max_length'])
        
        train_loader = torch.utils.data.DataLoader(
            train_dataset, 
            batch_size=config['batch_size'], 
            shuffle=True,
            num_workers=0, 
            collate_fn=collate_fn
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, 
            batch_size=config['batch_size'], 
            shuffle=False,
            num_workers=0, 
            collate_fn=collate_fn
        )
        
        # Create model
        print(f"\n🤖 Initializing model...")
        model = ExperimentModel(
            model_name=config['model_name'],
            learning_rate=config['learning_rate'],
            unfreeze_layers=config['unfreeze_layers'],
            gradient_checkpointing=config['gradient_checkpointing'],
        )
        
        # Create metrics logger
        metrics_logger = ExperimentMetricsLogger(model_key, output_dir, config)
        
        # Checkpoint callback
        checkpoint_dir = output_dir / 'checkpoints' / model_key
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_callback = ModelCheckpoint(
            monitor='val_acc',
            dirpath=str(checkpoint_dir),
            filename=f'{model_key}-{{epoch:02d}}-{{val_acc:.4f}}',
            save_top_k=1,
            mode='max',
        )
        
        # TensorBoard logger
        tb_logger = TensorBoardLogger(
            save_dir=str(output_dir / 'tb_logs'),
            name=model_key,
        )
        
        # Trainer
        trainer = pl.Trainer(
            max_epochs=epochs,
            accelerator='gpu' if torch.cuda.is_available() else 'cpu',
            devices=1,
            precision='16-mixed' if torch.cuda.is_available() else 32,
            callbacks=[metrics_logger, checkpoint_callback],
            logger=tb_logger,
            log_every_n_steps=50,
            val_check_interval=1.0,
            gradient_clip_val=1.0,
            accumulate_grad_batches=config['accumulate_grad_batches'],
            enable_progress_bar=True,
            enable_model_summary=False,
        )
        
        # Train
        print(f"\n🏋️ Training for {epochs} epochs...")
        trainer.fit(model, train_loader, val_loader)
        
        # Get summary
        summary = metrics_logger.get_summary()
        summary['best_checkpoint'] = checkpoint_callback.best_model_path
        
        # Print results
        print(f"\n{'='*70}")
        print(f"✅ {config['display_name']} COMPLETED")
        print(f"{'='*70}")
        print(f"   🎯 Best validation accuracy: {summary.get('best_val_acc', 0):.4f}")
        print(f"   ⏱️ Total training time: {summary.get('total_training_time_minutes', 0):.1f} minutes")
        print(f"   💾 Best checkpoint: {summary.get('best_checkpoint', 'N/A')}")
        
        # Report GPU memory usage
        if torch.cuda.is_available():
            peak_memory = torch.cuda.max_memory_allocated() / 1e9
            print(f"   🖥️ Peak GPU memory: {peak_memory:.2f} GB")
            summary['peak_gpu_memory_gb'] = round(peak_memory, 2)
        
        return summary
        
    except Exception as e:
        print(f"\n❌ ERROR in {config['display_name']}: {e}")
        import traceback
        traceback.print_exc()
        
        # Save error info
        error_file = output_dir / 'experiment_metrics' / f"{model_key}_ERROR_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        error_file.parent.mkdir(parents=True, exist_ok=True)
        with open(error_file, 'w') as f:
            json.dump({
                'model_key': model_key,
                'error': str(e),
                'timestamp': datetime.now().isoformat(),
            }, f, indent=2)
        
        return {'error': str(e)}


# ============================================================
# Main Function
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Run model experiments')
    parser.add_argument('--model', type=str, required=True,
                       help=f'Model to train: {", ".join(MODEL_CONFIGS.keys())}, or "all"')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--data_path', type=str, default='data', help='Path to data directory')
    parser.add_argument('--output_dir', type=str, default='experiments', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--no_swap_augment', action='store_true', help='Disable A/B swap augmentation')
    parser.add_argument('--list_models', action='store_true', help='List available models and exit')
    
    args = parser.parse_args()
    
    # List models if requested
    if args.list_models:
        print("\n📋 Available Models (ordered simple → complex):\n")
        for key in MODEL_ORDER:
            config = MODEL_CONFIGS[key]
            print(f"  {key:20} - {config['display_name']:20} (Tier {config['tier']})")
            print(f"  {' '*20}   {config['description']}")
            print()
        return
    
    # Set seed
    pl.seed_everything(args.seed)
    
    # Setup paths
    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("🔬 LLM Classification - Model Experiments")
    print("=" * 70)
    print(f"📅 Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📁 Output: {output_dir}")
    
    # Check GPU
    if torch.cuda.is_available():
        print(f"🖥️ GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("⚠️ No GPU detected - training will be slow!")
    
    # Load data
    train_file = data_path / 'train.csv'
    if not train_file.exists():
        print(f"\n❌ Training data not found: {train_file}")
        return
    
    print(f"\n📊 Loading data...")
    df = pd.read_csv(train_file)
    print(f"   Total samples: {len(df)}")
    
    # Split data
    stratify = df[['winner_model_a', 'winner_model_b', 'winner_tie']].values
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=args.seed, stratify=stratify)
    print(f"   Training: {len(train_df)}, Validation: {len(val_df)}")
    
    # Determine which models to run
    if args.model.lower() == 'all':
        models_to_run = MODEL_ORDER
    else:
        models_to_run = [args.model]
    
    print(f"\n🎯 Models to run: {', '.join(models_to_run)}")
    
    # Run experiments
    all_results = {}
    
    for model_key in models_to_run:
        result = run_experiment(
            model_key=model_key,
            train_df=train_df,
            val_df=val_df,
            epochs=args.epochs,
            output_dir=output_dir,
            use_swap_augment=not args.no_swap_augment,
        )
        all_results[model_key] = result
        
        # Clear memory between models
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Print final summary
    print("\n" + "=" * 70)
    print("📊 EXPERIMENT SUMMARY")
    print("=" * 70)
    
    for model_key, result in all_results.items():
        if 'error' in result:
            print(f"  ❌ {model_key}: ERROR - {result['error']}")
        else:
            print(f"  ✅ {result.get('display_name', model_key)}: "
                  f"val_acc={result.get('best_val_acc', 0):.4f}, "
                  f"time={result.get('total_training_time_minutes', 0):.1f}min")
    
    print(f"\n📁 All metrics saved to: {output_dir / 'experiment_metrics'}")
    print(f"📅 Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
