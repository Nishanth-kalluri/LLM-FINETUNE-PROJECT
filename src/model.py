"""
Model module for LLM Classification Finetuning.
Contains the PyTorch Lightning model architecture using DeBERTa or BERT.
"""

from typing import Dict, Any, Optional, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from transformers import AutoModel


class LLMClassificationModel(pl.LightningModule):
    """
    PyTorch Lightning model for LLM Classification.
    
    This model:
    - Uses pre-trained DeBERTa or BERT as the backbone
    - Optionally fine-tunes the last few encoder layers
    - Processes three text inputs: prompt, model_a_response, model_b_response
    - Uses attention mechanism to compare responses
    - Outputs probabilities for 3 classes (model_a wins, model_b wins, tie)
    """
    
    def __init__(
        self,
        model_name: str = 'microsoft/deberta-v3-base',
        learning_rate: float = 2e-5,
        hidden_dim: int = 512,
        num_classes: int = 3,
        dropout_rate: float = 0.3,
        freeze_bert: bool = False,  # Changed to False - fine-tune model
        unfreeze_layers: int = 4,   # Unfreeze last N layers
        scheduler_step_size: int = 2,
        scheduler_gamma: float = 0.1
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Detect model type
        self.is_deberta = 'deberta' in model_name.lower()
        model_type = "DeBERTa" if self.is_deberta else "BERT"
        
        # Load model using AutoModel for flexibility
        print(f"🤖 Loading {model_type} model: {model_name}")
        self.encoder = AutoModel.from_pretrained(model_name)
        
        # Freeze/unfreeze encoder layers strategically
        if freeze_bert:
            print("❄️ Freezing all encoder parameters")
            for param in self.encoder.parameters():
                param.requires_grad = False
        else:
            # Freeze embeddings and early layers, unfreeze last N layers
            print(f"🔥 Fine-tuning last {unfreeze_layers} encoder layers")
            
            # Freeze embeddings
            if hasattr(self.encoder, 'embeddings'):
                for param in self.encoder.embeddings.parameters():
                    param.requires_grad = False
            
            # Get encoder layers (works for both BERT and DeBERTa)
            if hasattr(self.encoder, 'encoder'):
                encoder_layers = self.encoder.encoder.layer
            else:
                encoder_layers = []
            
            # Freeze early encoder layers
            num_layers = len(encoder_layers)
            for i, layer in enumerate(encoder_layers):
                if i < num_layers - unfreeze_layers:
                    for param in layer.parameters():
                        param.requires_grad = False
                else:
                    for param in layer.parameters():
                        param.requires_grad = True
            
            # Keep pooler trainable if it exists
            if hasattr(self.encoder, 'pooler') and self.encoder.pooler is not None:
                for param in self.encoder.pooler.parameters():
                    param.requires_grad = True
            
        # Get encoder hidden size
        encoder_dim = self.encoder.config.hidden_size
        
        # Comparison layer - compares response A and B given the prompt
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
        
        # Also add difference features (A-B and B-A comparisons)
        self.diff_layer = nn.Sequential(
            nn.Linear(encoder_dim * 2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        # Loss function with label smoothing for better generalization
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        print(f"✅ Model initialized with {self._count_parameters()} trainable parameters")
        
    def _count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
        
    def forward(
        self,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        model_a_input_ids: torch.Tensor,
        model_a_attention_mask: torch.Tensor,
        model_b_input_ids: torch.Tensor,
        model_b_attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of the model.
        """
        # Get embeddings for each input (using [CLS] token)
        prompt_outputs = self.encoder(
            input_ids=prompt_input_ids, 
            attention_mask=prompt_attention_mask
        )
        prompt_embedding = prompt_outputs.last_hidden_state[:, 0, :]  # [CLS] token
        
        model_a_outputs = self.encoder(
            input_ids=model_a_input_ids, 
            attention_mask=model_a_attention_mask
        )
        model_a_embedding = model_a_outputs.last_hidden_state[:, 0, :]  # [CLS] token
        
        model_b_outputs = self.encoder(
            input_ids=model_b_input_ids, 
            attention_mask=model_b_attention_mask
        )
        model_b_embedding = model_b_outputs.last_hidden_state[:, 0, :]  # [CLS] token
        
        # Concatenate all embeddings
        concatenated = torch.cat(
            [prompt_embedding, model_a_embedding, model_b_embedding], 
            dim=1
        )
        
        # Main comparison features
        comparison_features = self.comparison(concatenated)
        
        # Difference features (helps model learn relative preferences)
        diff_ab = model_a_embedding - model_b_embedding
        diff_ba = model_b_embedding - model_a_embedding
        diff_features = self.diff_layer(torch.cat([diff_ab, diff_ba], dim=1))
        
        # Combine and classify
        combined = torch.cat([comparison_features, diff_features], dim=1)
        logits = self.classifier(combined)
        
        return logits
    
    def training_step(
        self, 
        batch: Dict[str, torch.Tensor], 
        batch_idx: int
    ) -> torch.Tensor:
        """
        Training step.
        
        Args:
            batch: Dictionary containing batch data
            batch_idx: Index of the batch
            
        Returns:
            Loss tensor
        """
        logits = self.forward(
            batch['prompt_input_ids'], batch['prompt_attention_mask'],
            batch['model_a_input_ids'], batch['model_a_attention_mask'],
            batch['model_b_input_ids'], batch['model_b_attention_mask']
        )
        
        loss = self.loss_fn(logits, batch['labels'])
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = (preds == batch['labels']).float().mean()
        
        # Logging
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_acc', acc, on_step=True, on_epoch=True, prog_bar=True)
        
        return loss
    
    def validation_step(
        self, 
        batch: Dict[str, torch.Tensor], 
        batch_idx: int
    ) -> Dict[str, Any]:
        """
        Validation step.
        
        Args:
            batch: Dictionary containing batch data
            batch_idx: Index of the batch
            
        Returns:
            Dictionary with loss, predictions, and labels
        """
        logits = self.forward(
            batch['prompt_input_ids'], batch['prompt_attention_mask'],
            batch['model_a_input_ids'], batch['model_a_attention_mask'],
            batch['model_b_input_ids'], batch['model_b_attention_mask']
        )
        
        loss = self.loss_fn(logits, batch['labels'])
        
        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = (preds == batch['labels']).float().mean()
        
        # Logging
        self.log('val_loss', loss, on_epoch=True, prog_bar=True)
        self.log('val_acc', acc, on_epoch=True, prog_bar=True)
        
        return {'val_loss': loss, 'preds': preds, 'labels': batch['labels']}
    
    def test_step(
        self, 
        batch: Dict[str, torch.Tensor], 
        batch_idx: int
    ) -> Dict[str, Any]:
        """
        Test step (same as validation).
        
        Args:
            batch: Dictionary containing batch data
            batch_idx: Index of the batch
            
        Returns:
            Dictionary with loss, predictions, and labels
        """
        return self.validation_step(batch, batch_idx)
    
    def predict_step(
        self, 
        batch: Dict[str, torch.Tensor], 
        batch_idx: int
    ) -> torch.Tensor:
        """
        Prediction step for inference.
        
        Args:
            batch: Dictionary containing batch data
            batch_idx: Index of the batch
            
        Returns:
            Probability tensor of shape (batch_size, num_classes)
        """
        logits = self.forward(
            batch['prompt_input_ids'], batch['prompt_attention_mask'],
            batch['model_a_input_ids'], batch['model_a_attention_mask'],
            batch['model_b_input_ids'], batch['model_b_attention_mask']
        )
        
        # Apply softmax to get probabilities
        probabilities = F.softmax(logits, dim=-1)
        return probabilities
    
    def configure_optimizers(self) -> Tuple[List[torch.optim.Optimizer], List[Dict]]:
        """
        Configure optimizers with different learning rates for BERT and classifier.
        """
        # Separate parameters into encoder and classifier groups
        encoder_params = []
        classifier_params = []
        
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if 'encoder' in name:
                encoder_params.append(param)
            else:
                classifier_params.append(param)
        
        # Use lower LR for encoder, higher for classifier
        optimizer = torch.optim.AdamW([
            {'params': encoder_params, 'lr': self.hparams.learning_rate / 10},  # Lower LR for encoder
            {'params': classifier_params, 'lr': self.hparams.learning_rate}     # Higher LR for classifier
        ], weight_decay=0.01)
        
        # Use cosine annealing with warmup
        total_steps = self.trainer.estimated_stepping_batches
        
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[self.hparams.learning_rate / 10, self.hparams.learning_rate],
            total_steps=total_steps,
            pct_start=0.1,  # 10% warmup
            anneal_strategy='cos',
            div_factor=10,
            final_div_factor=100
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
                'frequency': 1
            }
        }


class UnfrozenLLMClassificationModel(LLMClassificationModel):
    """
    Variant of LLMClassificationModel with BERT parameters unfrozen.
    
    This allows fine-tuning the entire model including BERT layers,
    which may lead to better performance but requires more memory
    and longer training time.
    """
    
    def __init__(self, **kwargs):
        kwargs['freeze_bert'] = False
        super().__init__(**kwargs)
