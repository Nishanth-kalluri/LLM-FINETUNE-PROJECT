"""
Dataset module for LLM Classification Finetuning.
Contains custom Dataset classes and collate functions for batch processing.
"""

from typing import Dict, List, Any, Optional

import torch
from torch.utils.data import Dataset
import pandas as pd
from transformers import PreTrainedTokenizer


class LLMClassificationDataset(Dataset):
    """
    Dataset for LLM Classification with on-the-fly tokenization.
    
    This dataset handles training data where we have:
    - A prompt
    - Two model responses (model_a and model_b)
    - Labels indicating which response is better
    
    Args:
        dataframe: Pandas DataFrame containing the data
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length for tokenization
    """
    
    def __init__(
        self, 
        dataframe: pd.DataFrame, 
        tokenizer: PreTrainedTokenizer, 
        max_length: int = 512
    ):
        self.data = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.data.iloc[idx]
        
        # Prepare the three text inputs
        prompt = str(row['prompt'])
        model_a_response = str(row['response_a'])
        model_b_response = str(row['response_b'])
        
        # Convert labels to single class
        # 0: model_a wins, 1: model_b wins, 2: tie
        if row['winner_model_a'] == 1:
            label = 0
        elif row['winner_model_b'] == 1:
            label = 1
        else:  # winner_tie == 1
            label = 2
            
        return {
            'prompt': prompt,
            'model_a_response': model_a_response,
            'model_b_response': model_b_response,
            'label': label
        }


class TestDataset(Dataset):
    """
    Test dataset for inference.
    
    Similar to LLMClassificationDataset but without labels.
    
    Args:
        dataframe: Pandas DataFrame containing test data
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length for tokenization
    """
    
    def __init__(
        self, 
        dataframe: pd.DataFrame, 
        tokenizer: PreTrainedTokenizer, 
        max_length: int = 512
    ):
        self.data = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, str]:
        row = self.data.iloc[idx]
        
        # Prepare the three text inputs
        prompt = str(row['prompt'])
        model_a_response = str(row['response_a'])
        model_b_response = str(row['response_b'])
            
        return {
            'prompt': prompt,
            'model_a_response': model_a_response,
            'model_b_response': model_b_response
        }


def collate_fn(
    batch: List[Dict[str, Any]], 
    tokenizer: PreTrainedTokenizer, 
    max_length: int = 512
) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for batch tokenization (training data).
    
    Tokenizes text inputs in batches for efficiency and handles
    padding and truncation.
    
    Args:
        batch: List of sample dictionaries
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length
        
    Returns:
        Dictionary containing tokenized inputs and labels
    """
    prompts = [item['prompt'] for item in batch]
    model_a_responses = [item['model_a_response'] for item in batch]
    model_b_responses = [item['model_b_response'] for item in batch]
    labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)
    
    # Tokenize each input type
    prompt_encoding = tokenizer(
        prompts, 
        padding=True, 
        truncation=True, 
        max_length=max_length, 
        return_tensors='pt'
    )
    
    model_a_encoding = tokenizer(
        model_a_responses, 
        padding=True, 
        truncation=True,
        max_length=max_length, 
        return_tensors='pt'
    )
    
    model_b_encoding = tokenizer(
        model_b_responses, 
        padding=True, 
        truncation=True,
        max_length=max_length, 
        return_tensors='pt'
    )
    
    return {
        'prompt_input_ids': prompt_encoding['input_ids'],
        'prompt_attention_mask': prompt_encoding['attention_mask'],
        'model_a_input_ids': model_a_encoding['input_ids'],
        'model_a_attention_mask': model_a_encoding['attention_mask'],
        'model_b_input_ids': model_b_encoding['input_ids'],
        'model_b_attention_mask': model_b_encoding['attention_mask'],
        'labels': labels
    }


def test_collate_fn(
    batch: List[Dict[str, str]], 
    tokenizer: PreTrainedTokenizer, 
    max_length: int = 512
) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for test data.
    
    Similar to collate_fn but without labels processing.
    
    Args:
        batch: List of sample dictionaries
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length
        
    Returns:
        Dictionary containing tokenized inputs
    """
    prompts = [item['prompt'] for item in batch]
    model_a_responses = [item['model_a_response'] for item in batch]
    model_b_responses = [item['model_b_response'] for item in batch]
    
    # Tokenize each input type
    prompt_encoding = tokenizer(
        prompts, 
        padding=True, 
        truncation=True, 
        max_length=max_length, 
        return_tensors='pt'
    )
    
    model_a_encoding = tokenizer(
        model_a_responses, 
        padding=True, 
        truncation=True,
        max_length=max_length, 
        return_tensors='pt'
    )
    
    model_b_encoding = tokenizer(
        model_b_responses, 
        padding=True, 
        truncation=True,
        max_length=max_length, 
        return_tensors='pt'
    )
    
    return {
        'prompt_input_ids': prompt_encoding['input_ids'],
        'prompt_attention_mask': prompt_encoding['attention_mask'],
        'model_a_input_ids': model_a_encoding['input_ids'],
        'model_a_attention_mask': model_a_encoding['attention_mask'],
        'model_b_input_ids': model_b_encoding['input_ids'],
        'model_b_attention_mask': model_b_encoding['attention_mask']
    }


class CollateFunction:
    """
    Picklable collate function class for training data.
    
    This class-based approach is needed for Windows multiprocessing
    compatibility, as nested functions cannot be pickled.
    
    Args:
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length
    """
    
    def __init__(self, tokenizer: PreTrainedTokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        return collate_fn(batch, self.tokenizer, self.max_length)


class TestCollateFunction:
    """
    Picklable collate function class for test data.
    
    This class-based approach is needed for Windows multiprocessing
    compatibility, as nested functions cannot be pickled.
    
    Args:
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length
    """
    
    def __init__(self, tokenizer: PreTrainedTokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, batch: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        return test_collate_fn(batch, self.tokenizer, self.max_length)
