# LLM Classification Finetuning with PyTorch Lightning

This project implements a comprehensive solution for the [LLM Classification Finetuning](https://www.kaggle.com/competitions/llm-classification-finetuning) Kaggle competition using PyTorch Lightning and BERT.

Based on the notebook: https://www.kaggle.com/code/tianyipeng/gats-llm-finetuning-classification

## 📊 Problem Overview

The task is to classify which response (Model A, Model B, or Tie) is better for given prompts. This is a 3-class classification problem where we predict probabilities for:

- **winner_model_a**: Probability that Model A's response is better
- **winner_model_b**: Probability that Model B's response is better  
- **winner_tie**: Probability that both responses are equally good

## 🏗️ Project Structure

```
LLM-finetune-project/
├── data/                    # Place your data files here
│   ├── train.csv           # Training data from Kaggle
│   └── test.csv            # Test data from Kaggle
├── src/
│   ├── __init__.py
│   ├── config.py           # Configuration and hyperparameters
│   ├── dataset.py          # Dataset classes and collate functions
│   ├── data_module.py      # PyTorch Lightning DataModule
│   └── model.py            # Model architecture
├── checkpoints/            # Model checkpoints (created during training)
├── output/                 # Output files and logs (created during training)
│   ├── submission.csv      # Final predictions
│   └── tb_logs/            # TensorBoard logs
├── train.py                # Training script
├── inference.py            # Inference script
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment (optional but recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Data

Download the competition data from Kaggle:
- Go to: https://www.kaggle.com/competitions/llm-classification-finetuning/data
- Download `train.csv` and `test.csv`
- Place them in the `data/` directory

### 3. Train the Model

```bash
# Basic training
python train.py

# With custom parameters
python train.py --epochs 5 --batch_size 8 --lr 3e-5

# With early stopping
python train.py --early_stopping --patience 3
```

### 4. Run Inference

```bash
# Generate predictions
python inference.py --checkpoint checkpoints/llm-classification-epoch=00-val_acc=0.44.ckpt
```

## ⚙️ Configuration Options

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 2 | Number of training epochs |
| `--batch_size` | 16 | Batch size |
| `--lr` | 5e-5 | Learning rate |
| `--max_length` | 512 | Maximum sequence length |
| `--hidden_dim` | 256 | Hidden dimension in classifier |
| `--dropout` | 0.1 | Dropout rate |
| `--seed` | 42 | Random seed |
| `--num_workers` | 4 | DataLoader workers |
| `--no_mixed_precision` | False | Disable mixed precision training |
| `--early_stopping` | False | Enable early stopping |
| `--patience` | 3 | Early stopping patience |

### Inference Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--checkpoint` | Required | Path to model checkpoint |
| `--batch_size` | 32 | Batch size for inference |
| `--output_file` | output/submission.csv | Output file path |

## 🧠 Model Architecture

The model uses a pre-trained BERT as the backbone with a custom classification head:

1. **BERT Encoder**: Processes three inputs (prompt, response_a, response_b)
2. **[CLS] Token Extraction**: Extracts [CLS] embeddings from each input
3. **Concatenation**: Combines all three embeddings
4. **Classification Head**: 
   - Linear(768*3 → 256) → ReLU → Dropout
   - Linear(256 → 128) → ReLU → Dropout  
   - Linear(128 → 3)

BERT parameters are frozen by default to speed up training.

## 📊 Training Details

- **Optimizer**: AdamW
- **Scheduler**: StepLR (step_size=2, gamma=0.1)
- **Loss**: CrossEntropyLoss
- **Mixed Precision**: Enabled by default (16-bit)
- **Gradient Clipping**: 1.0
- **Validation**: Once per epoch

## 📈 Monitoring Training

### TensorBoard

```bash
# Start TensorBoard
tensorboard --logdir output/tb_logs

# Open in browser: http://localhost:6006
```

### Logged Metrics

- `train_loss`: Training loss (step and epoch)
- `train_acc`: Training accuracy (step and epoch)
- `val_loss`: Validation loss (epoch)
- `val_acc`: Validation accuracy (epoch)

## 🔧 Troubleshooting

### CUDA Out of Memory

- Reduce batch size: `--batch_size 8`
- Reduce max length: `--max_length 256`
- Disable mixed precision: `--no_mixed_precision`

### Slow Training

- Increase batch size if GPU memory allows
- Reduce num_workers on Windows
- Enable mixed precision (default)

### Data Not Found

Make sure `train.csv` and `test.csv` are in the `data/` directory.

## 📝 Expected Results

Based on the original notebook, you should achieve approximately:
- **Validation Accuracy**: ~44% after 2 epochs

Note: The competition uses a different metric (log loss), so focus on the submission scores on Kaggle for true performance.

## 📚 References

- Original Kaggle Notebook: https://www.kaggle.com/code/tianyipeng/gats-llm-finetuning-classification
- Competition: https://www.kaggle.com/competitions/llm-classification-finetuning
- PyTorch Lightning: https://lightning.ai/docs/pytorch/stable/
- HuggingFace Transformers: https://huggingface.co/docs/transformers/

## 📄 License

This project is for educational purposes. Please follow Kaggle's competition rules if using for submissions.
