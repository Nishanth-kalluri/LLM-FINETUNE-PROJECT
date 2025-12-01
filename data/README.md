# Data Directory

Place your Kaggle competition data files here:

1. `train.csv` - Training data
2. `test.csv` - Test data

## Download Instructions

1. Go to: https://www.kaggle.com/competitions/llm-classification-finetuning/data
2. Accept the competition rules
3. Download the data files
4. Place `train.csv` and `test.csv` in this directory

## Expected Columns

### train.csv
- `id`: Unique identifier
- `model_a`: Name of model A
- `model_b`: Name of model B
- `prompt`: The input prompt
- `response_a`: Response from model A
- `response_b`: Response from model B
- `winner_model_a`: 1 if model A wins, 0 otherwise
- `winner_model_b`: 1 if model B wins, 0 otherwise
- `winner_tie`: 1 if tie, 0 otherwise

### test.csv
- `id`: Unique identifier
- `prompt`: The input prompt
- `response_a`: Response from model A
- `response_b`: Response from model B
