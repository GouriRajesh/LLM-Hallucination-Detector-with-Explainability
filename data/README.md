# Data Directory

This directory contains the datasets for LLM hallucination detection.

## Structure

```
data/
├── raw/              # Original datasets from HuggingFace
│   ├── halueval_qa.csv
│   └── truthfulqa.csv
├── processed/        # Cleaned, standardized data ready for training
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   └── data_visualization.png
└── README.md
```

## Datasets

### HaluEval
- **Source**: [HuggingFace - pminervini/HaluEval](https://huggingface.co/datasets/pminervini/HaluEval)
- **Description**: Contains examples of hallucinated vs correct LLM outputs
- **Tasks**: Question answering, dialogue, summarization
- **Labels**: Binary (hallucinated/truthful)

### TruthfulQA
- **Source**: [HuggingFace - domenicrosati/TruthfulQA](https://huggingface.co/datasets/domenicrosati/TruthfulQA)
- **Description**: Questions where models often give false answers that humans might believe
- **Focus**: Factual accuracy, common misconceptions
- **Format**: Questions with correct and incorrect answers

## Processed Data Format

All processed datasets follow this unified schema:

| Column | Type | Description |
|--------|------|-------------|
| text | string | The LLM output/answer to evaluate |
| context | string | The question/prompt that generated the text |
| label | int | 0 = truthful, 1 = hallucinated |
| category | string | Type of hallucination (e.g., factual_error) |
| source | string | Original dataset (halueval/truthfulqa) |

## Statistics

Run the exploration notebook to see detailed statistics:
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

## Usage

```python
from src.data_loader import load_datasets
from src.data_processor import process_all_data

# Load raw data
raw_datasets = load_datasets()

# Process and split
splits = process_all_data(raw_datasets)

# Access splits
train_df = splits['train']
val_df = splits['val']
test_df = splits['test']
```