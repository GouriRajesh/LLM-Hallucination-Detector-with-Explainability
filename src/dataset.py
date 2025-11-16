"""
PyTorch Dataset for Hallucination Detection
Prepares data for BERT/RoBERTa model training
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
from transformers import AutoTokenizer
from typing import Dict, List


class HallucinationDataset(Dataset):
    """
    PyTorch Dataset for hallucination detection.
    
    Combines text and context, tokenizes them, and prepares for BERT-style models.
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer: AutoTokenizer,
        max_length: int = 256,
        include_context: bool = True
    ):
        """
        Initialize the dataset.
        
        Args:
            data: DataFrame with columns [text, context, label]
            tokenizer: HuggingFace tokenizer (BERT/RoBERTa)
            max_length: Maximum sequence length for tokenization
            include_context: Whether to include context (question) with text (answer)
        """
        self.data = data.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.include_context = include_context
        
    def __len__(self) -> int:
        """Return the number of examples."""
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single example.
        
        Returns:
            Dictionary with keys: input_ids, attention_mask, labels
        """
        row = self.data.iloc[idx]
        
        # Combine context and text
        # Format: [CLS] context [SEP] text [SEP]
        if self.include_context and pd.notna(row['context']) and row['context'].strip():
            full_text = f"{row['context']} [SEP] {row['text']}"
        else:
            full_text = row['text']
        
        # Tokenize
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Get label (0 = truthful, 1 = hallucinated)
        label = torch.tensor(row['label'], dtype=torch.long)
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': label
        }
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Calculate class weights for handling imbalanced datasets.
        
        Returns:
            Tensor of weights [weight_for_0, weight_for_1]
        """
        label_counts = self.data['label'].value_counts().sort_index()
        total = len(self.data)
        
        # Weight = total / (num_classes * count_for_class)
        weights = torch.tensor([
            total / (2 * label_counts[0]),
            total / (2 * label_counts[1])
        ], dtype=torch.float)
        
        return weights


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    batch_size: int = 16,
    max_length: int = 256,
    include_context: bool = True
) -> Dict[str, torch.utils.data.DataLoader]:
    """
    Create DataLoaders for train, validation, and test sets.
    
    Args:
        train_df, val_df, test_df: DataFrames with processed data
        tokenizer: HuggingFace tokenizer
        batch_size: Batch size for training
        max_length: Maximum sequence length
        include_context: Whether to include context with text
    
    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders
    """
    from torch.utils.data import DataLoader
    
    # Create datasets
    train_dataset = HallucinationDataset(train_df, tokenizer, max_length, include_context)
    val_dataset = HallucinationDataset(val_df, tokenizer, max_length, include_context)
    test_dataset = HallucinationDataset(test_df, tokenizer, max_length, include_context)
    
    # Create dataloaders
    dataloaders = {
        'train': DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,  # Shuffle training data
            num_workers=2  # Use 0 for Windows, 2-4 for Linux/Mac
        ),
        'val': DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        ),
        'test': DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
    }
    
    print(f"Created DataLoaders:")
    print(f"  Train: {len(train_dataset)} examples, {len(dataloaders['train'])} batches")
    print(f"  Val: {len(val_dataset)} examples, {len(dataloaders['val'])} batches")
    print(f"  Test: {len(test_dataset)} examples, {len(dataloaders['test'])} batches")
    
    return dataloaders


if __name__ == "__main__":
    # Test the dataset
    print("Testing HallucinationDataset...")
    
    # Load sample data
    import pandas as pd
    from transformers import AutoTokenizer
    
    sample_data = pd.DataFrame({
        'text': ['The sky is green.', 'Water is H2O.'],
        'context': ['What color is the sky?', 'What is the chemical formula for water?'],
        'label': [1, 0]
    })
    
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    dataset = HallucinationDataset(sample_data, tokenizer)
    
    print(f"Dataset length: {len(dataset)}")
    print(f"First example: {dataset[0]}")
    print(f"Class weights: {dataset.get_class_weights()}")