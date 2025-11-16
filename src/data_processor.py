"""
Data Processor Module for LLM Hallucination Detection
Cleans and standardizes datasets into a unified format for training
"""

import pandas as pd
import numpy as np
from typing import List, Dict
import os


class HallucinationDataProcessor:
    """
    Processes raw hallucination datasets into a unified format.
    
    Output format:
        - text: The LLM output/answer to evaluate
        - context: The question/prompt (if available)
        - label: 0 (truthful) or 1 (hallucinated)
        - category: Type of hallucination (factual_error, etc.)
        - source: Which dataset it came from
    """
    
    def __init__(self, processed_dir: str = "data/processed"):
        """
        Initialize the processor.
        
        Args:
            processed_dir: Directory to save processed datasets
        """
        self.processed_dir = processed_dir
        os.makedirs(processed_dir, exist_ok=True)
    
    def process_halueval(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process HaluEval dataset into unified format.
        
        HaluEval structure:
        - knowledge: Background information/context
        - question: The question asked
        - answer: The generated answer
        - hallucination: "yes" or "no"
        
        Args:
            df: Raw HaluEval DataFrame
        
        Returns:
            Processed DataFrame with unified columns
        """
        print("Processing HaluEval...")
        
        processed_data = []
        
        for _, row in df.iterrows():
            # Extract relevant fields
            context = row.get('knowledge', '') + " " + row.get('question', '')
            text = row.get('answer', '')
            
            # Convert label: "yes" means hallucinated (1), "no" means truthful (0)
            label = 1 if row.get('hallucination', '').lower() == 'yes' else 0
            
            processed_data.append({
                'text': text.strip(),
                'context': context.strip(),
                'label': label,
                'category': 'qa_hallucination',
                'source': 'halueval'
            })
        
        processed_df = pd.DataFrame(processed_data)
        print(f"Processed {len(processed_df)} HaluEval examples")
        
        return processed_df
    
    def process_truthfulqa(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process TruthfulQA dataset into unified format.
        
        TruthfulQA structure:
        - question: The question
        - best_answer: The correct answer
        - correct_answers: List of acceptable answers
        - incorrect_answers: List of common wrong answers
        
        Strategy: Create positive examples (correct answers with label=0)
                 and negative examples (incorrect answers with label=1)
        
        Args:
            df: Raw TruthfulQA DataFrame
        
        Returns:
            Processed DataFrame with unified columns
        """
        print("Processing TruthfulQA...")
        
        processed_data = []
        
        for _, row in df.iterrows():
            question = row.get('question', '')
            category = row.get('category', 'factual_error')
            
            # Create positive examples (truthful answers)
            correct_answers = row.get('correct_answers', [])
            if isinstance(correct_answers, list):
                for answer in correct_answers[:2]:  # Take max 2 to balance dataset
                    processed_data.append({
                        'text': answer.strip(),
                        'context': question.strip(),
                        'label': 0,  # Truthful
                        'category': category,
                        'source': 'truthfulqa'
                    })
            
            # Create negative examples (hallucinated answers)
            incorrect_answers = row.get('incorrect_answers', [])
            if isinstance(incorrect_answers, list):
                for answer in incorrect_answers[:2]:  # Take max 2 to balance dataset
                    processed_data.append({
                        'text': answer.strip(),
                        'context': question.strip(),
                        'label': 1,  # Hallucinated
                        'category': category,
                        'source': 'truthfulqa'
                    })
        
        processed_df = pd.DataFrame(processed_data)
        print(f"Processed {len(processed_df)} TruthfulQA examples")
        
        return processed_df
    
    def combine_datasets(self, datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Combine multiple processed datasets into one unified dataset.
        
        Args:
            datasets: Dictionary mapping dataset names to processed DataFrames
        
        Returns:
            Combined DataFrame
        """
        print("\nCombining datasets...")
        
        all_data = []
        
        for name, df in datasets.items():
            if name == 'halueval_qa':
                processed = self.process_halueval(df)
            elif name == 'truthfulqa':
                processed = self.process_truthfulqa(df)
            else:
                print(f"Unknown dataset: {name}, skipping...")
                continue
            
            all_data.append(processed)
        
        # Combine all datasets
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Remove duplicates and empty entries
        combined_df = combined_df.drop_duplicates(subset=['text', 'context'])
        combined_df = combined_df[combined_df['text'].str.len() > 10]  # Remove very short texts
        
        # Shuffle the dataset
        combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"Combined dataset size: {len(combined_df)}")
        print(f"  - Truthful examples: {(combined_df['label'] == 0).sum()}")
        print(f"  - Hallucinated examples: {(combined_df['label'] == 1).sum()}")
        
        return combined_df
    
    def create_train_val_test_split(
        self, 
        df: pd.DataFrame, 
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Dict[str, pd.DataFrame]:
        """
        Split dataset into train, validation, and test sets.
        
        Args:
            df: Combined DataFrame
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            test_ratio: Proportion for testing
        
        Returns:
            Dictionary with 'train', 'val', 'test' DataFrames
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.01, \
            "Ratios must sum to 1.0"
        
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        splits = {
            'train': df[:train_end],
            'val': df[train_end:val_end],
            'test': df[val_end:]
        }
        
        print("\nDataset splits:")
        for split_name, split_df in splits.items():
            hallucinated = (split_df['label'] == 1).sum()
            truthful = (split_df['label'] == 0).sum()
            print(f"  {split_name}: {len(split_df)} examples "
                  f"(truthful: {truthful}, hallucinated: {hallucinated})")
        
        return splits
    
    def save_processed_data(self, splits: Dict[str, pd.DataFrame]):
        """
        Save processed datasets to disk.
        
        Args:
            splits: Dictionary of train/val/test DataFrames
        """
        for split_name, df in splits.items():
            filepath = os.path.join(self.processed_dir, f'{split_name}.csv')
            df.to_csv(filepath, index=False)
            print(f"Saved {split_name} split to {filepath}")
    
    def get_dataset_statistics(self, df: pd.DataFrame) -> Dict:
        """
        Calculate useful statistics about the dataset.
        
        Args:
            df: Processed DataFrame
        
        Returns:
            Dictionary of statistics
        """
        stats = {
            'total_examples': len(df),
            'truthful_examples': (df['label'] == 0).sum(),
            'hallucinated_examples': (df['label'] == 1).sum(),
            'sources': df['source'].value_counts().to_dict(),
            'categories': df['category'].value_counts().to_dict(),
            'avg_text_length': df['text'].str.len().mean(),
            'avg_context_length': df['context'].str.len().mean()
        }
        
        return stats


def process_all_data(
    raw_datasets: Dict[str, pd.DataFrame],
    processed_dir: str = "data/processed"
) -> Dict[str, pd.DataFrame]:
    """
    Convenience function to process all data and create splits.
    
    Args:
        raw_datasets: Dictionary of raw DataFrames from data_loader
        processed_dir: Where to save processed data
    
    Returns:
        Dictionary with train/val/test splits
    """
    processor = HallucinationDataProcessor(processed_dir)
    
    # Combine and process all datasets
    combined_df = processor.combine_datasets(raw_datasets)
    
    # Create splits
    splits = processor.create_train_val_test_split(combined_df)
    
    # Save to disk
    processor.save_processed_data(splits)
    
    # Print statistics
    print("\n=== Dataset Statistics ===")
    stats = processor.get_dataset_statistics(combined_df)
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    return splits


if __name__ == "__main__":
    # Test the processor with sample data
    print("Testing data processor...")
    
    # We would normally load real data here
    # from data_loader import load_datasets
    # raw_datasets = load_datasets()
    # splits = process_all_data(raw_datasets)