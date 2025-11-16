"""
Data Loader Module for LLM Hallucination Detection
Downloads and loads hallucination datasets from HuggingFace
"""

import os
from datasets import load_dataset
import pandas as pd
from typing import Dict, Tuple
from tqdm import tqdm


class HallucinationDataLoader:
    """
    Handles loading of hallucination detection datasets.
    
    Supports:
    - HaluEval: Comprehensive hallucination evaluation dataset
    - TruthfulQA: Questions that some humans would answer falsely
    """
    
    def __init__(self, data_dir: str = "data/raw"):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Directory to store raw datasets
        """
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def load_halueval(self, subset: str = "qa_samples") -> pd.DataFrame:
        """
        Load HaluEval dataset from HuggingFace.
        
        HaluEval contains examples of hallucinated vs correct outputs
        across different tasks (QA, dialogue, summarization).
        
        Args:
            subset: Which subset to load. Options:
                   - 'qa_samples': Question answering examples
                   - 'dialogue_samples': Dialogue examples
                   - 'summarization_samples': Summarization examples
        
        Returns:
            DataFrame with columns: [question/input, right_answer, 
                                     hallucinated_answer, label]
        """
        print(f"Loading HaluEval dataset (subset: {subset})...")
        
        try:
            # Load from HuggingFace
            dataset = load_dataset("pminervini/HaluEval", subset)
            
            # Convert to pandas for easier manipulation
            df = pd.DataFrame(dataset['data'])
            
            print(f"Loaded {len(df)} examples from HaluEval")
            return df
            
        except Exception as e:
            print(f"Error loading HaluEval: {e}")
            return pd.DataFrame()
    
    def load_truthfulqa(self) -> pd.DataFrame:
        """
        Load TruthfulQA dataset from HuggingFace.
        
        TruthfulQA contains questions where models often give false answers
        that humans might believe. Great for detecting factual hallucinations.
        
        Returns:
            DataFrame with columns: [question, best_answer, correct_answers,
                                     incorrect_answers, category]
        """
        print("Loading TruthfulQA dataset...")
        
        try:
            # Load generation task (open-ended answers)
            dataset = load_dataset("truthful_qa", "generation")
            
            # Convert validation split to pandas
            df = pd.DataFrame(dataset['validation'])
            
            print(f"Loaded {len(df)} examples from TruthfulQA")
            return df
            
        except Exception as e:
            print(f"Error loading TruthfulQA: {e}")
            return pd.DataFrame()
    
    def save_raw_data(self, df: pd.DataFrame, filename: str):
        """
        Save raw dataset to disk.
        
        Args:
            df: DataFrame to save
            filename: Name of the file (without path)
        """
        filepath = os.path.join(self.data_dir, filename)
        df.to_csv(filepath, index=False)
        print(f"Saved to {filepath}")
    
    def load_all_datasets(self) -> Dict[str, pd.DataFrame]:
        """
        Load all available datasets.
        
        Returns:
            Dictionary mapping dataset names to DataFrames
        """
        datasets = {}
        
        # Load HaluEval (QA subset as it's most straightforward)
        halueval = self.load_halueval(subset="qa_samples")
        if not halueval.empty:
            datasets['halueval_qa'] = halueval
            self.save_raw_data(halueval, 'halueval_qa.csv')
        
        # Load TruthfulQA
        truthfulqa = self.load_truthfulqa()
        if not truthfulqa.empty:
            datasets['truthfulqa'] = truthfulqa
            self.save_raw_data(truthfulqa, 'truthfulqa.csv')
        
        print(f"Successfully loaded {len(datasets)} datasets")
        return datasets


# Convenience function for quick loading
def load_datasets(data_dir: str = "data/raw") -> Dict[str, pd.DataFrame]:
    """
    Quick function to load all datasets.
    
    Usage:
        datasets = load_datasets()
        halueval_df = datasets['halueval_qa']
        truthfulqa_df = datasets['truthfulqa']
    """
    loader = HallucinationDataLoader(data_dir)
    return loader.load_all_datasets()


if __name__ == "__main__":
    # Test the loader
    print("Testing data loader...")
    datasets = load_datasets()
    
    for name, df in datasets.items():
        print(f"\n{name}:")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {df.columns.tolist()}")