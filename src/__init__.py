"""
LLM Hallucination Detector
A system to detect and explain when language models hallucinate
"""

__version__ = "0.1.0"
__author__ = "Gouri Rajesh"

from .data_loader import HallucinationDataLoader, load_datasets
from .data_processor import HallucinationDataProcessor, process_all_data
from .dataset import HallucinationDataset, create_dataloaders
from .model import HallucinationDetector, create_model
from .trainer import HallucinationTrainer, train_model
from .evaluator import ModelEvaluator, evaluate_model

__all__ = [
    'HallucinationDataLoader',
    'load_datasets',
    'HallucinationDataProcessor',
    'process_all_data',
    'HallucinationDataset',
    'create_dataloaders',
    'HallucinationDetector',
    'create_model',
    'HallucinationTrainer',
    'train_model',
    'ModelEvaluator',
    'evaluate_model'
]