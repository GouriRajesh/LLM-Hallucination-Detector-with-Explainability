"""
LLM Hallucination Detector
A system to detect and explain when language models hallucinate
"""

__version__ = "0.1.0"
__author__ = "Gouri Rajesh"

from .data_loader import HallucinationDataLoader, load_datasets
from .data_processor import HallucinationDataProcessor, process_all_data

__all__ = [
    'HallucinationDataLoader',
    'load_datasets',
    'HallucinationDataProcessor',
    'process_all_data'
]