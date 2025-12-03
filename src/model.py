"""
Hallucination Detection Model
BERT-based classifier
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from typing import Dict, Tuple


class HallucinationDetector(nn.Module):
    """
    BERT-based model for hallucination detection.
    
    Architecture:
    - Pre-trained transformer (BERT)
    - Dropout layer for regularization
    - Linear classifier (768 -> 2 classes)
    - Softmax for probabilities
    """
    
    def __init__(
        self,
        model_name: str = 'bert-base-uncased',
        num_labels: int = 2,
        dropout_rate: float = 0.3
    ):
        """
        Initialize the model.
        
        Args:
            model_name: HuggingFace model identifier
            num_labels: Number of classes (2 for binary classification)
            dropout_rate: Dropout probability for regularization
        """
        super(HallucinationDetector, self).__init__()
        
        # Load pre-trained transformer
        self.config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name)
        
        # Classification head
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)
        
        self.num_labels = num_labels
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs (batch_size, seq_length)
            attention_mask: Attention mask (batch_size, seq_length)
            labels: Ground truth labels (batch_size,) - optional
        
        Returns:
            Dictionary with:
                - logits: Raw predictions (batch_size, num_labels)
                - probabilities: Softmax probabilities (batch_size, num_labels)
                - loss: Cross-entropy loss (if labels provided)
        """
        # Get transformer outputs
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use [CLS] token representation (first token)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        # Apply dropout and classifier
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        # Calculate probabilities
        probabilities = torch.softmax(logits, dim=-1)
        
        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        
        return {
            'logits': logits,
            'probabilities': probabilities,
            'loss': loss
        }
    
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions with confidence scores.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
        
        Returns:
            Tuple of (predictions, confidences)
            - predictions: Predicted class (0 or 1)
            - confidences: Confidence scores (0-1)
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            probabilities = outputs['probabilities']
            
            # Get predicted class and confidence
            confidences, predictions = torch.max(probabilities, dim=-1)
            
        return predictions, confidences


def create_model(
    model_name: str = 'bert-base-uncased'
) -> nn.Module:
    """
    Factory function to create a hallucination detection model.
    
    Args:
        model_name: HuggingFace model identifier
                   Options: 'bert-base-uncased', 'roberta-base', 'distilbert-base-uncased'
    
    Returns:
        Initialized model
    """
    model = HallucinationDetector(model_name)
    print(f"Created HallucinationDetector using {model_name}")
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    return model
