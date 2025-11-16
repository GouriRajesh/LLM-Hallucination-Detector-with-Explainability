"""
Hallucination Detection Model
BERT/RoBERTa-based classifier with uncertainty quantification
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from typing import Dict, Tuple


class HallucinationDetector(nn.Module):
    """
    BERT/RoBERTa-based model for hallucination detection.
    
    Architecture:
    - Pre-trained transformer (BERT/RoBERTa)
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


class HallucinationDetectorWithUncertainty(HallucinationDetector):
    """
    Extended model with Monte Carlo Dropout for uncertainty estimation.
    
    This helps identify when the model is unsure about its predictions,
    which is crucial for production deployment.
    """
    
    def __init__(self, model_name: str = 'bert-base-uncased', dropout_rate: float = 0.3):
        super().__init__(model_name, num_labels=2, dropout_rate=dropout_rate)
        
    def predict_with_uncertainty(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_samples: int = 10
    ) -> Dict[str, torch.Tensor]:
        """
        Predict with uncertainty quantification using MC Dropout.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            num_samples: Number of forward passes with dropout
        
        Returns:
            Dictionary with:
                - prediction: Most likely class
                - confidence: Mean probability of predicted class
                - uncertainty: Standard deviation of probabilities
                - all_probabilities: All MC samples (for analysis)
        """
        self.train()  # Keep dropout active
        
        all_probabilities = []
        
        with torch.no_grad():
            for _ in range(num_samples):
                outputs = self.forward(input_ids, attention_mask)
                all_probabilities.append(outputs['probabilities'])
        
        # Stack all samples: (num_samples, batch_size, num_classes)
        all_probabilities = torch.stack(all_probabilities)
        
        # Calculate mean and std across samples
        mean_probabilities = all_probabilities.mean(dim=0)
        std_probabilities = all_probabilities.std(dim=0)
        
        # Get final prediction and confidence
        confidence, prediction = torch.max(mean_probabilities, dim=-1)
        
        # Uncertainty is the std of the predicted class
        uncertainty = std_probabilities.gather(1, prediction.unsqueeze(1)).squeeze(1)
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'uncertainty': uncertainty,
            'mean_probabilities': mean_probabilities,
            'all_probabilities': all_probabilities
        }


def create_model(
    model_name: str = 'bert-base-uncased',
    use_uncertainty: bool = True
) -> nn.Module:
    """
    Factory function to create a hallucination detection model.
    
    Args:
        model_name: HuggingFace model identifier
                   Options: 'bert-base-uncased', 'roberta-base', 'distilbert-base-uncased'
        use_uncertainty: Whether to use uncertainty quantification
    
    Returns:
        Initialized model
    """
    if use_uncertainty:
        model = HallucinationDetectorWithUncertainty(model_name)
        print(f"Created HallucinationDetectorWithUncertainty using {model_name}")
    else:
        model = HallucinationDetector(model_name)
        print(f"Created HallucinationDetector using {model_name}")
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing HallucinationDetector...")
    
    model = create_model('bert-base-uncased', use_uncertainty=True)
    
    # Test forward pass
    batch_size = 2
    seq_length = 128
    
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    attention_mask = torch.ones((batch_size, seq_length))
    labels = torch.tensor([0, 1])
    
    outputs = model(input_ids, attention_mask, labels)
    print(f"\nOutput keys: {outputs.keys()}")
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Loss: {outputs['loss'].item():.4f}")