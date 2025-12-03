"""
Explainability Module for Hallucination Detection
Provides interpretable explanations for model predictions using LIME and attention
"""

import torch
import numpy as np
from lime.lime_text import LimeTextExplainer
from typing import Dict, List
import matplotlib.pyplot as plt
from transformers import AutoTokenizer


class HallucinationExplainer:
    """
    Provides explanations for why the model classified text as hallucinated or truthful.
    
    Methods:
    1. LIME (Local Interpretable Model-agnostic Explanations)
    2. Attention Visualization
    3. Token Importance Scores
    """
    
    def __init__(self, model, tokenizer: AutoTokenizer, device=None):
        """
        Initialize explainer.
        
        Args:
            model: Trained HallucinationDetector model
            tokenizer: HuggingFace tokenizer
            device: Device for inference
        """
        self.model = model
        self.tokenizer = tokenizer
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize LIME explainer
        self.lime_explainer = LimeTextExplainer(
            class_names=['Truthful', 'Hallucinated'],
            bow=False  # Don't use bag of words
        )
    
    def _predict_proba(self, texts: List[str]) -> np.ndarray:
        """
        Predict probabilities for a batch of texts (for LIME).
        
        Args:
            texts: List of text strings
        
        Returns:
            Array of shape (batch_size, 2) with probabilities
        """
        probabilities = []
        
        with torch.no_grad():
            for text in texts:
                # Tokenize
                encoding = self.tokenizer(
                    text,
                    max_length=256,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt'
                )
                
                input_ids = encoding['input_ids'].to(self.device)
                attention_mask = encoding['attention_mask'].to(self.device)
                
                # Get prediction
                outputs = self.model(input_ids, attention_mask)
                probs = outputs['probabilities'][0].cpu().numpy()
                probabilities.append(probs)
        
        return np.array(probabilities)
    
    def explain_with_lime(
        self,
        text: str,
        context: str = "",
        num_features: int = 10,
        num_samples: int = 1000
    ) -> Dict:
        """
        Generate LIME explanation for a prediction.
        
        LIME works by:
        1. Creating perturbed versions of the input
        2. Getting predictions for perturbed inputs
        3. Fitting a simple linear model to approximate the complex model
        4. Showing which words matter most
        
        Args:
            text: Text to explain
            context: Optional context (question/prompt)
            num_features: Number of top features to show
            num_samples: Number of perturbed samples to generate
        
        Returns:
            Dictionary with explanation results
        """
        # Combine context and text
        if context:
            full_text = f"{context} [SEP] {text}"
        else:
            full_text = text
        
        # Generate explanation
        explanation = self.lime_explainer.explain_instance(
            full_text,
            self._predict_proba,
            num_features=num_features,
            num_samples=num_samples
        )
        
        # Get word importance scores
        word_scores = explanation.as_list()
        
        # Get prediction
        probs = self._predict_proba([full_text])[0]
        prediction = int(np.argmax(probs))
        confidence = float(probs[prediction])
        
        return {
            'text': text,
            'context': context,
            'prediction': 'Hallucinated' if prediction == 1 else 'Truthful',
            'confidence': confidence,
            'word_importances': word_scores,
            'explanation_object': explanation,
            'probabilities': {
                'truthful': float(probs[0]),
                'hallucinated': float(probs[1])
            }
        }
    
    def get_attention_weights(
        self,
        text: str,
        context: str = ""
    ) -> Dict:
        """
        Extract attention weights from the model.
        
        Attention weights show which words the model focused on when making its decision.
        
        Args:
            text: Text to analyze
            context: Optional context
        
        Returns:
            Dictionary with tokens and attention weights
        """
        # Combine text
        if context:
            full_text = f"{context} [SEP] {text}"
        else:
            full_text = text
        
        # Tokenize
        encoding = self.tokenizer(
            full_text,
            max_length=256,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Get tokens
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        
        # Get prediction and attention
        with torch.no_grad():
            # If the model supports output_attentions
            try:
                outputs = self.model.transformer(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_attentions=True
                )
                
                # Get last layer attention
                # Shape: (batch, num_heads, seq_len, seq_len)
                last_layer_attention = outputs.attentions[-1]
                
                # Average over heads and get attention to [CLS] token
                # Shape: (seq_len,)
                avg_attention = last_layer_attention[0].mean(dim=0)[0].cpu().numpy()
                
            except:
                # Fallback: use attention mask as proxy
                avg_attention = attention_mask[0].cpu().numpy().astype(float)
                avg_attention = avg_attention / avg_attention.sum()
        
        # Filter out padding tokens
        valid_tokens = []
        valid_attention = []
        
        for token, attn, mask in zip(tokens, avg_attention, attention_mask[0].cpu()):
            if mask.item() == 1 and token not in ['[PAD]', '[CLS]', '[SEP]']:
                valid_tokens.append(token)
                valid_attention.append(float(attn))
        
        return {
            'tokens': valid_tokens,
            'attention_weights': valid_attention,
            'text': text,
            'context': context
        }
    
    
    def visualize_attention(
        self,
        attention_result: Dict,
        save_path: str = None
    ):
        """
        Visualize attention weights.
        
        Args:
            attention_result: Result from get_attention_weights()
            save_path: Path to save plot
        """
        tokens = attention_result['tokens']
        weights = attention_result['attention_weights']
        
        plt.figure(figsize=(12, 4))
        plt.bar(range(len(tokens)), weights, color='steelblue', alpha=0.7)
        plt.xticks(range(len(tokens)), tokens, rotation=45, ha='right')
        plt.xlabel('Tokens', fontsize=12)
        plt.ylabel('Attention Weight', fontsize=12)
        plt.title('Attention Weights per Token', fontsize=14, fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved attention visualization to {save_path}")
        
        plt.show()
    