"""
Enhanced Prediction with Wikipedia Verification
Combines model predictions with external fact-checking
"""

import torch
from typing import Dict
from .wikipedia_verifier import WikipediaVerifier


class EnhancedPredictor:
    """
    Enhanced hallucination predictor with Wikipedia verification.
    """
    
    def __init__(self, model, tokenizer, use_wikipedia: bool = True, 
                 wiki_confidence_threshold: float = 0.95):
        """
        Initialize enhanced predictor.
        
        Args:
            model: Trained hallucination detection model
            tokenizer: Tokenizer for the model
            use_wikipedia: Whether to use Wikipedia verification
            wiki_confidence_threshold: Confidence threshold below which to use Wikipedia
        """
        self.model = model
        self.tokenizer = tokenizer
        self.use_wikipedia = use_wikipedia
        self.wiki_confidence_threshold = wiki_confidence_threshold
        self.device = next(model.parameters()).device
        
        if use_wikipedia:
            self.wiki_verifier = WikipediaVerifier()
    
    def predict(self, text: str, context: str = "") -> Dict:
        """
        Predict if text is a hallucination using model and optionally Wikipedia.
        
        Args:
            text: The text to verify
            context: Optional context/question
        
        Returns:
            Dictionary with prediction results
        """
        # Get model prediction
        model_result = self._predict_with_model(text, context)
        
        # If model is confident enough, return model result
        if not self.use_wikipedia or model_result['confidence'] >= self.wiki_confidence_threshold:
            model_result['method'] = 'model_only'
            model_result['wikipedia_result'] = None
            return model_result
        
        # Model is uncertain - use Wikipedia for verification
        wiki_result = self.wiki_verifier.verify_claim(text)
        
        # Combine results
        return self._combine_results(model_result, wiki_result)
    
    def _predict_with_model(self, text: str, context: str = "") -> Dict:
        """
        Get prediction from trained model.
        
        Args:
            text: Text to classify
            context: Optional context
        
        Returns:
            Model prediction dictionary
        """
        self.model.eval()
        
        # Prepare input (match training format)
        if context and context.strip():
            full_text = f"{context} [SEP] {text}"
        else:
            full_text = text
        
        # Tokenize
        encoding = self.tokenizer(
            full_text,
            max_length=128,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Predict
        with torch.no_grad():
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            outputs = self.model(input_ids, attention_mask)
            
            probabilities = outputs['probabilities'].cpu().numpy()[0]
            prediction = 'Truthful' if probabilities[0] > probabilities[1] else 'Hallucinated'
            confidence = max(probabilities)
            
            return {
                'prediction': prediction,
                'confidence': float(confidence),
                'prob_truthful': float(probabilities[0]),
                'prob_hallucinated': float(probabilities[1])
            }
    
    def _combine_results(self, model_result: Dict, wiki_result: Dict) -> Dict:
        """
        Combine model and Wikipedia results using weighted voting.
        
        Args:
            model_result: Result from trained model
            wiki_result: Result from Wikipedia verification
        
        Returns:
            Combined prediction
        """
        # If Wikipedia couldn't verify, return model result
        if wiki_result['verified'] is None:
            model_result['method'] = 'model_only (wiki_unavailable)'
            model_result['wikipedia_result'] = wiki_result
            return model_result
        
        # Weight assignments
        model_weight = 0.4
        wiki_weight = 0.6  # Trust Wikipedia more when model is uncertain
        
        # Calculate weighted scores
        model_truthful_score = model_result['prob_truthful'] * model_weight
        model_hallucinated_score = model_result['prob_hallucinated'] * model_weight
        
        wiki_truthful_score = (wiki_result['confidence'] if wiki_result['verified'] else 0) * wiki_weight
        wiki_hallucinated_score = (wiki_result['confidence'] if not wiki_result['verified'] else 0) * wiki_weight
        
        # Combine
        total_truthful = model_truthful_score + wiki_truthful_score
        total_hallucinated = model_hallucinated_score + wiki_hallucinated_score
        
        final_prediction = 'Truthful' if total_truthful > total_hallucinated else 'Hallucinated'
        final_confidence = max(total_truthful, total_hallucinated)
        
        return {
            'prediction': final_prediction,
            'confidence': float(final_confidence),
            'prob_truthful': float(total_truthful),
            'prob_hallucinated': float(total_hallucinated),
            'method': 'hybrid (model + wikipedia)',
            'model_prediction': model_result['prediction'],
            'model_confidence': model_result['confidence'],
            'wikipedia_verified': wiki_result['verified'],
            'wikipedia_confidence': wiki_result['confidence'],
            'wikipedia_source': wiki_result.get('source'),
            'wikipedia_evidence': wiki_result.get('evidence')
        }


def create_enhanced_predictor(model, tokenizer, use_wikipedia: bool = True) -> EnhancedPredictor:
    """
    Factory function to create an enhanced predictor.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer
        use_wikipedia: Whether to enable Wikipedia verification
    
    Returns:
        EnhancedPredictor instance
    """
    return EnhancedPredictor(model, tokenizer, use_wikipedia=use_wikipedia)