"""
Evaluation Module for Hallucination Detection
Provides comprehensive model evaluation and visualization
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_curve, auc
)
from typing import Dict, List
import os
from tqdm import tqdm


class ModelEvaluator:
    """
    Comprehensive model evaluation with visualizations.
    """
    
    def __init__(self, model, device=None):
        """
        Initialize evaluator.
        
        Args:
            model: Trained hallucination detection model
            device: Device for inference
        """
        self.model = model
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        self.model.eval()
    
    def evaluate_dataset(self, data_loader) -> Dict:
        """
        Evaluate model on a dataset.
        
        Args:
            data_loader: DataLoader for evaluation
        
        Returns:
            Dictionary with predictions, labels, and probabilities
        """
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating on test set"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels']
                
                outputs = self.model(input_ids, attention_mask)
                probabilities = outputs['probabilities']
                predictions = torch.argmax(probabilities, dim=-1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        return {
            'predictions': np.array(all_predictions),
            'labels': np.array(all_labels),
            'probabilities': np.array(all_probabilities)
        }
    
    def calculate_metrics(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        probabilities: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Calculate comprehensive metrics.
        
        Args:
            predictions: Predicted labels
            labels: True labels
            probabilities: Prediction probabilities (optional)
        
        Returns:
            Dictionary of metrics
        """
        # Basic metrics
        accuracy = accuracy_score(labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average='binary'
        )
        
        # Confusion matrix
        cm = confusion_matrix(labels, predictions)
        tn, fp, fn, tp = cm.ravel()
        
        # Specificity (true negative rate)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'specificity': specificity,
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn)
        }
        
        # ROC-AUC if probabilities provided
        if probabilities is not None:
            fpr, tpr, _ = roc_curve(labels, probabilities[:, 1])
            roc_auc = auc(fpr, tpr)
            metrics['roc_auc'] = roc_auc
        
        return metrics
    
    def plot_confusion_matrix(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        save_path: str = None
    ):
        """
        Plot confusion matrix.
        
        Args:
            predictions: Predicted labels
            labels: True labels
            save_path: Path to save plot
        """
        cm = confusion_matrix(labels, predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Truthful', 'Hallucinated'],
            yticklabels=['Truthful', 'Hallucinated']
        )
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved confusion matrix to {save_path}")
        
        plt.show()
    
    def plot_roc_curve(
        self,
        labels: np.ndarray,
        probabilities: np.ndarray,
        save_path: str = None
    ):
        """
        Plot ROC curve.
        
        Args:
            labels: True labels
            probabilities: Prediction probabilities
            save_path: Path to save plot
        """
        fpr, tpr, _ = roc_curve(labels, probabilities[:, 1])
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                label='Random classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved ROC curve to {save_path}")
        
        plt.show()
    
    def plot_training_history(
        self,
        history: Dict[str, List],
        save_path: str = None
    ):
        """
        Plot training history.
        
        Args:
            history: Training history from trainer
            save_path: Path to save plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss plot
        epochs = range(1, len(history['train_loss']) + 1)
        axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Metrics plot
        axes[1].plot(epochs, history['val_accuracy'], 'g-', label='Accuracy', linewidth=2)
        axes[1].plot(epochs, history['val_f1'], 'm-', label='F1 Score', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Score', fontsize=12)
        axes[1].set_title('Validation Metrics', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved training history to {save_path}")
        
        plt.show()
    
    def generate_report(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        probabilities: np.ndarray = None
    ) -> str:
        """
        Generate text evaluation report.
        
        Args:
            predictions: Predicted labels
            labels: True labels
            probabilities: Prediction probabilities (optional)
        
        Returns:
            Formatted report string
        """
        metrics = self.calculate_metrics(predictions, labels, probabilities)
        
        report = f"""
{'='*60}
                    EVALUATION REPORT
{'='*60}

OVERALL METRICS
{'-'*60}
Accuracy:    {metrics['accuracy']:.4f}
Precision:   {metrics['precision']:.4f}
Recall:      {metrics['recall']:.4f}
F1 Score:    {metrics['f1_score']:.4f}
Specificity: {metrics['specificity']:.4f}
"""
        
        if 'roc_auc' in metrics:
            report += f"ROC-AUC:     {metrics['roc_auc']:.4f}\n"
        
        report += f"""
CONFUSION MATRIX
{'-'*60}
True Negatives:   {metrics['true_negatives']}
False Positives:  {metrics['false_positives']}
False Negatives:  {metrics['false_negatives']}
True Positives:   {metrics['true_positives']}

INTERPRETATION
{'-'*60}
- The model correctly identified {metrics['true_positives']} hallucinations
- The model correctly identified {metrics['true_negatives']} truthful outputs
- The model missed {metrics['false_negatives']} hallucinations (false negatives)
- The model flagged {metrics['false_positives']} truthful outputs as hallucinations (false positives)

{'='*60}
"""
        
        return report


def evaluate_model(
    model,
    test_loader,
    save_dir: str = "results"
) -> Dict:
    """
    Convenience function for complete model evaluation.
    
    Args:
        model: Trained model
        test_loader: Test DataLoader
        save_dir: Directory to save results
    
    Returns:
        Dictionary of metrics and results
    """
    os.makedirs(save_dir, exist_ok=True)
    
    evaluator = ModelEvaluator(model)
    
    print("\n" + "="*50)
    print("STARTING MODEL EVALUATION")
    print("="*50)
    
    # Evaluate dataset
    print("\n1/4: Running inference on test set...")
    results = evaluator.evaluate_dataset(test_loader)
    
    # Calculate metrics
    print("\n2/4: Calculating metrics...")
    metrics = evaluator.calculate_metrics(
        results['predictions'],
        results['labels'],
        results['probabilities']
    )
    
    # Generate report
    print("\n3/4: Generating evaluation report...")
    report = evaluator.generate_report(
        results['predictions'],
        results['labels'],
        results['probabilities']
    )
    print(report)
    
    # Save report
    report_path = os.path.join(save_dir, 'evaluation_report.txt')
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Saved report to {report_path}")
    
    # Plot visualizations
    print("\n4/4: Creating visualizations...")
    
    # Plot confusion matrix
    print("  - Generating confusion matrix...")
    evaluator.plot_confusion_matrix(
        results['predictions'],
        results['labels'],
        save_path=os.path.join(save_dir, 'confusion_matrix.png')
    )
    
    # Plot ROC curve
    print("  - Generating ROC curve...")
    evaluator.plot_roc_curve(
        results['labels'],
        results['probabilities'],
        save_path=os.path.join(save_dir, 'roc_curve.png')
    )
    
    print("\n" + "="*50)
    print("EVALUATION COMPLETE!")
    print("="*50 + "\n")
    
    return {
        'metrics': metrics,
        'results': results
    }
