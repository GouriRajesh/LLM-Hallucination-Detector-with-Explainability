"""
Training Module for Hallucination Detection
Handles training loop, evaluation, and model checkpointing
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import numpy as np
from tqdm import tqdm
import os
from typing import Dict, List
import json


class HallucinationTrainer:
    """
    Trainer for hallucination detection models.
    
    Handles:
    - Training loop with progress bars
    - Validation after each epoch
    - Learning rate scheduling
    - Model checkpointing
    - Metrics tracking
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        learning_rate: float = 2e-5,
        num_epochs: int = 3,
        warmup_steps: int = 0,
        device: str = None,
        save_dir: str = "models",
        class_weights: torch.Tensor = None,
        patience: int = 3
    ):
        """
        Initialize trainer.

        Args:
            model: HallucinationDetector model
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            learning_rate: Learning rate for optimizer
            num_epochs: Number of training epochs
            warmup_steps: Warmup steps for learning rate scheduler
            device: Device to train on (cuda/cpu)
            save_dir: Directory to save model checkpoints
            class_weights: Optional tensor of class weights for handling imbalance
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        self.save_dir = save_dir
        self.patience = patience
        
        # Setup device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        print(f"Using device: {self.device}")

        # Setup loss criterion with optional class weights
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(self.device))
            print(f"\nUsing weighted loss for class imbalance:")
            print(f"  Class 0 (Truthful) weight: {class_weights[0]:.4f}")
            print(f"  Class 1 (Hallucinated) weight: {class_weights[1]:.4f}")
        else:
            self.criterion = nn.CrossEntropyLoss()
            print("Using standard CrossEntropyLoss (no class weights)")
        
        # Setup optimizer
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        
        # Setup learning rate scheduler
        total_steps = len(train_loader) * num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_f1': []
        }
        
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch with detailed iteration-level tracking.
        
        Args:
            epoch: Current epoch number
        
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0
        
        # Track metrics per iteration
        iteration_losses = []
        iteration_accuracies = []
        
        progress_bar = tqdm(
            enumerate(self.train_loader), 
            total=len(self.train_loader),
            desc=f"Epoch {epoch + 1}/{self.num_epochs} [Train]"
        )
        
        for iteration, batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(input_ids, attention_mask, labels)
            loss = outputs['loss']
            
            # Calculate batch accuracy
            predictions = torch.argmax(outputs['probabilities'], dim=-1)
            correct = (predictions == labels).sum().item()
            batch_size = labels.size(0)
            batch_accuracy = correct / batch_size
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Clip gradients to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            correct_predictions += correct
            total_predictions += batch_size
            
            # Track per iteration
            iteration_losses.append(loss.item())
            iteration_accuracies.append(batch_accuracy)
            
            # Calculate running averages
            avg_loss = total_loss / (iteration + 1)
            avg_accuracy = correct_predictions / total_predictions
            
            # Update progress bar with detailed metrics
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{avg_loss:.4f}",
                'acc': f"{batch_accuracy:.3f}",
                'avg_acc': f"{avg_accuracy:.3f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
            })
        
        # Calculate final epoch metrics
        epoch_metrics = {
            'loss': total_loss / len(self.train_loader),
            'accuracy': correct_predictions / total_predictions,
            'iteration_losses': iteration_losses,
            'iteration_accuracies': iteration_accuracies
        }
        
        return epoch_metrics
    
    def evaluate(self, data_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate model on a dataset.
        
        Args:
            data_loader: DataLoader to evaluate on
        
        Returns:
            Dictionary of metrics
        """
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask, labels)
                
                total_loss += outputs['loss'].item()
                
                # Get predictions
                probabilities = outputs['probabilities']
                predictions = torch.argmax(probabilities, dim=-1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(data_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='binary'
        )
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        metrics = {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm.tolist()
        }
        
        return metrics
    
    def train(self) -> Dict[str, List]:
        """
        Full training loop with early stopping.
        
        Returns:
            Training history
        """
        print(f"\n{'='*50}")
        print(f"Starting training for {self.num_epochs} epochs")
        if self.patience:
            print(f"Early stopping patience: {self.patience} epochs")
        print(f"{'='*50}\n")
        
        best_val_f1 = 0
        patience_counter = 0
        best_epoch = 0
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            print("-" * 50)
            
            # Train
            train_metrics = self.train_epoch(epoch)
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_accuracy'] = self.history.get('train_accuracy', [])
            self.history['train_accuracy'].append(train_metrics['accuracy'])
            
            # Validate
            val_metrics = self.evaluate(self.val_loader)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_accuracy'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1'])
            
            # Print metrics
            print(f"\nTrain Loss: {train_metrics['loss']:.4f}")
            print(f"Train Accuracy: {train_metrics['accuracy']:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}")
            print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"Val Precision: {val_metrics['precision']:.4f}")
            print(f"Val Recall: {val_metrics['recall']:.4f}")
            print(f"Val F1: {val_metrics['f1']:.4f}")
            
            # EARLY STOPPING BLOCK
            # Check for improvement
            if val_metrics['f1'] > best_val_f1:
                best_val_f1 = val_metrics['f1']
                best_epoch = epoch + 1
                patience_counter = 0
                self.save_checkpoint('best_model.pt', epoch, val_metrics)
                print(f"✓ Saved new best model (F1: {best_val_f1:.4f})")
            else:
                patience_counter += 1
                print(f"⚠ No improvement. Patience: {patience_counter}/{self.patience}")
                
                # Early stopping check
                if self.patience and patience_counter >= self.patience:
                    print(f"\n{'='*50}")
                    print(f"Early stopping triggered at epoch {epoch + 1}")
                    print(f"Best model was at epoch {best_epoch} with F1: {best_val_f1:.4f}")
                    print(f"{'='*50}\n")
                    break
        
        print(f"\n{'='*50}")
        print(f"Training complete! Best val F1: {best_val_f1:.4f} (Epoch {best_epoch})")
        print(f"{'='*50}\n")
        
        return self.history
    
    def save_checkpoint(
        self,
        filename: str,
        epoch: int,
        metrics: Dict[str, float]
    ):
        """
        Save model checkpoint.
        
        Args:
            filename: Name of checkpoint file
            epoch: Current epoch
            metrics: Validation metrics
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'history': self.history
        }
        
        path = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, path)
        
        # Also save metrics separately
        metrics_path = os.path.join(self.save_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
    
    def load_checkpoint(self, filename: str):
        """
        Load model checkpoint.
        
        Args:
            filename: Name of checkpoint file
        """
        path = os.path.join(self.save_dir, filename)
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        print(f"  Metrics: {checkpoint['metrics']}")


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 3,
    learning_rate: float = 2e-5,
    save_dir: str = "models",
    class_weights: torch.Tensor = None,
    patience: int = 3
) -> Dict[str, List]:
    """
    Convenience function to train a model.
    
    Args:
        model: Model to train
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        num_epochs: Number of epochs
        learning_rate: Learning rate
        save_dir: Directory to save checkpoints
        class_weights: Optional tensor of class weights for handling imbalance
    
    Returns:
        Training history
    """
    trainer = HallucinationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        save_dir=save_dir,
        class_weights=class_weights,
        patience=patience
    )
    
    history = trainer.train()
    return history
