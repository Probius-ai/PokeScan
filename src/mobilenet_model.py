"""
MobileNet model for Pokemon classification
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import timm
from typing import Dict, Tuple, Optional
import numpy as np
from pathlib import Path


class PokemonMobileNet:
    """MobileNet-based Pokemon classifier"""
    
    def __init__(self, 
                 model_name: str = "mobilenetv3_large_100",
                 num_classes: int = 1000,
                 pretrained: bool = True,
                 device: str = "cuda"):
        self.model_name = model_name
        self.num_classes = num_classes
        self.device = device
        
        # Create model
        self.model = self._create_model(pretrained)
        self.model.to(device)
        
        # Initialize training components
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.CrossEntropyLoss()
        
    def _create_model(self, pretrained: bool = True) -> nn.Module:
        """Create MobileNet model"""
        model = timm.create_model(
            self.model_name,
            pretrained=pretrained,
            num_classes=self.num_classes
        )
        return model
        
    def setup_training(self, 
                      learning_rate: float = 0.001,
                      weight_decay: float = 1e-4,
                      step_size: int = 30,
                      gamma: float = 0.1):
        """Setup optimizer and scheduler"""
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=step_size,
            gamma=gamma
        )
        
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
            
            if batch_idx % 100 == 0:
                print(f'Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.6f}, '
                      f'Acc: {100. * correct / total:.2f}%')
                
        return {
            'loss': total_loss / len(train_loader),
            'accuracy': 100. * correct / total
        }
        
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate model"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
                
        return {
            'loss': total_loss / len(val_loader),
            'accuracy': 100. * correct / total
        }
        
    def predict(self, data_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions"""
        self.model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for data, target in data_loader:
                data = data.to(self.device)
                output = self.model(data)
                pred = output.argmax(dim=1)
                
                predictions.extend(pred.cpu().numpy())
                targets.extend(target.numpy())
                
        return np.array(predictions), np.array(targets)
        
    def save_model(self, path: str, epoch: int, metrics: Dict[str, float]):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'model_config': {
                'model_name': self.model_name,
                'num_classes': self.num_classes
            }
        }
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")
        
    def load_model(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if self.optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
        print(f"Model loaded from {path}")
        return checkpoint.get('metrics', {})


class MobileNetTrainer:
    """Training pipeline for MobileNet"""
    
    def __init__(self, 
                 model: PokemonMobileNet,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 save_dir: str = "models/mobilenet"):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.train_history = []
        self.val_history = []
        
    def train(self, 
              epochs: int = 50,
              save_every: int = 10,
              validate_every: int = 5) -> Dict[str, list]:
        """Full training loop"""
        
        best_val_acc = 0.0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 50)
            
            # Training
            train_metrics = self.model.train_epoch(self.train_loader)
            self.train_history.append(train_metrics)
            
            print(f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Train Acc: {train_metrics['accuracy']:.2f}%")
            
            # Validation
            if (epoch + 1) % validate_every == 0:
                val_metrics = self.model.validate(self.val_loader)
                self.val_history.append(val_metrics)
                
                print(f"Val Loss: {val_metrics['loss']:.4f}, "
                      f"Val Acc: {val_metrics['accuracy']:.2f}%")
                
                # Save best model
                if val_metrics['accuracy'] > best_val_acc:
                    best_val_acc = val_metrics['accuracy']
                    best_path = self.save_dir / "best_model.pth"
                    self.model.save_model(str(best_path), epoch, val_metrics)
                    
            # Save checkpoint
            if (epoch + 1) % save_every == 0:
                checkpoint_path = self.save_dir / f"checkpoint_epoch_{epoch+1}.pth"
                metrics = train_metrics.copy()
                if self.val_history:
                    metrics.update(self.val_history[-1])
                self.model.save_model(str(checkpoint_path), epoch, metrics)
                
            # Update learning rate
            self.model.scheduler.step()
            
        return {
            'train_history': self.train_history,
            'val_history': self.val_history
        }


if __name__ == "__main__":
    # Example usage
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create model
    model = PokemonMobileNet(
        model_name="mobilenetv3_large_100",
        num_classes=1000,
        device=device
    )
    
    # Setup training
    model.setup_training(learning_rate=0.001)
    
    print("MobileNet model ready for training!")
