"""
Training pipeline for both YOLO and MobileNet models
"""
import os
import sys
from pathlib import Path
import argparse
import yaml
import torch
from torch.utils.data import DataLoader

# Add src to path
sys.path.append(str(Path(__file__).parent))

from data_utils import (
    PokemonDatasetDownloader, 
    create_classification_dataloaders
)
from mobilenet_model import PokemonMobileNet, MobileNetTrainer
from yolo_model import PokemonYOLO, YOLOTrainer
from configs.config import YOLO_CONFIG, MOBILENET_CONFIG, TRAIN_CONFIG


class PokeScanTrainer:
    """Main training pipeline for PokeScan project"""
    
    def __init__(self, data_root: str = "data/", models_root: str = "models/"):
        self.data_root = Path(data_root)
        self.models_root = Path(models_root)
        
        # Create directories
        self.data_root.mkdir(exist_ok=True)
        self.models_root.mkdir(exist_ok=True)
        
        # Initialize components
        self.downloader = PokemonDatasetDownloader(str(self.data_root))
        
    def setup_data(self, download: bool = False, prepare_yolo: bool = True):
        """Setup data for training"""
        
        if download:
            print("Downloading Pokemon dataset...")
            self.downloader.download_dataset()
            
        if prepare_yolo:
            print("Preparing YOLO format data...")
            self.downloader.prepare_yolo_format()
            
        print("Data setup complete!")
        
    def train_classification(self, config: dict = None):
        """Train MobileNet for classification"""
        
        if config is None:
            config = MOBILENET_CONFIG
            
        print("Setting up classification training...")
        
        # Create dataloaders
        train_loader, val_loader, test_loader, class_to_idx = create_classification_dataloaders(
            str(self.data_root),
            batch_size=config['batch_size'],
            img_size=config['img_size'],
            num_workers=TRAIN_CONFIG['num_workers']
        )
        
        # Create model
        model = PokemonMobileNet(
            model_name=config['model_name'],
            num_classes=config['num_classes'],
            device=config['device']
        )
        
        # Setup training
        model.setup_training(learning_rate=config['learning_rate'])
        
        # Create trainer
        save_dir = self.models_root / "mobilenet"
        trainer = MobileNetTrainer(model, train_loader, val_loader, str(save_dir))
        
        # Train model
        print("Starting classification training...")
        history = trainer.train(
            epochs=config['epochs'],
            save_every=TRAIN_CONFIG['save_every'],
            validate_every=TRAIN_CONFIG['validate_every']
        )
        
        # Save class mapping
        class_mapping_path = save_dir / "class_mapping.yaml"
        with open(class_mapping_path, 'w') as f:
            yaml.dump({
                'class_to_idx': class_to_idx,
                'idx_to_class': {v: k for k, v in class_to_idx.items()}
            }, f)
            
        print(f"Classification training complete! Models saved to {save_dir}")
        return history
        
    def train_detection(self, config: dict = None):
        """Train YOLO for object detection"""
        
        if config is None:
            config = YOLO_CONFIG
            
        print("Setting up detection training...")
        
        # Create trainer
        trainer = YOLOTrainer(
            str(self.data_root),
            model_size=config['model_size'],
            device=config['device']
        )
        
        # Train model
        print("Starting detection training...")
        results = trainer.train_model(
            epochs=config['epochs'],
            batch_size=config['batch_size'],
            img_size=config['img_size']
        )
        
        print("Detection training complete!")
        return results
        
    def evaluate_models(self):
        """Evaluate both trained models"""
        
        print("Evaluating models...")
        
        # Evaluate classification model
        classification_dir = self.models_root / "mobilenet"
        if (classification_dir / "best_model.pth").exists():
            print("Evaluating classification model...")
            
            # Load test data
            _, _, test_loader, _ = create_classification_dataloaders(
                str(self.data_root),
                batch_size=MOBILENET_CONFIG['batch_size']
            )
            
            # Load model
            model = PokemonMobileNet(device=MOBILENET_CONFIG['device'])
            model.load_model(str(classification_dir / "best_model.pth"))
            
            # Evaluate
            test_metrics = model.validate(test_loader)
            print(f"Classification Test Accuracy: {test_metrics['accuracy']:.2f}%")
            
        # Evaluate detection model
        detection_dir = self.models_root / "yolo" / "pokemon_detection"
        if detection_dir.exists():
            print("Evaluating detection model...")
            
            trainer = YOLOTrainer(str(self.data_root))
            results = trainer.evaluate_model()
            
        print("Evaluation complete!")


def main():
    parser = argparse.ArgumentParser(description='PokeScan Training Pipeline')
    parser.add_argument('--mode', choices=['data', 'classification', 'detection', 'all', 'evaluate'], 
                       default='all', help='Training mode')
    parser.add_argument('--download', action='store_true', help='Download dataset')
    parser.add_argument('--data-root', default='data/', help='Data root directory')
    parser.add_argument('--models-root', default='models/', help='Models root directory')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = PokeScanTrainer(args.data_root, args.models_root)
    
    if args.mode in ['data', 'all']:
        trainer.setup_data(download=args.download)
        
    if args.mode in ['classification', 'all']:
        trainer.train_classification()
        
    if args.mode in ['detection', 'all']:
        trainer.train_detection()
        
    if args.mode == 'evaluate':
        trainer.evaluate_models()


if __name__ == "__main__":
    # Check if CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if device == "cpu":
        print("WARNING: CUDA not available. Training will be slow on CPU.")
        print("Make sure you have PyTorch with CUDA support installed.")
        
    main()
