"""
Data handling utilities for Pokemon dataset
"""
import os
import shutil
import zipfile
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
import kaggle


class PokemonDatasetDownloader:
    """Download and prepare Pokemon dataset from Kaggle"""
    
    def __init__(self, data_root: str = "data/"):
        self.data_root = Path(data_root)
        self.data_root.mkdir(exist_ok=True)
        
    def download_dataset(self, dataset_name: str = "noodulz/pokemon-dataset-1000"):
        """Download Pokemon dataset from Kaggle"""
        print(f"Downloading {dataset_name}...")
        
        # Create raw data directory
        raw_data_path = self.data_root / "raw"
        raw_data_path.mkdir(exist_ok=True)
        
        try:
            # Download dataset
            kaggle.api.dataset_download_files(
                dataset_name, 
                path=str(raw_data_path), 
                unzip=True
            )
            print(f"Dataset downloaded to {raw_data_path}")
            
            # Check if extraction created a subdirectory
            extracted_dirs = [d for d in raw_data_path.iterdir() if d.is_dir()]
            if len(extracted_dirs) == 1:
                # Move contents up one level
                extracted_dir = extracted_dirs[0]
                for item in extracted_dir.iterdir():
                    shutil.move(str(item), str(raw_data_path))
                extracted_dir.rmdir()
                
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Please ensure you have Kaggle API configured:")
            print("1. Install kaggle: pip install kaggle")
            print("2. Get API key from https://www.kaggle.com/account")
            print("3. Place kaggle.json in ~/.kaggle/")
            
    def prepare_yolo_format(self):
        """Convert Pokemon dataset to YOLO format for object detection"""
        raw_path = self.data_root / "raw"
        yolo_path = self.data_root / "yolo"
        yolo_path.mkdir(exist_ok=True)
        
        # Create YOLO directory structure
        for split in ["train", "val", "test"]:
            (yolo_path / split / "images").mkdir(parents=True, exist_ok=True)
            (yolo_path / split / "labels").mkdir(parents=True, exist_ok=True)
            
        print("Converting to YOLO format...")
        
        # Process each split
        for split in ["train", "val", "test"]:
            split_path = raw_path / split
            if not split_path.exists():
                continue
                
            for class_dir in split_path.iterdir():
                if not class_dir.is_dir():
                    continue
                    
                class_name = class_dir.name
                class_id = self._get_class_id(class_name)
                
                for img_file in class_dir.glob("*.png"):
                    # Copy image
                    dst_img = yolo_path / split / "images" / img_file.name
                    shutil.copy2(img_file, dst_img)
                    
                    # Create label file (assuming full image is the object)
                    label_file = yolo_path / split / "labels" / f"{img_file.stem}.txt"
                    with open(label_file, 'w') as f:
                        # Format: class_id center_x center_y width height (normalized)
                        f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")
                        
        # Create classes.txt
        self._create_classes_file(yolo_path)
        print(f"YOLO format data created in {yolo_path}")
        
    def _get_class_id(self, class_name: str) -> int:
        """Get class ID for a Pokemon class name"""
        # This would need to be implemented based on the actual class names
        # For now, return a hash-based ID
        return hash(class_name) % 1000
        
    def _create_classes_file(self, yolo_path: Path):
        """Create classes.txt file for YOLO"""
        classes_file = yolo_path / "classes.txt"
        
        # Get all class names from train directory
        train_path = self.data_root / "raw" / "train"
        if train_path.exists():
            class_names = sorted([d.name for d in train_path.iterdir() if d.is_dir()])
            with open(classes_file, 'w') as f:
                for class_name in class_names:
                    f.write(f"{class_name}\n")


class PokemonClassificationDataset(Dataset):
    """PyTorch Dataset for Pokemon classification"""
    
    def __init__(self, data_path: str, split: str = "train", transform=None):
        self.data_path = Path(data_path)
        self.split = split
        self.transform = transform
        
        # Load image paths and labels
        self.samples = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        
        self._load_samples()
        
    def _load_samples(self):
        """Load image paths and create class mappings"""
        split_path = self.data_path / "raw" / self.split
        
        if not split_path.exists():
            raise ValueError(f"Split path {split_path} does not exist")
            
        class_names = sorted([d.name for d in split_path.iterdir() if d.is_dir()])
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        
        for class_name in class_names:
            class_path = split_path / class_name
            class_idx = self.class_to_idx[class_name]
            
            for img_path in class_path.glob("*.png"):
                self.samples.append((str(img_path), class_idx))
                
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label


def get_classification_transforms(img_size: int = 224, is_training: bool = True):
    """Get transforms for classification"""
    if is_training:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


def create_classification_dataloaders(
    data_path: str,
    batch_size: int = 32,
    img_size: int = 224,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test dataloaders"""
    
    # Create datasets
    train_dataset = PokemonClassificationDataset(
        data_path, 
        "train", 
        transform=get_classification_transforms(img_size, True)
    )
    
    val_dataset = PokemonClassificationDataset(
        data_path, 
        "val", 
        transform=get_classification_transforms(img_size, False)
    )
    
    test_dataset = PokemonClassificationDataset(
        data_path, 
        "test", 
        transform=get_classification_transforms(img_size, False)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, train_dataset.class_to_idx


if __name__ == "__main__":
    # Example usage
    downloader = PokemonDatasetDownloader()
    
    # Download dataset (requires Kaggle API setup)
    # downloader.download_dataset()
    
    # Prepare YOLO format
    # downloader.prepare_yolo_format()
    
    print("Data utilities ready!")
