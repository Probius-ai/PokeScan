"""
Utility functions for visualization, metrics, and general helpers
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
import cv2
from PIL import Image


def plot_training_history(history: Dict[str, List], save_path: str = None):
    """Plot training and validation metrics"""
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    train_loss = [h['loss'] for h in history['train_history']]
    val_loss = [h['loss'] for h in history['val_history']]
    
    axes[0].plot(train_loss, label='Train Loss', color='blue')
    axes[0].plot(val_loss, label='Validation Loss', color='red')
    axes[0].set_title('Training and Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot accuracy
    train_acc = [h['accuracy'] for h in history['train_history']]
    val_acc = [h['accuracy'] for h in history['val_history']]
    
    axes[1].plot(train_acc, label='Train Accuracy', color='blue')
    axes[1].plot(val_acc, label='Validation Accuracy', color='red')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
        
    plt.show()


def create_confusion_matrix(y_true: np.ndarray, 
                          y_pred: np.ndarray,
                          class_names: List[str] = None,
                          save_path: str = None,
                          top_k: int = 20):
    """Create and visualize confusion matrix"""
    
    from sklearn.metrics import confusion_matrix
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # If too many classes, show only top_k
    if len(cm) > top_k and class_names:
        # Get most frequent classes
        unique, counts = np.unique(y_true, return_counts=True)
        top_indices = np.argsort(counts)[-top_k:]
        
        # Filter data
        mask = np.isin(y_true, top_indices) & np.isin(y_pred, top_indices)
        y_true_filtered = y_true[mask]
        y_pred_filtered = y_pred[mask]
        
        # Recalculate confusion matrix
        cm = confusion_matrix(y_true_filtered, y_pred_filtered)
        class_names = [class_names[i] for i in top_indices]
    
    # Plot confusion matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names[:len(cm)] if class_names else None,
                yticklabels=class_names[:len(cm)] if class_names else None)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
        
    plt.show()


def calculate_classification_metrics(y_true: np.ndarray, 
                                   y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate detailed classification metrics"""
    
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, 
        f1_score, classification_report
    )
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }
    
    # Print detailed report
    print("Classification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))
    
    return metrics


def visualize_data_distribution(data_path: str, save_path: str = None):
    """Visualize class distribution in dataset"""
    
    data_path = Path(data_path)
    splits = ['train', 'val', 'test']
    
    split_data = {}
    
    for split in splits:
        split_path = data_path / "raw" / split
        if split_path.exists():
            class_counts = {}
            for class_dir in split_path.iterdir():
                if class_dir.is_dir():
                    count = len(list(class_dir.glob("*.png")))
                    class_counts[class_dir.name] = count
            split_data[split] = class_counts
    
    # Plot distribution
    fig, axes = plt.subplots(len(split_data), 1, figsize=(15, 5 * len(split_data)))
    
    if len(split_data) == 1:
        axes = [axes]
    
    for i, (split, class_counts) in enumerate(split_data.items()):
        if class_counts:
            # Show top 20 classes
            sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)[:20]
            classes, counts = zip(*sorted_classes)
            
            axes[i].bar(range(len(classes)), counts)
            axes[i].set_title(f'{split.capitalize()} Set - Class Distribution (Top 20)')
            axes[i].set_xlabel('Pokemon Classes')
            axes[i].set_ylabel('Number of Images')
            axes[i].set_xticks(range(len(classes)))
            axes[i].set_xticklabels(classes, rotation=45, ha='right')
            
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Data distribution plot saved to {save_path}")
        
    plt.show()


def visualize_pokemon_samples(data_path: str, 
                            num_classes: int = 8,
                            samples_per_class: int = 4,
                            save_path: str = None):
    """Visualize sample images from different Pokemon classes"""
    
    data_path = Path(data_path) / "raw" / "train"
    
    # Get random classes
    class_dirs = [d for d in data_path.iterdir() if d.is_dir()]
    selected_classes = np.random.choice(class_dirs, num_classes, replace=False)
    
    fig, axes = plt.subplots(num_classes, samples_per_class, 
                            figsize=(samples_per_class * 3, num_classes * 3))
    
    for i, class_dir in enumerate(selected_classes):
        # Get random images from this class
        image_files = list(class_dir.glob("*.png"))
        selected_images = np.random.choice(image_files, 
                                         min(samples_per_class, len(image_files)), 
                                         replace=False)
        
        for j, img_file in enumerate(selected_images):
            img = Image.open(img_file)
            axes[i, j].imshow(img)
            axes[i, j].set_title(f"{class_dir.name}")
            axes[i, j].axis('off')
            
        # Fill empty subplots
        for j in range(len(selected_images), samples_per_class):
            axes[i, j].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Sample visualization saved to {save_path}")
        
    plt.show()


def create_detection_visualization(image_path: str,
                                 detections: List[Dict],
                                 output_path: str = None,
                                 conf_threshold: float = 0.5):
    """Create detailed visualization of detection results"""
    
    # Load image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Filter detections by confidence
    filtered_detections = [d for d in detections if d['confidence'] >= conf_threshold]
    
    # Draw detections
    for detection in filtered_detections:
        x1, y1, x2, y2 = detection['bbox']
        confidence = detection['confidence']
        class_name = detection['class_name']
        
        # Draw bounding box
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        
        # Draw label with background
        label = f"{class_name}: {confidence:.2f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        
        cv2.rectangle(image, 
                     (int(x1), int(y1 - label_size[1] - 10)),
                     (int(x1 + label_size[0]), int(y1)),
                     (0, 255, 0), -1)
        
        cv2.putText(image, label, (int(x1), int(y1 - 5)), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    # Create figure
    plt.figure(figsize=(12, 8))
    plt.imshow(image)
    plt.title(f"Pokemon Detection Results ({len(filtered_detections)} detections)")
    plt.axis('off')
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        # Also save the raw image
        cv2.imwrite(output_path.replace('.png', '_raw.png'), 
                   cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"Detection visualization saved to {output_path}")
        
    plt.show()
    
    return image


def save_experiment_config(config: Dict, save_path: str):
    """Save experiment configuration"""
    
    with open(save_path, 'w') as f:
        json.dump(config, f, indent=2)
        
    print(f"Experiment config saved to {save_path}")


def load_experiment_config(config_path: str) -> Dict:
    """Load experiment configuration"""
    
    with open(config_path, 'r') as f:
        config = json.load(f)
        
    return config


def setup_directories(base_path: str) -> Dict[str, Path]:
    """Setup project directory structure"""
    
    base_path = Path(base_path)
    
    directories = {
        'data': base_path / 'data',
        'models': base_path / 'models',
        'results': base_path / 'results',
        'visualizations': base_path / 'visualizations',
        'logs': base_path / 'logs'
    }
    
    for name, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {path}")
        
    return directories


if __name__ == "__main__":
    print("Utils module loaded successfully!")
    
    # Example usage
    # setup_directories(".")
    # visualize_data_distribution("data/")
    # visualize_pokemon_samples("data/")
