"""
YOLO model for Pokemon object detection
"""
from ultralytics import YOLO
import torch
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import yaml


class PokemonYOLO:
    """YOLO-based Pokemon object detector"""
    
    def __init__(self, 
                 model_size: str = "yolov8n",
                 device: str = "cuda"):
        self.model_size = model_size
        self.device = device
        
        # Initialize YOLO model
        self.model = YOLO(f"{model_size}.pt")
        
    def create_dataset_yaml(self, 
                           data_path: str,
                           classes_file: str,
                           output_path: str = "configs/pokemon_yolo.yaml"):
        """Create YOLO dataset configuration file"""
        
        # Read class names
        with open(classes_file, 'r') as f:
            class_names = [line.strip() for line in f.readlines()]
            
        dataset_config = {
            'path': str(Path(data_path).absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(class_names),
            'names': class_names
        }
        
        # Save configuration
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            yaml.dump(dataset_config, f, default_flow_style=False)
            
        print(f"YOLO dataset config saved to {output_path}")
        return str(output_path)
        
    def train(self, 
              data_config: str,
              epochs: int = 100,
              batch_size: int = 16,
              img_size: int = 640,
              save_dir: str = "models/yolo"):
        """Train YOLO model"""
        
        results = self.model.train(
            data=data_config,
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            device=self.device,
            project=save_dir,
            name="pokemon_detection",
            save=True,
            save_period=10,
            plots=True,
            verbose=True
        )
        
        return results
        
    def validate(self, data_config: str, img_size: int = 640):
        """Validate YOLO model"""
        results = self.model.val(
            data=data_config,
            imgsz=img_size,
            device=self.device,
            plots=True,
            verbose=True
        )
        return results
        
    def predict(self, 
                source,
                conf: float = 0.25,
                iou: float = 0.7,
                img_size: int = 640,
                save: bool = False,
                save_dir: str = "runs/predict"):
        """Make predictions on images/videos"""
        
        results = self.model.predict(
            source=source,
            conf=conf,
            iou=iou,
            imgsz=img_size,
            save=save,
            project=save_dir,
            device=self.device,
            verbose=True
        )
        
        return results
        
    def detect_pokemon(self, 
                      image_path: str,
                      conf_threshold: float = 0.5) -> List[Dict]:
        """Detect Pokemon in a single image and return structured results"""
        
        results = self.model.predict(image_path, conf=conf_threshold, verbose=False)
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for i, box in enumerate(boxes):
                    # Extract box coordinates and confidence
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Get class name if available
                    class_name = self.model.names.get(class_id, f"class_{class_id}")
                    
                    detection = {
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'confidence': float(confidence),
                        'class_id': class_id,
                        'class_name': class_name
                    }
                    detections.append(detection)
                    
        return detections
        
    def export_model(self, 
                    format: str = "onnx",
                    img_size: int = 640):
        """Export model to different formats"""
        
        self.model.export(
            format=format,
            imgsz=img_size,
            device=self.device
        )
        
    def load_model(self, model_path: str):
        """Load trained model"""
        self.model = YOLO(model_path)
        print(f"Model loaded from {model_path}")


class YOLOTrainer:
    """Training pipeline for YOLO"""
    
    def __init__(self, 
                 data_path: str,
                 model_size: str = "yolov8n",
                 device: str = "cuda"):
        self.data_path = Path(data_path)
        self.model = PokemonYOLO(model_size, device)
        
    def prepare_training(self):
        """Prepare data and configuration for training"""
        
        # Check if YOLO format data exists
        yolo_path = self.data_path / "yolo"
        if not yolo_path.exists():
            print("YOLO format data not found. Please run data preparation first.")
            return None
            
        # Create dataset configuration
        classes_file = yolo_path / "classes.txt"
        if not classes_file.exists():
            print("Classes file not found. Please run data preparation first.")
            return None
            
        config_path = self.model.create_dataset_yaml(
            str(yolo_path),
            str(classes_file)
        )
        
        return config_path
        
    def train_model(self, 
                   epochs: int = 100,
                   batch_size: int = 16,
                   img_size: int = 640):
        """Train the YOLO model"""
        
        config_path = self.prepare_training()
        if config_path is None:
            return None
            
        print("Starting YOLO training...")
        results = self.model.train(
            data_config=config_path,
            epochs=epochs,
            batch_size=batch_size,
            img_size=img_size
        )
        
        return results
        
    def evaluate_model(self, model_path: str = None):
        """Evaluate trained model"""
        
        if model_path:
            self.model.load_model(model_path)
            
        config_path = self.prepare_training()
        if config_path is None:
            return None
            
        results = self.model.validate(config_path)
        return results


def visualize_detections(image_path: str, 
                        detections: List[Dict],
                        output_path: str = None):
    """Visualize detection results on image"""
    
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    for detection in detections:
        x1, y1, x2, y2 = detection['bbox']
        confidence = detection['confidence']
        class_name = detection['class_name']
        
        # Draw bounding box
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        
        # Draw label
        label = f"{class_name}: {confidence:.2f}"
        cv2.putText(image, label, (int(x1), int(y1-10)), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    if output_path:
        cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        
    return image


if __name__ == "__main__":
    # Example usage
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create YOLO model
    yolo_model = PokemonYOLO(model_size="yolov8n", device=device)
    
    print("YOLO model ready for training!")
