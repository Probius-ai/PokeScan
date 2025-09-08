# PokeScan Configuration
import torch

# Data paths
DATA_ROOT = "data/"
KAGGLE_DATASET = "noodulz/pokemon-dataset-1000"

# Model configurations
YOLO_CONFIG = {
    "model_size": "yolov8n",  # nano version for faster training
    "epochs": 100,
    "batch_size": 16,
    "img_size": 640,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

MOBILENET_CONFIG = {
    "model_name": "mobilenetv3_large_100",
    "num_classes": 1000,  # 1000 pokemon species
    "epochs": 50,
    "batch_size": 32,
    "img_size": 224,
    "learning_rate": 0.001,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

# Training parameters
TRAIN_CONFIG = {
    "seed": 42,
    "num_workers": 4,
    "pin_memory": True,
    "mixed_precision": True,
    "save_every": 10,
    "validate_every": 5
}

# Data augmentation
AUGMENTATION_CONFIG = {
    "resize": (224, 224),
    "horizontal_flip": 0.5,
    "rotation": 15,
    "brightness": 0.2,
    "contrast": 0.2,
    "saturation": 0.2,
    "hue": 0.1
}
