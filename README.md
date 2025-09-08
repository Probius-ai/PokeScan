"""
PokeScan: Pokemon Object Detection and Classification
===================================================

A computer vision project combining YOLO for object detection 
and MobileNet for classification using the Pokemon dataset.

Features:
- YOLO v8 for pokemon object detection
- MobileNet for pokemon species classification
- PyTorch with CUDA 12.8 support
- Data preprocessing and augmentation
- Training and evaluation pipelines
- Visualization tools

Dataset: https://www.kaggle.com/datasets/noodulz/pokemon-dataset-1000
- 26,539+ images
- 1,000 pokemon species
- 128x128 pixel PNG images
- 80% train, 10% test, 10% validation split
"""

__version__ = "1.0.0"
__author__ = "PokeScan Team"
