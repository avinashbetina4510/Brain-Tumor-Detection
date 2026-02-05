"""
Configuration file for Brain Tumor Detection project.
Contains all hyperparameters and settings for training and inference.
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "saved_models"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Data configuration
DATA_CONFIG = {
    "train_dir": DATA_DIR / "train",
    "test_dir": DATA_DIR / "test",
    "val_split": 0.2,
    "image_size": (224, 224),
    "batch_size": 32,
    "num_classes": 4,  # glioma, meningioma, notumor, pituitary
    "class_names": ["glioma", "meningioma", "notumor", "pituitary"],
}

# Data augmentation configuration
AUGMENTATION_CONFIG = {
    "rescale": 1.0 / 255,
    "rotation_range": 20,
    "width_shift_range": 0.2,
    "height_shift_range": 0.2,
    "shear_range": 0.2,
    "zoom_range": 0.2,
    "horizontal_flip": True,
    "fill_mode": "nearest",
}

# Model configurations
MODEL_CONFIG = {
    "inception_v3": {
        "name": "InceptionV3",
        "input_shape": (224, 224, 3),
        "weights": "imagenet",
        "include_top": False,
        "pooling": "avg",
        "trainable_layers": 0,  # Freeze all base layers
    },
    "mobilenet": {
        "name": "MobileNet",
        "input_shape": (224, 224, 3),
        "weights": "imagenet",
        "include_top": False,
        "pooling": "avg",
        "trainable_layers": 0,
    },
    "xception": {
        "name": "Xception",
        "input_shape": (224, 224, 3),
        "weights": "imagenet",
        "include_top": False,
        "pooling": "avg",
        "trainable_layers": 0,
    },
    "efficientnet_b0": {
        "name": "EfficientNetB0",
        "input_shape": (224, 224, 3),
        "weights": "imagenet",
        "include_top": False,
        "pooling": "avg",
        "trainable_layers": 0,
    },
    "vgg16": {
        "name": "VGG16",
        "input_shape": (224, 224, 3),
        "weights": "imagenet",
        "include_top": False,
        "pooling": "avg",
        "trainable_layers": 0,
    },
    "resnet50": {
        "name": "ResNet50",
        "input_shape": (224, 224, 3),
        "weights": "imagenet",
        "include_top": False,
        "pooling": "avg",
        "trainable_layers": 0,
    },
}

# Training configuration
TRAINING_CONFIG = {
    "epochs": 20,
    "learning_rate": 0.001,
    "optimizer": "adam",
    "loss": "categorical_crossentropy",
    "metrics": ["accuracy"],
    "early_stopping_patience": 5,
    "reduce_lr_patience": 3,
    "reduce_lr_factor": 0.5,
    "min_lr": 1e-7,
}

# Detection model configuration (RCNN/YOLO)
DETECTION_CONFIG = {
    "image_size": (300, 300),
    "backbone": "resnet34",
    "num_classes": 2,  # Tumor, NoTumor
    "class_names": ["NoTumor", "Tumor"],
    "learning_rate": 0.002,
    "epochs": 100,
    "batch_size": 16,
    "confidence_threshold": 0.5,
    "nms_threshold": 0.4,
}

# YOLOv5 configuration
YOLO_CONFIG = {
    "model_size": "yolov5s",
    "image_size": 416,
    "batch_size": 16,
    "epochs": 100,
    "confidence_threshold": 0.25,
    "iou_threshold": 0.45,
}

# Inference configuration
INFERENCE_CONFIG = {
    "confidence_threshold": 0.5,
    "use_ensemble": True,
    "ensemble_models": ["inception_v3", "mobilenet"],
    "ensemble_weights": [0.6, 0.4],
}

# Logging configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "log_file": LOGS_DIR / "training.log",
}
