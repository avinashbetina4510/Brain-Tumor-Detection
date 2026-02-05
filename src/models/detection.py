"""
Object Detection models for Brain Tumor Detection.
Contains RCNN and YOLO-based detection implementations.
"""

import numpy as np
from typing import List, Optional, Tuple, Dict, Any
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, Conv2D, MaxPooling2D, Flatten, Input,
    BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.applications import ResNet50

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DETECTION_CONFIG, MODELS_DIR


# ============================================================================
# TensorFlow/Keras Detection Models
# ============================================================================

def build_detection_backbone(
    input_shape: Tuple[int, int, int] = None,
    backbone: str = 'resnet50'
) -> Tuple[Model, int]:
    """
    Build detection backbone model.

    Args:
        input_shape: Input image shape
        backbone: Backbone architecture name

    Returns:
        Tuple of (backbone_model, feature_dim)
    """
    input_shape = input_shape or (*DETECTION_CONFIG["image_size"], 3)

    if backbone == 'resnet50':
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
        feature_dim = 2048
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    for layer in base_model.layers:
        layer.trainable = False

    return base_model, feature_dim


def build_detection_head(
    feature_dim: int,
    num_classes: int = None
) -> Tuple[Model, Model]:
    """
    Build detection head for classification and bbox regression.

    Args:
        feature_dim: Feature dimension from backbone
        num_classes: Number of classes

    Returns:
        Tuple of (classification_head, bbox_head)
    """
    num_classes = num_classes or DETECTION_CONFIG["num_classes"]

    # Classification head
    cls_input = Input(shape=(feature_dim,), name='cls_input')
    x = Dense(512, activation='relu')(cls_input)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    cls_output = Dense(num_classes, activation='softmax', name='classification')(x)
    cls_head = Model(inputs=cls_input, outputs=cls_output, name='classification_head')

    # Bounding box regression head
    bbox_input = Input(shape=(feature_dim,), name='bbox_input')
    x = Dense(512, activation='relu')(bbox_input)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    bbox_output = Dense(4, activation='linear', name='bbox')(x)  # xmin, ymin, xmax, ymax
    bbox_head = Model(inputs=bbox_input, outputs=bbox_output, name='bbox_head')

    return cls_head, bbox_head


class TFBrainTumorDetector:
    """
    TensorFlow-based brain tumor detector.
    Combines backbone with detection heads.
    """

    def __init__(
        self,
        num_classes: int = None,
        backbone: str = 'resnet50',
        image_size: Tuple[int, int] = None
    ):
        """
        Initialize detector.

        Args:
            num_classes: Number of classes
            backbone: Backbone architecture
            image_size: Input image size
        """
        self.num_classes = num_classes or DETECTION_CONFIG["num_classes"]
        self.backbone_name = backbone
        self.image_size = image_size or DETECTION_CONFIG["image_size"]
        self.class_names = DETECTION_CONFIG["class_names"]

        self.backbone = None
        self.cls_head = None
        self.bbox_head = None
        self.feature_dim = None

    def build(self) -> None:
        """Build the detection model."""
        input_shape = (*self.image_size, 3)
        self.backbone, self.feature_dim = build_detection_backbone(
            input_shape, self.backbone_name
        )
        self.cls_head, self.bbox_head = build_detection_head(
            self.feature_dim, self.num_classes
        )

    def compile(self, learning_rate: float = None) -> None:
        """Compile the detection heads."""
        learning_rate = learning_rate or DETECTION_CONFIG["learning_rate"]

        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

        self.cls_head.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        self.bbox_head.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae']
        )

    def extract_features(self, images: np.ndarray) -> np.ndarray:
        """Extract features from images using backbone."""
        features = self.backbone.predict(images)
        features = tf.keras.layers.GlobalAveragePooling2D()(features)
        return features.numpy()

    def predict(
        self,
        images: np.ndarray,
        confidence_threshold: float = None
    ) -> List[Dict[str, Any]]:
        """
        Perform detection on images.

        Args:
            images: Input images (batch)
            confidence_threshold: Minimum confidence threshold

        Returns:
            List of detection results per image
        """
        confidence_threshold = confidence_threshold or DETECTION_CONFIG["confidence_threshold"]

        # Extract features
        features = self.extract_features(images)

        # Get predictions
        class_probs = self.cls_head.predict(features)
        bboxes = self.bbox_head.predict(features)

        results = []
        for i in range(len(images)):
            class_idx = np.argmax(class_probs[i])
            confidence = class_probs[i][class_idx]

            if confidence >= confidence_threshold:
                results.append({
                    'class': self.class_names[class_idx],
                    'class_idx': int(class_idx),
                    'confidence': float(confidence),
                    'bbox': bboxes[i].tolist()
                })
            else:
                results.append({
                    'class': 'background',
                    'class_idx': -1,
                    'confidence': float(confidence),
                    'bbox': None
                })

        return results

    def save(self, path: str = None) -> None:
        """Save the detector."""
        path = Path(path or MODELS_DIR / 'detector')
        path.mkdir(parents=True, exist_ok=True)

        self.backbone.save(str(path / 'backbone.h5'))
        self.cls_head.save(str(path / 'cls_head.h5'))
        self.bbox_head.save(str(path / 'bbox_head.h5'))

    def load(self, path: str) -> None:
        """Load a saved detector."""
        path = Path(path)

        self.backbone = tf.keras.models.load_model(str(path / 'backbone.h5'))
        self.cls_head = tf.keras.models.load_model(str(path / 'cls_head.h5'))
        self.bbox_head = tf.keras.models.load_model(str(path / 'bbox_head.h5'))


# ============================================================================
# PyTorch Detection Models
# ============================================================================

if TORCH_AVAILABLE:

    class RCNN(nn.Module):
        """
        Region-based CNN for brain tumor detection.
        Uses ResNet34 backbone with custom classification and bbox heads.

        NOTE: This is a corrected implementation. The original notebook had a bug
        where 'ax' was used instead of 'x' in the forward method.
        """

        def __init__(
            self,
            num_classes: int = None,
            pretrained: bool = True
        ):
            """
            Initialize RCNN model.

            Args:
                num_classes: Number of output classes
                pretrained: Whether to use pretrained backbone
            """
            super(RCNN, self).__init__()

            self.num_classes = num_classes or DETECTION_CONFIG["num_classes"]

            # Load pretrained ResNet34 backbone
            resnet = models.resnet34(pretrained=pretrained)

            # Split backbone into feature extraction stages
            self.features1 = nn.Sequential(
                resnet.conv1,
                resnet.bn1,
                resnet.relu,
                resnet.maxpool,
                resnet.layer1,
                resnet.layer2
            )

            self.features2 = nn.Sequential(
                resnet.layer3,
                resnet.layer4
            )

            # Global average pooling
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

            # Classification head
            self.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, self.num_classes)
            )

            # Bounding box regression head
            self.bbox_regressor = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, 4)  # xmin, ymin, xmax, ymax
            )

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Forward pass through the network.

            Args:
                x: Input tensor of shape (batch, channels, height, width)

            Returns:
                Tuple of (class_logits, bbox_predictions)
            """
            # Feature extraction
            # NOTE: Fixed bug - original code used 'ax' instead of 'x'
            x = self.features1(x)
            x = self.features2(x)

            # Global average pooling
            x = self.avgpool(x)
            x = torch.flatten(x, 1)

            # Classification and bbox regression
            class_logits = self.classifier(x)
            bbox_pred = self.bbox_regressor(x)

            return class_logits, bbox_pred

        def predict(
            self,
            x: torch.Tensor,
            confidence_threshold: float = 0.5
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            Make predictions with confidence filtering.

            Args:
                x: Input tensor
                confidence_threshold: Minimum confidence

            Returns:
                Tuple of (class_indices, confidences, bboxes)
            """
            self.eval()
            with torch.no_grad():
                class_logits, bbox_pred = self.forward(x)

                # Apply softmax to get probabilities
                probs = F.softmax(class_logits, dim=1)
                confidences, class_indices = torch.max(probs, dim=1)

                # Filter by confidence
                mask = confidences >= confidence_threshold
                class_indices = torch.where(mask, class_indices, torch.tensor(-1))

            return class_indices, confidences, bbox_pred


    class ImprovedRCNN(nn.Module):
        """
        Improved RCNN with Feature Pyramid Network (FPN) style connections.
        """

        def __init__(
            self,
            num_classes: int = None,
            backbone: str = 'resnet50',
            pretrained: bool = True
        ):
            """
            Initialize Improved RCNN.

            Args:
                num_classes: Number of output classes
                backbone: Backbone architecture ('resnet34', 'resnet50')
                pretrained: Whether to use pretrained backbone
            """
            super(ImprovedRCNN, self).__init__()

            self.num_classes = num_classes or DETECTION_CONFIG["num_classes"]

            # Select backbone
            if backbone == 'resnet50':
                resnet = models.resnet50(pretrained=pretrained)
                feature_dim = 2048
            else:
                resnet = models.resnet34(pretrained=pretrained)
                feature_dim = 512

            # Backbone stages
            self.conv1 = nn.Sequential(
                resnet.conv1,
                resnet.bn1,
                resnet.relu,
                resnet.maxpool
            )
            self.layer1 = resnet.layer1
            self.layer2 = resnet.layer2
            self.layer3 = resnet.layer3
            self.layer4 = resnet.layer4

            # Global pooling
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

            # Classification head
            self.classifier = nn.Sequential(
                nn.Linear(feature_dim, 1024),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(1024, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(512, self.num_classes)
            )

            # Bounding box regression head
            self.bbox_regressor = nn.Sequential(
                nn.Linear(feature_dim, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(512, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, 4)
            )

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """Forward pass."""
            # Feature extraction through backbone
            x = self.conv1(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)

            # Global pooling and flatten
            x = self.avgpool(x)
            x = torch.flatten(x, 1)

            # Heads
            class_logits = self.classifier(x)
            bbox_pred = self.bbox_regressor(x)

            return class_logits, bbox_pred


    class BrainTumorDetector:
        """
        High-level detector class for brain tumor detection.
        Wraps PyTorch detection models with training and inference utilities.
        """

        def __init__(
            self,
            model_type: str = 'rcnn',
            num_classes: int = None,
            device: str = None
        ):
            """
            Initialize detector.

            Args:
                model_type: Model type ('rcnn', 'improved_rcnn')
                num_classes: Number of classes
                device: Device to use ('cuda', 'cpu', or None for auto)
            """
            self.num_classes = num_classes or DETECTION_CONFIG["num_classes"]
            self.class_names = DETECTION_CONFIG["class_names"]

            # Set device
            if device is None:
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            else:
                self.device = torch.device(device)

            # Build model
            if model_type == 'rcnn':
                self.model = RCNN(num_classes=self.num_classes)
            elif model_type == 'improved_rcnn':
                self.model = ImprovedRCNN(num_classes=self.num_classes)
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            self.model = self.model.to(self.device)

            # Training state
            self.optimizer = None
            self.scheduler = None
            self.history = {'train_loss': [], 'val_loss': [], 'val_accuracy': []}

        def compile(
            self,
            learning_rate: float = None,
            weight_decay: float = 1e-4
        ) -> None:
            """
            Compile the model with optimizer.

            Args:
                learning_rate: Learning rate
                weight_decay: L2 regularization weight
            """
            learning_rate = learning_rate or DETECTION_CONFIG["learning_rate"]

            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )

            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=5,
                verbose=True
            )

        def train_epoch(
            self,
            train_loader,
            cls_criterion,
            bbox_criterion
        ) -> float:
            """
            Train for one epoch.

            Args:
                train_loader: Training data loader
                cls_criterion: Classification loss function
                bbox_criterion: Bounding box loss function

            Returns:
                Average training loss
            """
            self.model.train()
            total_loss = 0.0
            num_batches = 0

            for images, targets in train_loader:
                # Move to device
                images = torch.stack(images).to(self.device)
                labels = torch.cat([t['labels'] for t in targets]).to(self.device)
                bboxes = torch.cat([t['boxes'] for t in targets]).to(self.device)

                # Forward pass
                self.optimizer.zero_grad()
                class_logits, bbox_pred = self.model(images)

                # Calculate losses
                cls_loss = cls_criterion(class_logits, labels)
                bbox_loss = bbox_criterion(bbox_pred, bboxes)
                loss = cls_loss + bbox_loss

                # Backward pass
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            return total_loss / num_batches

        def validate(
            self,
            val_loader,
            cls_criterion,
            bbox_criterion
        ) -> Tuple[float, float]:
            """
            Validate the model.

            Args:
                val_loader: Validation data loader
                cls_criterion: Classification loss function
                bbox_criterion: Bounding box loss function

            Returns:
                Tuple of (validation_loss, accuracy)
            """
            self.model.eval()
            total_loss = 0.0
            correct = 0
            total = 0

            with torch.no_grad():
                for images, targets in val_loader:
                    images = torch.stack(images).to(self.device)
                    labels = torch.cat([t['labels'] for t in targets]).to(self.device)
                    bboxes = torch.cat([t['boxes'] for t in targets]).to(self.device)

                    class_logits, bbox_pred = self.model(images)

                    cls_loss = cls_criterion(class_logits, labels)
                    bbox_loss = bbox_criterion(bbox_pred, bboxes)
                    loss = cls_loss + bbox_loss

                    total_loss += loss.item()

                    _, predicted = torch.max(class_logits, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

            accuracy = correct / total if total > 0 else 0
            avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0

            return avg_loss, accuracy

        def train(
            self,
            train_loader,
            val_loader,
            epochs: int = None,
            save_best: bool = True
        ) -> Dict[str, List[float]]:
            """
            Train the model.

            Args:
                train_loader: Training data loader
                val_loader: Validation data loader
                epochs: Number of epochs
                save_best: Whether to save the best model

            Returns:
                Training history
            """
            epochs = epochs or DETECTION_CONFIG["epochs"]

            cls_criterion = nn.CrossEntropyLoss()
            bbox_criterion = nn.SmoothL1Loss()

            best_val_loss = float('inf')

            for epoch in range(epochs):
                # Train
                train_loss = self.train_epoch(train_loader, cls_criterion, bbox_criterion)

                # Validate
                val_loss, val_accuracy = self.validate(val_loader, cls_criterion, bbox_criterion)

                # Update scheduler
                self.scheduler.step(val_loss)

                # Record history
                self.history['train_loss'].append(train_loss)
                self.history['val_loss'].append(val_loss)
                self.history['val_accuracy'].append(val_accuracy)

                print(f"Epoch {epoch + 1}/{epochs}")
                print(f"  Train Loss: {train_loss:.4f}")
                print(f"  Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")

                # Save best model
                if save_best and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save(str(MODELS_DIR / 'detector_best.pt'))

            return self.history

        def predict(
            self,
            images: torch.Tensor,
            confidence_threshold: float = None
        ) -> List[Dict[str, Any]]:
            """
            Make predictions on images.

            Args:
                images: Input images
                confidence_threshold: Minimum confidence

            Returns:
                List of detection results
            """
            confidence_threshold = confidence_threshold or DETECTION_CONFIG["confidence_threshold"]

            self.model.eval()
            images = images.to(self.device)

            with torch.no_grad():
                class_logits, bbox_pred = self.model(images)
                probs = F.softmax(class_logits, dim=1)
                confidences, class_indices = torch.max(probs, dim=1)

            results = []
            for i in range(len(images)):
                conf = confidences[i].item()
                cls_idx = class_indices[i].item()

                if conf >= confidence_threshold:
                    results.append({
                        'class': self.class_names[cls_idx],
                        'class_idx': cls_idx,
                        'confidence': conf,
                        'bbox': bbox_pred[i].cpu().numpy().tolist()
                    })
                else:
                    results.append({
                        'class': 'background',
                        'class_idx': -1,
                        'confidence': conf,
                        'bbox': None
                    })

            return results

        def save(self, path: str) -> None:
            """Save model checkpoint."""
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
                'history': self.history,
                'num_classes': self.num_classes,
                'class_names': self.class_names
            }, path)

        def load(self, path: str) -> None:
            """Load model checkpoint."""
            checkpoint = torch.load(path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            if self.optimizer and checkpoint['optimizer_state_dict']:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.history = checkpoint.get('history', self.history)

else:
    # Placeholder classes when PyTorch is not available
    class RCNN:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for RCNN. Install with: pip install torch torchvision")

    class BrainTumorDetector:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for BrainTumorDetector. Install with: pip install torch torchvision")
