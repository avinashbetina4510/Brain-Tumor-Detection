"""
Data loading and preprocessing utilities for Brain Tumor Detection.
Provides functions for loading and augmenting image data for both
classification and detection tasks.
"""

import os
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Any
import xml.etree.ElementTree as ET

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.utils import to_categorical

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA_CONFIG, AUGMENTATION_CONFIG, DETECTION_CONFIG


def create_data_generators(
    train_dir: Optional[Path] = None,
    test_dir: Optional[Path] = None,
    image_size: Tuple[int, int] = None,
    batch_size: int = None,
    validation_split: float = None,
    augment: bool = True
) -> Tuple[Any, Any, Any]:
    """
    Create data generators for training and validation.

    Args:
        train_dir: Path to training data directory
        test_dir: Path to test data directory
        image_size: Target image size (height, width)
        batch_size: Batch size for training
        validation_split: Fraction of data to use for validation
        augment: Whether to apply data augmentation

    Returns:
        Tuple of (train_generator, validation_generator, test_generator)
    """
    train_dir = train_dir or DATA_CONFIG["train_dir"]
    test_dir = test_dir or DATA_CONFIG["test_dir"]
    image_size = image_size or DATA_CONFIG["image_size"]
    batch_size = batch_size or DATA_CONFIG["batch_size"]
    validation_split = validation_split or DATA_CONFIG["val_split"]

    # Training data generator with augmentation
    if augment:
        train_datagen = ImageDataGenerator(
            rescale=AUGMENTATION_CONFIG["rescale"],
            rotation_range=AUGMENTATION_CONFIG["rotation_range"],
            width_shift_range=AUGMENTATION_CONFIG["width_shift_range"],
            height_shift_range=AUGMENTATION_CONFIG["height_shift_range"],
            shear_range=AUGMENTATION_CONFIG["shear_range"],
            zoom_range=AUGMENTATION_CONFIG["zoom_range"],
            horizontal_flip=AUGMENTATION_CONFIG["horizontal_flip"],
            fill_mode=AUGMENTATION_CONFIG["fill_mode"],
            validation_split=validation_split
        )
    else:
        train_datagen = ImageDataGenerator(
            rescale=AUGMENTATION_CONFIG["rescale"],
            validation_split=validation_split
        )

    # Test data generator (no augmentation)
    test_datagen = ImageDataGenerator(rescale=AUGMENTATION_CONFIG["rescale"])

    train_generator = None
    validation_generator = None
    test_generator = None

    # Create training generator
    if Path(train_dir).exists():
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=image_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )

        validation_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=image_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )

    # Create test generator
    if Path(test_dir).exists():
        test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=image_size,
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )

    return train_generator, validation_generator, test_generator


def load_single_image(
    image_path: str,
    target_size: Tuple[int, int] = None
) -> np.ndarray:
    """
    Load and preprocess a single image for inference.

    Args:
        image_path: Path to the image file
        target_size: Target size for resizing

    Returns:
        Preprocessed image array ready for model input
    """
    target_size = target_size or DATA_CONFIG["image_size"]

    img = load_img(image_path, target_size=target_size)
    img_array = img_to_array(img)
    img_array = img_array / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    return img_array


def preprocess_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = None
) -> np.ndarray:
    """
    Preprocess an image array for model input.

    Args:
        image: Input image array
        target_size: Target size for resizing

    Returns:
        Preprocessed image array
    """
    target_size = target_size or DATA_CONFIG["image_size"]

    # Resize if needed
    if image.shape[:2] != target_size:
        image = tf.image.resize(image, target_size).numpy()

    # Normalize to [0, 1]
    if image.max() > 1.0:
        image = image / 255.0

    # Add batch dimension if needed
    if len(image.shape) == 3:
        image = np.expand_dims(image, axis=0)

    return image


def parse_xml_annotation(xml_path: str) -> Dict[str, Any]:
    """
    Parse XML annotation file for object detection.

    Args:
        xml_path: Path to XML annotation file

    Returns:
        Dictionary containing image info and bounding boxes
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Get image info
    filename = root.find('filename').text
    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)

    # Get bounding boxes
    boxes = []
    labels = []

    for obj in root.findall('object'):
        label = obj.find('name').text
        bbox = obj.find('bndbox')

        xmin = int(bbox.find('xmin').text)
        ymin = int(bbox.find('ymin').text)
        xmax = int(bbox.find('xmax').text)
        ymax = int(bbox.find('ymax').text)

        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(label)

    return {
        'filename': filename,
        'width': width,
        'height': height,
        'boxes': boxes,
        'labels': labels
    }


class DetectionDataset:
    """
    Dataset class for object detection tasks.
    Supports both TensorFlow and PyTorch backends.
    """

    def __init__(
        self,
        images_dir: str,
        annotations_dir: str,
        image_size: Tuple[int, int] = None,
        class_names: List[str] = None,
        transform: bool = True
    ):
        """
        Initialize detection dataset.

        Args:
            images_dir: Directory containing images
            annotations_dir: Directory containing XML annotations
            image_size: Target image size
            class_names: List of class names
            transform: Whether to apply transformations
        """
        self.images_dir = Path(images_dir)
        self.annotations_dir = Path(annotations_dir)
        self.image_size = image_size or DETECTION_CONFIG["image_size"]
        self.class_names = class_names or DETECTION_CONFIG["class_names"]
        self.transform = transform

        # Build class to index mapping
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        # Get list of annotation files
        self.annotations = list(self.annotations_dir.glob("*.xml"))

        # Parse all annotations
        self.data = []
        for ann_path in self.annotations:
            ann_data = parse_xml_annotation(str(ann_path))
            image_path = self.images_dir / ann_data['filename']
            if image_path.exists():
                ann_data['image_path'] = str(image_path)
                self.data.append(ann_data)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Get an item from the dataset.

        Args:
            idx: Index of the item

        Returns:
            Tuple of (image, target) where target contains boxes and labels
        """
        item = self.data[idx]

        # Load image
        image = load_img(item['image_path'], target_size=self.image_size)
        image = img_to_array(image)

        # Scale bounding boxes to new image size
        scale_x = self.image_size[1] / item['width']
        scale_y = self.image_size[0] / item['height']

        boxes = []
        for box in item['boxes']:
            scaled_box = [
                box[0] * scale_x,
                box[1] * scale_y,
                box[2] * scale_x,
                box[3] * scale_y
            ]
            boxes.append(scaled_box)

        # Convert labels to indices
        labels = [self.class_to_idx.get(label, 0) for label in item['labels']]

        # Apply transformations
        if self.transform:
            image = image / 255.0

        target = {
            'boxes': np.array(boxes, dtype=np.float32),
            'labels': np.array(labels, dtype=np.int64)
        }

        return image, target

    def get_tf_dataset(self, batch_size: int = None) -> tf.data.Dataset:
        """
        Create a TensorFlow dataset from this detection dataset.

        Args:
            batch_size: Batch size

        Returns:
            TensorFlow Dataset
        """
        batch_size = batch_size or DETECTION_CONFIG["batch_size"]

        def generator():
            for idx in range(len(self)):
                yield self[idx]

        dataset = tf.data.Dataset.from_generator(
            generator,
            output_signature=(
                tf.TensorSpec(shape=(*self.image_size, 3), dtype=tf.float32),
                {
                    'boxes': tf.TensorSpec(shape=(None, 4), dtype=tf.float32),
                    'labels': tf.TensorSpec(shape=(None,), dtype=tf.int64)
                }
            )
        )

        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset


if TORCH_AVAILABLE:
    class TorchDetectionDataset(Dataset):
        """
        PyTorch Dataset class for object detection.
        """

        def __init__(
            self,
            images_dir: str,
            annotations_dir: str,
            image_size: Tuple[int, int] = None,
            class_names: List[str] = None,
            transform: Optional[Any] = None
        ):
            """
            Initialize PyTorch detection dataset.

            Args:
                images_dir: Directory containing images
                annotations_dir: Directory containing XML annotations
                image_size: Target image size
                class_names: List of class names
                transform: Optional torchvision transforms
            """
            self.images_dir = Path(images_dir)
            self.annotations_dir = Path(annotations_dir)
            self.image_size = image_size or DETECTION_CONFIG["image_size"]
            self.class_names = class_names or DETECTION_CONFIG["class_names"]

            # Build class to index mapping
            self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

            # Default transforms
            if transform is None:
                self.transform = transforms.Compose([
                    transforms.Resize(self.image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    )
                ])
            else:
                self.transform = transform

            # Get list of annotation files
            self.annotations = list(self.annotations_dir.glob("*.xml"))

            # Parse all annotations
            self.data = []
            for ann_path in self.annotations:
                ann_data = parse_xml_annotation(str(ann_path))
                image_path = self.images_dir / ann_data['filename']
                if image_path.exists():
                    ann_data['image_path'] = str(image_path)
                    self.data.append(ann_data)

        def __len__(self) -> int:
            return len(self.data)

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            """
            Get an item from the dataset.

            Args:
                idx: Index of the item

            Returns:
                Tuple of (image_tensor, target_dict)
            """
            item = self.data[idx]

            # Load image
            image = Image.open(item['image_path']).convert('RGB')
            orig_width, orig_height = image.size

            # Apply transforms
            image = self.transform(image)

            # Scale bounding boxes
            scale_x = self.image_size[1] / orig_width
            scale_y = self.image_size[0] / orig_height

            boxes = []
            for box in item['boxes']:
                scaled_box = [
                    box[0] * scale_x,
                    box[1] * scale_y,
                    box[2] * scale_x,
                    box[3] * scale_y
                ]
                boxes.append(scaled_box)

            # Convert labels to indices
            labels = [self.class_to_idx.get(label, 0) for label in item['labels']]

            target = {
                'boxes': torch.tensor(boxes, dtype=torch.float32),
                'labels': torch.tensor(labels, dtype=torch.int64)
            }

            return image, target


def create_detection_dataloaders(
    images_dir: str,
    annotations_dir: str,
    batch_size: int = None,
    train_split: float = 0.7,
    use_pytorch: bool = False
) -> Tuple[Any, Any]:
    """
    Create data loaders for detection training.

    Args:
        images_dir: Directory containing images
        annotations_dir: Directory containing annotations
        batch_size: Batch size
        train_split: Fraction of data for training
        use_pytorch: Whether to use PyTorch (otherwise TensorFlow)

    Returns:
        Tuple of (train_loader, val_loader)
    """
    batch_size = batch_size or DETECTION_CONFIG["batch_size"]

    if use_pytorch and TORCH_AVAILABLE:
        dataset = TorchDetectionDataset(images_dir, annotations_dir)

        # Split dataset
        train_size = int(train_split * len(dataset))
        val_size = len(dataset) - train_size

        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda x: tuple(zip(*x))
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda x: tuple(zip(*x))
        )

        return train_loader, val_loader
    else:
        dataset = DetectionDataset(images_dir, annotations_dir)

        # Split dataset
        train_size = int(train_split * len(dataset))

        train_data = dataset.data[:train_size]
        val_data = dataset.data[train_size:]

        # Create separate datasets
        train_dataset = DetectionDataset(images_dir, annotations_dir)
        train_dataset.data = train_data

        val_dataset = DetectionDataset(images_dir, annotations_dir)
        val_dataset.data = val_data

        return train_dataset.get_tf_dataset(batch_size), val_dataset.get_tf_dataset(batch_size)
