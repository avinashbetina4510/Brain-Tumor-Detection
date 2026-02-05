"""
Classification models for Brain Tumor Detection.
Contains transfer learning models and ensemble implementations.
"""

import numpy as np
from typing import List, Optional, Tuple, Dict, Any
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, BatchNormalization,
    Input, Concatenate, Average
)
from tensorflow.keras.applications import (
    InceptionV3, MobileNet, Xception, VGG16, ResNet50,
    EfficientNetB0, InceptionResNetV2
)
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import MODEL_CONFIG, TRAINING_CONFIG, DATA_CONFIG, MODELS_DIR


def build_inception_model(
    num_classes: int = None,
    input_shape: Tuple[int, int, int] = None,
    weights: str = 'imagenet',
    trainable_layers: int = 0
) -> Model:
    """
    Build InceptionV3 transfer learning model.

    Args:
        num_classes: Number of output classes
        input_shape: Input image shape
        weights: Pre-trained weights ('imagenet' or None)
        trainable_layers: Number of layers to unfreeze from the top

    Returns:
        Compiled Keras model
    """
    config = MODEL_CONFIG.get('inception_v3', {})
    num_classes = num_classes or DATA_CONFIG["num_classes"]
    input_shape = input_shape or config.get('input_shape', (224, 224, 3))

    # Load base model
    base_model = InceptionV3(
        weights=weights,
        include_top=False,
        input_shape=input_shape
    )

    # Freeze base model layers
    for layer in base_model.layers:
        layer.trainable = False

    # Unfreeze top layers if specified
    if trainable_layers > 0:
        for layer in base_model.layers[-trainable_layers:]:
            layer.trainable = True

    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=outputs, name='InceptionV3_BrainTumor')

    return model


def build_mobilenet_model(
    num_classes: int = None,
    input_shape: Tuple[int, int, int] = None,
    weights: str = 'imagenet',
    trainable_layers: int = 0
) -> Model:
    """
    Build MobileNet transfer learning model.

    Args:
        num_classes: Number of output classes
        input_shape: Input image shape
        weights: Pre-trained weights
        trainable_layers: Number of layers to unfreeze

    Returns:
        Compiled Keras model
    """
    config = MODEL_CONFIG.get('mobilenet', {})
    num_classes = num_classes or DATA_CONFIG["num_classes"]
    input_shape = input_shape or config.get('input_shape', (224, 224, 3))

    base_model = MobileNet(
        weights=weights,
        include_top=False,
        input_shape=input_shape
    )

    for layer in base_model.layers:
        layer.trainable = False

    if trainable_layers > 0:
        for layer in base_model.layers[-trainable_layers:]:
            layer.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.4)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=outputs, name='MobileNet_BrainTumor')

    return model


def build_xception_model(
    num_classes: int = None,
    input_shape: Tuple[int, int, int] = None,
    weights: str = 'imagenet',
    trainable_layers: int = 0
) -> Model:
    """
    Build Xception transfer learning model.

    Args:
        num_classes: Number of output classes
        input_shape: Input image shape
        weights: Pre-trained weights
        trainable_layers: Number of layers to unfreeze

    Returns:
        Compiled Keras model
    """
    config = MODEL_CONFIG.get('xception', {})
    num_classes = num_classes or DATA_CONFIG["num_classes"]
    input_shape = input_shape or config.get('input_shape', (224, 224, 3))

    base_model = Xception(
        weights=weights,
        include_top=False,
        input_shape=input_shape
    )

    for layer in base_model.layers:
        layer.trainable = False

    if trainable_layers > 0:
        for layer in base_model.layers[-trainable_layers:]:
            layer.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=outputs, name='Xception_BrainTumor')

    return model


def build_efficientnet_model(
    num_classes: int = None,
    input_shape: Tuple[int, int, int] = None,
    weights: str = 'imagenet',
    trainable_layers: int = 0
) -> Model:
    """
    Build EfficientNetB0 transfer learning model.

    Args:
        num_classes: Number of output classes
        input_shape: Input image shape
        weights: Pre-trained weights
        trainable_layers: Number of layers to unfreeze

    Returns:
        Compiled Keras model
    """
    config = MODEL_CONFIG.get('efficientnet_b0', {})
    num_classes = num_classes or DATA_CONFIG["num_classes"]
    input_shape = input_shape or config.get('input_shape', (224, 224, 3))

    base_model = EfficientNetB0(
        weights=weights,
        include_top=False,
        input_shape=input_shape
    )

    for layer in base_model.layers:
        layer.trainable = False

    if trainable_layers > 0:
        for layer in base_model.layers[-trainable_layers:]:
            layer.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=outputs, name='EfficientNetB0_BrainTumor')

    return model


def build_vgg16_model(
    num_classes: int = None,
    input_shape: Tuple[int, int, int] = None,
    weights: str = 'imagenet',
    trainable_layers: int = 0
) -> Model:
    """
    Build VGG16 transfer learning model.

    Args:
        num_classes: Number of output classes
        input_shape: Input image shape
        weights: Pre-trained weights
        trainable_layers: Number of layers to unfreeze

    Returns:
        Compiled Keras model
    """
    config = MODEL_CONFIG.get('vgg16', {})
    num_classes = num_classes or DATA_CONFIG["num_classes"]
    input_shape = input_shape or config.get('input_shape', (224, 224, 3))

    base_model = VGG16(
        weights=weights,
        include_top=False,
        input_shape=input_shape
    )

    for layer in base_model.layers:
        layer.trainable = False

    if trainable_layers > 0:
        for layer in base_model.layers[-trainable_layers:]:
            layer.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=outputs, name='VGG16_BrainTumor')

    return model


def build_resnet50_model(
    num_classes: int = None,
    input_shape: Tuple[int, int, int] = None,
    weights: str = 'imagenet',
    trainable_layers: int = 0
) -> Model:
    """
    Build ResNet50 transfer learning model.

    Args:
        num_classes: Number of output classes
        input_shape: Input image shape
        weights: Pre-trained weights
        trainable_layers: Number of layers to unfreeze

    Returns:
        Compiled Keras model
    """
    config = MODEL_CONFIG.get('resnet50', {})
    num_classes = num_classes or DATA_CONFIG["num_classes"]
    input_shape = input_shape or config.get('input_shape', (224, 224, 3))

    base_model = ResNet50(
        weights=weights,
        include_top=False,
        input_shape=input_shape
    )

    for layer in base_model.layers:
        layer.trainable = False

    if trainable_layers > 0:
        for layer in base_model.layers[-trainable_layers:]:
            layer.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=outputs, name='ResNet50_BrainTumor')

    return model


def build_ensemble_model(
    models: List[Model],
    num_classes: int = None,
    freeze_base: bool = True,
    method: str = 'average'
) -> Model:
    """
    Build ensemble model from multiple trained models.

    Args:
        models: List of trained Keras models
        num_classes: Number of output classes
        freeze_base: Whether to freeze base models
        method: Ensemble method ('average' or 'concatenate')

    Returns:
        Ensemble model
    """
    num_classes = num_classes or DATA_CONFIG["num_classes"]

    if freeze_base:
        for model in models:
            for layer in model.layers:
                layer.trainable = False

    # Get input shape from first model
    input_shape = models[0].input_shape[1:]
    ensemble_input = Input(shape=input_shape, name='ensemble_input')

    # Get outputs from all models
    outputs = []
    for i, model in enumerate(models):
        # Create new model with same weights but different name
        model_output = model(ensemble_input)
        outputs.append(model_output)

    if method == 'average':
        # Average ensemble
        merged = Average()(outputs)
        ensemble_output = merged
    else:
        # Concatenate and add dense layers
        merged = Concatenate()(outputs)
        x = Dense(256, activation='relu')(merged)
        x = Dropout(0.3)(x)
        ensemble_output = Dense(num_classes, activation='softmax')(x)

    ensemble_model = Model(
        inputs=ensemble_input,
        outputs=ensemble_output,
        name='Ensemble_BrainTumor'
    )

    return ensemble_model


class BrainTumorClassifier:
    """
    High-level classifier class for brain tumor detection.
    Provides easy-to-use interface for training and inference.
    """

    MODEL_BUILDERS = {
        'inception_v3': build_inception_model,
        'mobilenet': build_mobilenet_model,
        'xception': build_xception_model,
        'efficientnet_b0': build_efficientnet_model,
        'vgg16': build_vgg16_model,
        'resnet50': build_resnet50_model,
    }

    def __init__(
        self,
        model_name: str = 'inception_v3',
        num_classes: int = None,
        weights: str = 'imagenet'
    ):
        """
        Initialize classifier.

        Args:
            model_name: Name of the model architecture
            num_classes: Number of output classes
            weights: Pre-trained weights
        """
        self.model_name = model_name
        self.num_classes = num_classes or DATA_CONFIG["num_classes"]
        self.weights = weights
        self.model = None
        self.history = None
        self.class_names = DATA_CONFIG["class_names"]

    def build(self, trainable_layers: int = 0) -> None:
        """Build the model."""
        if self.model_name not in self.MODEL_BUILDERS:
            raise ValueError(f"Unknown model: {self.model_name}. "
                           f"Available: {list(self.MODEL_BUILDERS.keys())}")

        builder = self.MODEL_BUILDERS[self.model_name]
        self.model = builder(
            num_classes=self.num_classes,
            weights=self.weights,
            trainable_layers=trainable_layers
        )

    def compile(
        self,
        optimizer: str = None,
        learning_rate: float = None,
        loss: str = None,
        metrics: List[str] = None
    ) -> None:
        """
        Compile the model.

        Args:
            optimizer: Optimizer name
            learning_rate: Learning rate
            loss: Loss function
            metrics: List of metrics
        """
        if self.model is None:
            self.build()

        learning_rate = learning_rate or TRAINING_CONFIG["learning_rate"]
        loss = loss or TRAINING_CONFIG["loss"]
        metrics = metrics or TRAINING_CONFIG["metrics"]

        if optimizer == 'sgd':
            opt = SGD(learning_rate=learning_rate, momentum=0.9)
        else:
            opt = Adam(learning_rate=learning_rate)

        self.model.compile(optimizer=opt, loss=loss, metrics=metrics)

    def train(
        self,
        train_generator,
        validation_generator,
        epochs: int = None,
        callbacks: List = None,
        save_best: bool = True
    ) -> Dict[str, List[float]]:
        """
        Train the model.

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Number of training epochs
            callbacks: List of callbacks
            save_best: Whether to save best model

        Returns:
            Training history dictionary
        """
        epochs = epochs or TRAINING_CONFIG["epochs"]

        if callbacks is None:
            callbacks = self._get_default_callbacks(save_best)

        self.history = self.model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=epochs,
            callbacks=callbacks
        )

        return self.history.history

    def _get_default_callbacks(self, save_best: bool) -> List:
        """Get default training callbacks."""
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=TRAINING_CONFIG["early_stopping_patience"],
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=TRAINING_CONFIG["reduce_lr_factor"],
                patience=TRAINING_CONFIG["reduce_lr_patience"],
                min_lr=TRAINING_CONFIG["min_lr"],
                verbose=1
            ),
        ]

        if save_best:
            model_path = MODELS_DIR / f"{self.model_name}_best.h5"
            callbacks.append(
                ModelCheckpoint(
                    str(model_path),
                    monitor='val_accuracy',
                    save_best_only=True,
                    verbose=1
                )
            )

        return callbacks

    def predict(self, images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on images.

        Args:
            images: Input images (batch)

        Returns:
            Tuple of (predicted_labels, prediction_probabilities)
        """
        if self.model is None:
            raise ValueError("Model not built. Call build() first.")

        probabilities = self.model.predict(images)
        predicted_labels = np.argmax(probabilities, axis=1)

        return predicted_labels, probabilities

    def predict_single(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Predict on a single image.

        Args:
            image: Input image

        Returns:
            Tuple of (class_name, confidence)
        """
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)

        labels, probs = self.predict(image)
        class_name = self.class_names[labels[0]]
        confidence = probs[0][labels[0]]

        return class_name, confidence

    def evaluate(self, test_generator) -> Dict[str, float]:
        """
        Evaluate the model.

        Args:
            test_generator: Test data generator

        Returns:
            Dictionary of evaluation metrics
        """
        results = self.model.evaluate(test_generator, return_dict=True)
        return results

    def save(self, path: Optional[str] = None) -> str:
        """
        Save the model.

        Args:
            path: Save path (optional)

        Returns:
            Path where model was saved
        """
        if path is None:
            path = str(MODELS_DIR / f"{self.model_name}.h5")

        self.model.save(path)
        return path

    def load(self, path: str) -> None:
        """
        Load a trained model.

        Args:
            path: Path to saved model
        """
        self.model = load_model(path)

    def summary(self) -> None:
        """Print model summary."""
        if self.model is not None:
            self.model.summary()
        else:
            print("Model not built yet. Call build() first.")


def get_available_models() -> List[str]:
    """
    Get list of available model architectures.

    Returns:
        List of model names
    """
    return list(BrainTumorClassifier.MODEL_BUILDERS.keys())


def load_pretrained_model(model_path: str) -> Model:
    """
    Load a pretrained model from file.

    Args:
        model_path: Path to saved model

    Returns:
        Loaded Keras model
    """
    return load_model(model_path)
