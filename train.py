#!/usr/bin/env python3
"""
Training script for Brain Tumor Detection models.
Supports both classification and detection training.

Usage:
    # Train classification model
    python train.py --task classification --model inception_v3 --epochs 20

    # Train detection model
    python train.py --task detection --epochs 100

    # Train all classification models
    python train.py --task classification --model all --epochs 20

    # Train with custom data directory
    python train.py --task classification --data-dir /path/to/data
"""

import os
import sys
import argparse
import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import tensorflow as tf

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

from config import (
    DATA_CONFIG, TRAINING_CONFIG, DETECTION_CONFIG,
    MODELS_DIR, LOGS_DIR, DATA_DIR
)
from utils.data_loader import create_data_generators, create_detection_dataloaders
from utils.visualization import plot_training_history, plot_confusion_matrix
from utils.metrics import calculate_metrics, generate_classification_report, calculate_confusion_matrix
from models.classification import (
    BrainTumorClassifier, get_available_models, build_ensemble_model
)


def setup_logging(log_file: str = None) -> logging.Logger:
    """Setup logging configuration."""
    log_file = log_file or str(LOGS_DIR / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    return logging.getLogger(__name__)


def train_classification_model(
    model_name: str,
    train_dir: Path,
    test_dir: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    save_dir: Path,
    logger: logging.Logger
) -> dict:
    """
    Train a single classification model.

    Args:
        model_name: Name of the model to train
        train_dir: Training data directory
        test_dir: Test data directory
        epochs: Number of epochs
        batch_size: Batch size
        learning_rate: Learning rate
        save_dir: Directory to save models
        logger: Logger instance

    Returns:
        Dictionary with training results
    """
    logger.info(f"Training {model_name} model...")

    # Create data generators
    train_gen, val_gen, test_gen = create_data_generators(
        train_dir=train_dir,
        test_dir=test_dir,
        batch_size=batch_size
    )

    if train_gen is None:
        logger.error(f"Could not load training data from {train_dir}")
        return None

    # Initialize classifier
    classifier = BrainTumorClassifier(model_name=model_name)
    classifier.build()
    classifier.compile(learning_rate=learning_rate)

    logger.info(f"Model built with {classifier.model.count_params():,} parameters")

    # Train
    history = classifier.train(
        train_generator=train_gen,
        validation_generator=val_gen,
        epochs=epochs
    )

    # Save model
    model_path = save_dir / f"{model_name}.h5"
    classifier.save(str(model_path))
    logger.info(f"Model saved to {model_path}")

    # Evaluate on test set if available
    results = {
        'model_name': model_name,
        'history': history,
        'model_path': str(model_path)
    }

    if test_gen is not None:
        logger.info("Evaluating on test set...")
        test_results = classifier.evaluate(test_gen)
        results['test_metrics'] = test_results
        logger.info(f"Test results: {test_results}")

        # Generate predictions for detailed metrics
        test_gen.reset()
        predictions = classifier.model.predict(test_gen)
        pred_labels = np.argmax(predictions, axis=1)
        true_labels = test_gen.classes

        # Calculate metrics
        metrics = calculate_metrics(true_labels, pred_labels, predictions)
        results['detailed_metrics'] = metrics
        logger.info(f"Detailed metrics: {metrics}")

        # Generate classification report
        report = generate_classification_report(true_labels, pred_labels)
        logger.info(f"\nClassification Report:\n{report}")

        # Plot confusion matrix
        cm = calculate_confusion_matrix(true_labels, pred_labels)
        plot_confusion_matrix(
            cm,
            save_path=str(save_dir / f"{model_name}_confusion_matrix.png"),
            show=False
        )

    # Plot training history
    plot_training_history(
        history,
        save_path=str(save_dir / f"{model_name}_history.png"),
        show=False
    )

    return results


def train_all_classification_models(args, logger):
    """Train all available classification models."""
    available_models = get_available_models()
    logger.info(f"Training all {len(available_models)} models: {available_models}")

    all_results = {}

    for model_name in available_models:
        try:
            results = train_classification_model(
                model_name=model_name,
                train_dir=Path(args.data_dir) / 'train',
                test_dir=Path(args.data_dir) / 'test',
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                save_dir=MODELS_DIR,
                logger=logger
            )

            if results:
                all_results[model_name] = results

        except Exception as e:
            logger.error(f"Error training {model_name}: {e}")
            continue

    # Save combined results
    results_path = MODELS_DIR / 'training_results.json'
    with open(results_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        for model_name, result in all_results.items():
            json_results[model_name] = {
                'model_path': result['model_path'],
                'test_metrics': result.get('test_metrics', {}),
                'detailed_metrics': result.get('detailed_metrics', {})
            }
        json.dump(json_results, f, indent=2)

    logger.info(f"All results saved to {results_path}")

    return all_results


def train_ensemble_model(args, logger):
    """Train ensemble model from multiple trained models."""
    logger.info("Building ensemble model...")

    # Load trained models
    ensemble_models = []
    model_names = ['inception_v3', 'mobilenet']  # Best performing models

    for model_name in model_names:
        model_path = MODELS_DIR / f"{model_name}.h5"
        if model_path.exists():
            model = tf.keras.models.load_model(str(model_path))
            ensemble_models.append(model)
            logger.info(f"Loaded {model_name} for ensemble")
        else:
            logger.warning(f"Model {model_path} not found, skipping")

    if len(ensemble_models) < 2:
        logger.error("Need at least 2 models for ensemble")
        return None

    # Build ensemble
    ensemble = build_ensemble_model(ensemble_models)
    ensemble.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Create data generators
    train_gen, val_gen, test_gen = create_data_generators(
        train_dir=Path(args.data_dir) / 'train',
        test_dir=Path(args.data_dir) / 'test',
        batch_size=args.batch_size
    )

    # Fine-tune ensemble
    if train_gen is not None:
        history = ensemble.fit(
            train_gen,
            validation_data=val_gen,
            epochs=args.epochs // 2,  # Fewer epochs for ensemble
            callbacks=[
                tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2)
            ]
        )

        # Save ensemble
        ensemble_path = MODELS_DIR / 'ensemble.h5'
        ensemble.save(str(ensemble_path))
        logger.info(f"Ensemble model saved to {ensemble_path}")

        # Evaluate
        if test_gen is not None:
            test_results = ensemble.evaluate(test_gen)
            logger.info(f"Ensemble test results: {test_results}")

        return {'history': history.history, 'model_path': str(ensemble_path)}

    return None


def train_detection_model(args, logger):
    """Train object detection model."""
    logger.info("Training detection model...")

    try:
        import torch
        from models.detection import BrainTumorDetector
        from utils.data_loader import TorchDetectionDataset
        from torch.utils.data import DataLoader, random_split
    except ImportError as e:
        logger.error(f"PyTorch required for detection training: {e}")
        return None

    # Setup data
    images_dir = Path(args.data_dir) / 'images'
    annotations_dir = Path(args.data_dir) / 'annotations'

    if not images_dir.exists() or not annotations_dir.exists():
        logger.error(f"Detection data not found at {images_dir} or {annotations_dir}")
        return None

    # Create dataset
    dataset = TorchDetectionDataset(
        images_dir=str(images_dir),
        annotations_dir=str(annotations_dir)
    )

    # Split dataset
    train_size = int(0.7 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda x: tuple(zip(*x))
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda x: tuple(zip(*x))
    )

    # Initialize detector
    detector = BrainTumorDetector(model_type='rcnn')
    detector.compile(learning_rate=args.learning_rate)

    # Train
    history = detector.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs
    )

    # Save
    model_path = MODELS_DIR / 'detector.pt'
    detector.save(str(model_path))
    logger.info(f"Detector saved to {model_path}")

    return {'history': history, 'model_path': str(model_path)}


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Brain Tumor Detection models')

    parser.add_argument('--task', type=str, default='classification',
                       choices=['classification', 'detection', 'ensemble'],
                       help='Training task type')

    parser.add_argument('--model', type=str, default='inception_v3',
                       help='Model name (or "all" for all models)')

    parser.add_argument('--data-dir', type=str, default=str(DATA_DIR),
                       help='Data directory')

    parser.add_argument('--epochs', type=int, default=TRAINING_CONFIG['epochs'],
                       help='Number of training epochs')

    parser.add_argument('--batch-size', type=int, default=DATA_CONFIG['batch_size'],
                       help='Batch size')

    parser.add_argument('--learning-rate', type=float, default=TRAINING_CONFIG['learning_rate'],
                       help='Learning rate')

    parser.add_argument('--save-dir', type=str, default=str(MODELS_DIR),
                       help='Directory to save models')

    parser.add_argument('--log-dir', type=str, default=str(LOGS_DIR),
                       help='Directory for log files')

    args = parser.parse_args()

    # Setup
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    logger = setup_logging()
    logger.info(f"Starting training with args: {args}")

    # Run training based on task
    if args.task == 'classification':
        if args.model.lower() == 'all':
            results = train_all_classification_models(args, logger)
        else:
            results = train_classification_model(
                model_name=args.model,
                train_dir=Path(args.data_dir) / 'train',
                test_dir=Path(args.data_dir) / 'test',
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                save_dir=Path(args.save_dir),
                logger=logger
            )

    elif args.task == 'detection':
        results = train_detection_model(args, logger)

    elif args.task == 'ensemble':
        results = train_ensemble_model(args, logger)

    logger.info("Training completed!")

    return results


if __name__ == '__main__':
    main()
