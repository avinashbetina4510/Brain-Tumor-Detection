#!/usr/bin/env python3
"""
Inference script for Brain Tumor Detection.
Supports single image, batch, and directory predictions.

Usage:
    # Predict single image
    python predict.py --image /path/to/image.jpg

    # Predict with specific model
    python predict.py --image /path/to/image.jpg --model mobilenet

    # Predict all images in directory
    python predict.py --input-dir /path/to/images --output-dir /path/to/results

    # Use ensemble model
    python predict.py --image /path/to/image.jpg --ensemble

    # Detection mode
    python predict.py --image /path/to/image.jpg --task detection
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

from config import DATA_CONFIG, MODELS_DIR, INFERENCE_CONFIG
from utils.data_loader import load_single_image, preprocess_image
from utils.visualization import visualize_predictions, visualize_detection_results


def load_classification_model(model_name: str = None, model_path: str = None):
    """
    Load a trained classification model.

    Args:
        model_name: Name of the model
        model_path: Direct path to model file

    Returns:
        Loaded Keras model
    """
    import tensorflow as tf

    if model_path:
        return tf.keras.models.load_model(model_path)

    model_name = model_name or 'inception_v3'
    default_path = MODELS_DIR / f"{model_name}.h5"
    best_path = MODELS_DIR / f"{model_name}_best.h5"

    if best_path.exists():
        return tf.keras.models.load_model(str(best_path))
    elif default_path.exists():
        return tf.keras.models.load_model(str(default_path))
    else:
        raise FileNotFoundError(f"Model not found: {model_name}")


def load_ensemble_models():
    """
    Load models for ensemble prediction.

    Returns:
        List of loaded Keras models
    """
    import tensorflow as tf

    models = []
    model_names = INFERENCE_CONFIG.get('ensemble_models', ['inception_v3', 'mobilenet'])

    for name in model_names:
        try:
            model = load_classification_model(name)
            models.append(model)
        except FileNotFoundError:
            print(f"Warning: Could not load {name} for ensemble")

    if not models:
        raise FileNotFoundError("No models available for ensemble")

    return models


def predict_single_image(
    image_path: str,
    model=None,
    model_name: str = None,
    use_ensemble: bool = False,
    return_all_probs: bool = False
) -> Dict[str, Any]:
    """
    Predict on a single image.

    Args:
        image_path: Path to the image
        model: Pre-loaded model (optional)
        model_name: Model name to load
        use_ensemble: Whether to use ensemble prediction
        return_all_probs: Whether to return probabilities for all classes

    Returns:
        Prediction results dictionary
    """
    # Load and preprocess image
    image = load_single_image(image_path)
    class_names = DATA_CONFIG["class_names"]

    if use_ensemble:
        # Ensemble prediction
        models = load_ensemble_models()
        weights = INFERENCE_CONFIG.get('ensemble_weights', [1.0 / len(models)] * len(models))

        all_probs = []
        for m in models:
            probs = m.predict(image, verbose=0)
            all_probs.append(probs)

        # Weighted average
        weighted_probs = np.zeros_like(all_probs[0])
        for probs, weight in zip(all_probs, weights):
            weighted_probs += weight * probs

        probabilities = weighted_probs[0]

    else:
        # Single model prediction
        if model is None:
            model = load_classification_model(model_name)

        probabilities = model.predict(image, verbose=0)[0]

    # Get prediction
    predicted_class_idx = np.argmax(probabilities)
    predicted_class = class_names[predicted_class_idx]
    confidence = float(probabilities[predicted_class_idx])

    result = {
        'image_path': str(image_path),
        'predicted_class': predicted_class,
        'predicted_class_idx': int(predicted_class_idx),
        'confidence': confidence
    }

    if return_all_probs:
        result['all_probabilities'] = {
            name: float(prob)
            for name, prob in zip(class_names, probabilities)
        }

    return result


def predict_batch(
    image_paths: List[str],
    model=None,
    model_name: str = None,
    use_ensemble: bool = False,
    batch_size: int = 32
) -> List[Dict[str, Any]]:
    """
    Predict on multiple images.

    Args:
        image_paths: List of image paths
        model: Pre-loaded model
        model_name: Model name to load
        use_ensemble: Whether to use ensemble
        batch_size: Batch size for prediction

    Returns:
        List of prediction results
    """
    results = []

    # Load model once
    if not use_ensemble and model is None:
        model = load_classification_model(model_name)

    for i, image_path in enumerate(image_paths):
        try:
            result = predict_single_image(
                image_path,
                model=model,
                use_ensemble=use_ensemble
            )
            results.append(result)

            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(image_paths)} images")

        except Exception as e:
            results.append({
                'image_path': str(image_path),
                'error': str(e)
            })

    return results


def predict_directory(
    input_dir: str,
    output_dir: str = None,
    model_name: str = None,
    use_ensemble: bool = False,
    save_visualizations: bool = True
) -> Dict[str, Any]:
    """
    Predict on all images in a directory.

    Args:
        input_dir: Input directory path
        output_dir: Output directory for results
        model_name: Model name to use
        use_ensemble: Whether to use ensemble
        save_visualizations: Whether to save visualization images

    Returns:
        Summary of predictions
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) if output_dir else input_dir / 'predictions'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_paths = [
        p for p in input_dir.rglob('*')
        if p.suffix.lower() in image_extensions
    ]

    print(f"Found {len(image_paths)} images in {input_dir}")

    # Predict
    results = predict_batch(
        image_paths=[str(p) for p in image_paths],
        model_name=model_name,
        use_ensemble=use_ensemble
    )

    # Save results
    results_path = output_dir / 'predictions.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Generate summary
    class_counts = {}
    for result in results:
        if 'error' not in result:
            cls = result['predicted_class']
            class_counts[cls] = class_counts.get(cls, 0) + 1

    summary = {
        'total_images': len(image_paths),
        'successful_predictions': len([r for r in results if 'error' not in r]),
        'errors': len([r for r in results if 'error' in r]),
        'class_distribution': class_counts
    }

    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nPrediction Summary:")
    print(f"  Total images: {summary['total_images']}")
    print(f"  Successful: {summary['successful_predictions']}")
    print(f"  Errors: {summary['errors']}")
    print(f"  Class distribution: {class_counts}")
    print(f"\nResults saved to {output_dir}")

    return summary


def predict_detection(
    image_path: str,
    model_path: str = None,
    confidence_threshold: float = 0.5,
    visualize: bool = True,
    output_path: str = None
) -> Dict[str, Any]:
    """
    Perform object detection on an image.

    Args:
        image_path: Path to the image
        model_path: Path to detection model
        confidence_threshold: Minimum confidence threshold
        visualize: Whether to create visualization
        output_path: Path to save visualization

    Returns:
        Detection results
    """
    try:
        import torch
        from models.detection import BrainTumorDetector
        from torchvision import transforms
    except ImportError:
        raise ImportError("PyTorch required for detection. Install with: pip install torch torchvision")

    # Load model
    model_path = model_path or str(MODELS_DIR / 'detector.pt')
    detector = BrainTumorDetector()
    detector.load(model_path)

    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    original_image = np.array(image)

    transform = transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image_tensor = transform(image).unsqueeze(0)

    # Predict
    results = detector.predict(image_tensor, confidence_threshold=confidence_threshold)
    result = results[0]

    # Add original image dimensions
    result['image_path'] = str(image_path)
    result['image_size'] = original_image.shape[:2]

    # Visualize if requested
    if visualize and result['bbox'] is not None:
        boxes = np.array([result['bbox']])
        labels = np.array([result['class_idx']])
        scores = np.array([result['confidence']])

        output_path = output_path or str(Path(image_path).with_suffix('.detection.png'))

        visualize_detection_results(
            image=original_image,
            boxes=boxes,
            labels=labels,
            scores=scores,
            save_path=output_path,
            show=False
        )

        result['visualization_path'] = output_path

    return result


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='Brain Tumor Detection Inference')

    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--input-dir', type=str, help='Directory containing images')
    parser.add_argument('--output-dir', type=str, help='Output directory for results')

    parser.add_argument('--model', type=str, default='inception_v3',
                       help='Model name to use')
    parser.add_argument('--model-path', type=str, help='Direct path to model file')

    parser.add_argument('--ensemble', action='store_true',
                       help='Use ensemble prediction')

    parser.add_argument('--task', type=str, default='classification',
                       choices=['classification', 'detection'],
                       help='Prediction task type')

    parser.add_argument('--confidence-threshold', type=float, default=0.5,
                       help='Confidence threshold for predictions')

    parser.add_argument('--all-probs', action='store_true',
                       help='Return probabilities for all classes')

    parser.add_argument('--no-viz', action='store_true',
                       help='Disable visualizations')

    parser.add_argument('--output', type=str, help='Output file path')

    args = parser.parse_args()

    # Validate arguments
    if not args.image and not args.input_dir:
        parser.error("Either --image or --input-dir is required")

    if args.task == 'detection':
        # Detection mode
        if args.image:
            result = predict_detection(
                image_path=args.image,
                model_path=args.model_path,
                confidence_threshold=args.confidence_threshold,
                visualize=not args.no_viz,
                output_path=args.output
            )
            print(f"\nDetection Result:")
            print(f"  Class: {result['class']}")
            print(f"  Confidence: {result['confidence']:.4f}")
            if result['bbox']:
                print(f"  Bounding Box: {result['bbox']}")
        else:
            print("Detection only supports single image mode currently")

    else:
        # Classification mode
        if args.image:
            # Single image prediction
            result = predict_single_image(
                image_path=args.image,
                model_name=args.model,
                model_path=args.model_path,
                use_ensemble=args.ensemble,
                return_all_probs=args.all_probs
            )

            print(f"\nPrediction Result:")
            print(f"  Image: {result['image_path']}")
            print(f"  Predicted Class: {result['predicted_class']}")
            print(f"  Confidence: {result['confidence']:.4f}")

            if args.all_probs and 'all_probabilities' in result:
                print(f"\n  All Probabilities:")
                for cls, prob in sorted(result['all_probabilities'].items(),
                                       key=lambda x: x[1], reverse=True):
                    print(f"    {cls}: {prob:.4f}")

            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(result, f, indent=2)

        else:
            # Directory prediction
            summary = predict_directory(
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                model_name=args.model,
                use_ensemble=args.ensemble,
                save_visualizations=not args.no_viz
            )


if __name__ == '__main__':
    main()
