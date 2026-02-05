#!/usr/bin/env python3
"""
Brain Tumor Detection - Main Entry Point

A deep learning system for brain tumor classification and detection
using MRI images. Supports multiple model architectures including:
- Transfer Learning (InceptionV3, MobileNet, Xception, EfficientNet, VGG16, ResNet50)
- Ensemble Models
- Object Detection (RCNN)

Usage:
    # Interactive mode
    python main.py

    # Train a model
    python main.py train --model inception_v3 --epochs 20

    # Make predictions
    python main.py predict --image /path/to/image.jpg

    # Evaluate a model
    python main.py evaluate --model inception_v3

    # List available models
    python main.py list-models
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))


def main():
    """Main entry point for the application."""
    parser = argparse.ArgumentParser(
        description='Brain Tumor Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train --model inception_v3 --epochs 20
  python main.py predict --image scan.jpg --model mobilenet
  python main.py predict --image scan.jpg --ensemble
  python main.py evaluate --model inception_v3
  python main.py list-models
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Train command
    train_parser = subparsers.add_parser('train', help='Train a model')
    train_parser.add_argument('--model', type=str, default='inception_v3',
                             help='Model to train (or "all")')
    train_parser.add_argument('--task', type=str, default='classification',
                             choices=['classification', 'detection', 'ensemble'])
    train_parser.add_argument('--epochs', type=int, default=20)
    train_parser.add_argument('--batch-size', type=int, default=32)
    train_parser.add_argument('--learning-rate', type=float, default=0.001)
    train_parser.add_argument('--data-dir', type=str, default='data')

    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Make predictions')
    predict_parser.add_argument('--image', type=str, help='Path to image')
    predict_parser.add_argument('--input-dir', type=str, help='Directory of images')
    predict_parser.add_argument('--model', type=str, default='inception_v3')
    predict_parser.add_argument('--ensemble', action='store_true')
    predict_parser.add_argument('--output', type=str, help='Output path')

    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate a model')
    eval_parser.add_argument('--model', type=str, required=True)
    eval_parser.add_argument('--data-dir', type=str, default='data/test')

    # List models command
    subparsers.add_parser('list-models', help='List available models')

    # Info command
    subparsers.add_parser('info', help='Show system information')

    args = parser.parse_args()

    if args.command is None:
        # Interactive mode
        print_banner()
        interactive_mode()

    elif args.command == 'train':
        from train import main as train_main
        sys.argv = ['train.py',
                   '--task', args.task,
                   '--model', args.model,
                   '--epochs', str(args.epochs),
                   '--batch-size', str(args.batch_size),
                   '--learning-rate', str(args.learning_rate),
                   '--data-dir', args.data_dir]
        train_main()

    elif args.command == 'predict':
        from predict import main as predict_main
        argv = ['predict.py']
        if args.image:
            argv.extend(['--image', args.image])
        if args.input_dir:
            argv.extend(['--input-dir', args.input_dir])
        argv.extend(['--model', args.model])
        if args.ensemble:
            argv.append('--ensemble')
        if args.output:
            argv.extend(['--output', args.output])
        sys.argv = argv
        predict_main()

    elif args.command == 'evaluate':
        evaluate_model(args.model, args.data_dir)

    elif args.command == 'list-models':
        list_available_models()

    elif args.command == 'info':
        show_system_info()


def print_banner():
    """Print welcome banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║           BRAIN TUMOR DETECTION SYSTEM                       ║
    ║   Deep Learning for Medical Image Classification             ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def interactive_mode():
    """Run in interactive mode."""
    print("\nAvailable commands:")
    print("  1. Train a model")
    print("  2. Make predictions")
    print("  3. Evaluate a model")
    print("  4. List available models")
    print("  5. Show system info")
    print("  6. Exit")

    while True:
        try:
            choice = input("\nEnter choice (1-6): ").strip()

            if choice == '1':
                model = input("Model name (default: inception_v3): ").strip() or 'inception_v3'
                epochs = input("Number of epochs (default: 20): ").strip() or '20'
                print(f"\nStarting training for {model}...")
                from train import main as train_main
                sys.argv = ['train.py', '--model', model, '--epochs', epochs]
                train_main()

            elif choice == '2':
                image_path = input("Image path: ").strip()
                if not image_path:
                    print("Image path is required")
                    continue
                model = input("Model name (default: inception_v3): ").strip() or 'inception_v3'
                from predict import predict_single_image
                result = predict_single_image(image_path, model_name=model)
                print(f"\nPrediction: {result['predicted_class']}")
                print(f"Confidence: {result['confidence']:.4f}")

            elif choice == '3':
                model = input("Model name: ").strip()
                if not model:
                    print("Model name is required")
                    continue
                evaluate_model(model, 'data/test')

            elif choice == '4':
                list_available_models()

            elif choice == '5':
                show_system_info()

            elif choice == '6':
                print("Goodbye!")
                break

            else:
                print("Invalid choice. Please enter 1-6.")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def list_available_models():
    """List all available models."""
    from models.classification import get_available_models

    print("\nAvailable Classification Models:")
    print("-" * 40)
    for model in get_available_models():
        print(f"  - {model}")

    print("\nAvailable Detection Models:")
    print("-" * 40)
    print("  - rcnn")
    print("  - improved_rcnn")

    # Check for saved models
    from config import MODELS_DIR
    saved_models = list(MODELS_DIR.glob("*.h5")) + list(MODELS_DIR.glob("*.pt"))

    if saved_models:
        print("\nSaved Models:")
        print("-" * 40)
        for model_path in saved_models:
            print(f"  - {model_path.name}")


def evaluate_model(model_name: str, data_dir: str):
    """Evaluate a trained model."""
    import tensorflow as tf
    from config import MODELS_DIR, DATA_CONFIG
    from utils.data_loader import create_data_generators
    from utils.metrics import calculate_metrics, generate_classification_report

    print(f"\nEvaluating {model_name}...")

    # Load model
    model_path = MODELS_DIR / f"{model_name}.h5"
    if not model_path.exists():
        model_path = MODELS_DIR / f"{model_name}_best.h5"
    if not model_path.exists():
        print(f"Model not found: {model_name}")
        return

    model = tf.keras.models.load_model(str(model_path))

    # Create test generator
    _, _, test_gen = create_data_generators(test_dir=Path(data_dir))

    if test_gen is None:
        print(f"Test data not found at {data_dir}")
        return

    # Evaluate
    results = model.evaluate(test_gen, return_dict=True)
    print(f"\nTest Results:")
    for metric, value in results.items():
        print(f"  {metric}: {value:.4f}")

    # Detailed metrics
    test_gen.reset()
    predictions = model.predict(test_gen)
    pred_labels = predictions.argmax(axis=1)
    true_labels = test_gen.classes

    metrics = calculate_metrics(true_labels, pred_labels, predictions)
    print(f"\nDetailed Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")

    print(f"\nClassification Report:")
    print(generate_classification_report(true_labels, pred_labels))


def show_system_info():
    """Show system and library information."""
    import platform

    print("\nSystem Information:")
    print("-" * 40)
    print(f"  Python: {platform.python_version()}")
    print(f"  Platform: {platform.platform()}")

    try:
        import tensorflow as tf
        print(f"  TensorFlow: {tf.__version__}")
        gpus = tf.config.list_physical_devices('GPU')
        print(f"  GPU Available: {len(gpus) > 0}")
        if gpus:
            for gpu in gpus:
                print(f"    - {gpu.name}")
    except ImportError:
        print("  TensorFlow: Not installed")

    try:
        import torch
        print(f"  PyTorch: {torch.__version__}")
        print(f"  CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"    - {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("  PyTorch: Not installed")

    try:
        import numpy as np
        print(f"  NumPy: {np.__version__}")
    except ImportError:
        print("  NumPy: Not installed")

    # Check for saved models
    from config import MODELS_DIR, DATA_DIR
    print(f"\nPaths:")
    print(f"  Models Directory: {MODELS_DIR}")
    print(f"  Data Directory: {DATA_DIR}")

    saved_models = list(MODELS_DIR.glob("*.h5")) + list(MODELS_DIR.glob("*.pt"))
    print(f"  Saved Models: {len(saved_models)}")


if __name__ == '__main__':
    main()
