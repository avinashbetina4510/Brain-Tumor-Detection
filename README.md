# Brain Tumor Detection

A comprehensive deep learning system for brain tumor classification and detection using MRI images. This project implements multiple state-of-the-art neural network architectures for accurate brain tumor diagnosis.

## Features

- **Multiple Classification Models**: InceptionV3, MobileNet, Xception, EfficientNetB0, VGG16, ResNet50
- **Ensemble Learning**: Combine multiple models for improved accuracy
- **Object Detection**: RCNN-based tumor localization
- **Transfer Learning**: Pre-trained ImageNet weights for faster convergence
- **Comprehensive Evaluation**: Accuracy, precision, recall, F1-score, confusion matrices
- **Easy-to-use Interface**: Command-line and interactive modes

## Project Structure

```
Brain-Tumor-Detection/
├── src/
│   ├── __init__.py
│   ├── config.py                 # Configuration and hyperparameters
│   ├── models/
│   │   ├── __init__.py
│   │   ├── classification.py     # Classification model architectures
│   │   └── detection.py          # Detection model architectures (RCNN)
│   └── utils/
│       ├── __init__.py
│       ├── data_loader.py        # Data loading and preprocessing
│       ├── visualization.py      # Plotting and visualization
│       └── metrics.py            # Evaluation metrics
├── data/
│   ├── train/                    # Training data
│   └── test/                     # Test data
├── saved_models/                 # Trained model weights
├── logs/                         # Training logs
├── train.py                      # Training script
├── predict.py                    # Inference script
├── main.py                       # Main entry point
├── requirements.txt              # Python dependencies
├── Notebook.ipynb               # Original classification notebook
└── Notebook-RCNN.ipynb          # Original detection notebook
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/Brain-Tumor-Detection.git
cd Brain-Tumor-Detection
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Preparation

Organize your brain tumor MRI dataset in the following structure:

```
data/
├── train/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── test/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

## Usage

### Interactive Mode
```bash
python main.py
```

### Training

Train a specific model:
```bash
python train.py --model inception_v3 --epochs 20 --batch-size 32
```

Train all models:
```bash
python train.py --model all --epochs 20
```

Train ensemble:
```bash
python train.py --task ensemble --epochs 10
```

Train detection model:
```bash
python train.py --task detection --epochs 100
```

### Inference

Predict on a single image:
```bash
python predict.py --image /path/to/brain_scan.jpg --model inception_v3
```

Use ensemble prediction:
```bash
python predict.py --image /path/to/brain_scan.jpg --ensemble
```

Predict on a directory:
```bash
python predict.py --input-dir /path/to/images --output-dir /path/to/results
```

### Evaluation

```bash
python main.py evaluate --model inception_v3 --data-dir data/test
```

### List Available Models

```bash
python main.py list-models
```

## Model Architectures

### Classification Models

| Model | Parameters | Best Accuracy |
|-------|------------|---------------|
| InceptionV3 | ~23M | ~99.67% |
| MobileNet | ~3.2M | ~98.57% |
| Xception | ~22M | ~90.65% |
| EfficientNetB0 | ~5.3M | ~92.37% |
| VGG16 | ~138M | ~53% (undertrained) |
| ResNet50 | ~25M | ~56% (undertrained) |

### Detection Model

- **RCNN**: ResNet34 backbone with custom classification and bounding box regression heads

## Configuration

Modify `src/config.py` to customize:
- Image size
- Batch size
- Learning rate
- Data augmentation parameters
- Model architecture settings
- Training callbacks

## API Usage

```python
from src.models.classification import BrainTumorClassifier
from src.utils.data_loader import load_single_image

# Initialize classifier
classifier = BrainTumorClassifier(model_name='inception_v3')
classifier.build()
classifier.compile()

# Train
classifier.train(train_generator, validation_generator, epochs=20)

# Predict
image = load_single_image('brain_scan.jpg')
class_name, confidence = classifier.predict_single(image)
print(f"Prediction: {class_name} ({confidence:.2%})")
```

## Results Visualization

The system automatically generates:
- Training history plots (accuracy and loss curves)
- Confusion matrices
- Classification reports
- Detection visualizations with bounding boxes

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Pre-trained models from TensorFlow/Keras Applications
- Brain tumor dataset contributors
- PyTorch team for detection model foundations

## Citation

If you use this project in your research, please cite:

```bibtex
@software{brain_tumor_detection,
  title = {Brain Tumor Detection: Deep Learning System for MRI Classification},
  year = {2024},
  url = {https://github.com/yourusername/Brain-Tumor-Detection}
}
```
