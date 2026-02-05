"""
Visualization utilities for Brain Tumor Detection.
Provides functions for plotting training metrics, confusion matrices,
and visualization of predictions.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA_CONFIG, MODELS_DIR


def plot_training_history(
    history: Dict[str, List[float]],
    metrics: List[str] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> plt.Figure:
    """
    Plot training history metrics.

    Args:
        history: Training history dictionary with metric names as keys
        metrics: List of metrics to plot (default: ['accuracy', 'loss'])
        save_path: Path to save the figure
        show: Whether to display the plot

    Returns:
        Matplotlib figure object
    """
    metrics = metrics or ['accuracy', 'loss']

    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5))

    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        # Plot training metric
        if metric in history:
            ax.plot(history[metric], label=f'Training {metric}', linewidth=2)

        # Plot validation metric
        val_metric = f'val_{metric}'
        if val_metric in history:
            ax.plot(history[val_metric], label=f'Validation {metric}', linewidth=2)

        ax.set_title(f'{metric.capitalize()} over Epochs', fontsize=14)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel(metric.capitalize(), fontsize=12)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    if show:
        plt.show()

    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str] = None,
    normalize: bool = True,
    save_path: Optional[str] = None,
    show: bool = True,
    cmap: str = 'Blues'
) -> plt.Figure:
    """
    Plot confusion matrix.

    Args:
        cm: Confusion matrix array
        class_names: List of class names
        normalize: Whether to normalize the matrix
        save_path: Path to save the figure
        show: Whether to display the plot
        cmap: Colormap to use

    Returns:
        Matplotlib figure object
    """
    class_names = class_names or DATA_CONFIG["class_names"]

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm = np.nan_to_num(cm)  # Handle division by zero

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title='Confusion Matrix',
        ylabel='True Label',
        xlabel='Predicted Label'
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    # Add text annotations
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black',
                    fontsize=12)

    fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    if show:
        plt.show()

    return fig


def visualize_predictions(
    images: np.ndarray,
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    pred_probs: Optional[np.ndarray] = None,
    class_names: List[str] = None,
    num_images: int = 9,
    save_path: Optional[str] = None,
    show: bool = True
) -> plt.Figure:
    """
    Visualize model predictions on sample images.

    Args:
        images: Array of images
        true_labels: True label indices
        pred_labels: Predicted label indices
        pred_probs: Prediction probabilities
        class_names: List of class names
        num_images: Number of images to display
        save_path: Path to save the figure
        show: Whether to display the plot

    Returns:
        Matplotlib figure object
    """
    class_names = class_names or DATA_CONFIG["class_names"]

    num_images = min(num_images, len(images))
    cols = 3
    rows = (num_images + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = axes.flatten() if num_images > 1 else [axes]

    for idx in range(num_images):
        ax = axes[idx]

        # Display image
        img = images[idx]
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        ax.imshow(img)

        # Get labels
        true_label = class_names[true_labels[idx]]
        pred_label = class_names[pred_labels[idx]]

        # Set title with color based on correctness
        is_correct = true_labels[idx] == pred_labels[idx]
        title_color = 'green' if is_correct else 'red'

        title = f'True: {true_label}\nPred: {pred_label}'
        if pred_probs is not None:
            confidence = pred_probs[idx][pred_labels[idx]] * 100
            title += f'\nConf: {confidence:.1f}%'

        ax.set_title(title, color=title_color, fontsize=10)
        ax.axis('off')

    # Hide unused subplots
    for idx in range(num_images, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    if show:
        plt.show()

    return fig


def visualize_detection_results(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    scores: Optional[np.ndarray] = None,
    class_names: List[str] = None,
    score_threshold: float = 0.5,
    save_path: Optional[str] = None,
    show: bool = True
) -> plt.Figure:
    """
    Visualize object detection results.

    Args:
        image: Input image
        boxes: Bounding boxes array (N, 4) in format [xmin, ymin, xmax, ymax]
        labels: Label indices array
        scores: Confidence scores array
        class_names: List of class names
        score_threshold: Minimum score to display
        save_path: Path to save the figure
        show: Whether to display the plot

    Returns:
        Matplotlib figure object
    """
    from config import DETECTION_CONFIG
    class_names = class_names or DETECTION_CONFIG["class_names"]

    fig, ax = plt.subplots(1, figsize=(12, 8))

    # Display image
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    ax.imshow(image)

    # Define colors for different classes
    colors = plt.cm.Set3(np.linspace(0, 1, len(class_names)))

    # Draw bounding boxes
    for i, (box, label) in enumerate(zip(boxes, labels)):
        if scores is not None and scores[i] < score_threshold:
            continue

        xmin, ymin, xmax, ymax = box
        width = xmax - xmin
        height = ymax - ymin

        color = colors[label]

        # Draw rectangle
        rect = plt.Rectangle(
            (xmin, ymin), width, height,
            fill=False, edgecolor=color, linewidth=2
        )
        ax.add_patch(rect)

        # Add label text
        label_text = class_names[label]
        if scores is not None:
            label_text += f' {scores[i]:.2f}'

        ax.text(
            xmin, ymin - 5,
            label_text,
            color='white',
            fontsize=10,
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.7)
        )

    ax.axis('off')
    ax.set_title('Detection Results', fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    if show:
        plt.show()

    return fig


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    metrics: List[str] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> plt.Figure:
    """
    Plot comparison of multiple models.

    Args:
        results: Dictionary mapping model names to metric dictionaries
        metrics: List of metrics to compare
        save_path: Path to save the figure
        show: Whether to display the plot

    Returns:
        Matplotlib figure object
    """
    metrics = metrics or ['accuracy', 'precision', 'recall', 'f1_score']

    model_names = list(results.keys())
    x = np.arange(len(model_names))
    width = 0.8 / len(metrics)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, metric in enumerate(metrics):
        values = [results[model].get(metric, 0) for model in model_names]
        offset = (i - len(metrics) / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=metric.replace('_', ' ').title())

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{value:.2f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords='offset points',
                        ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    if show:
        plt.show()

    return fig


def visualize_feature_maps(
    model,
    image: np.ndarray,
    layer_names: List[str] = None,
    save_path: Optional[str] = None,
    show: bool = True
) -> plt.Figure:
    """
    Visualize intermediate feature maps from a model.

    Args:
        model: Keras model
        image: Input image (preprocessed)
        layer_names: List of layer names to visualize
        save_path: Path to save the figure
        show: Whether to display the plot

    Returns:
        Matplotlib figure object
    """
    import tensorflow as tf

    # Get layer outputs
    if layer_names is None:
        # Default: use first few conv layers
        layer_names = [layer.name for layer in model.layers
                       if 'conv' in layer.name.lower()][:4]

    outputs = [model.get_layer(name).output for name in layer_names]
    activation_model = tf.keras.Model(inputs=model.input, outputs=outputs)

    # Get activations
    if len(image.shape) == 3:
        image = np.expand_dims(image, axis=0)
    activations = activation_model.predict(image)

    # Plot
    fig, axes = plt.subplots(len(layer_names), 8, figsize=(16, 3 * len(layer_names)))

    for layer_idx, (activation, name) in enumerate(zip(activations, layer_names)):
        num_features = min(8, activation.shape[-1])

        for feat_idx in range(num_features):
            if len(layer_names) == 1:
                ax = axes[feat_idx]
            else:
                ax = axes[layer_idx, feat_idx]

            ax.imshow(activation[0, :, :, feat_idx], cmap='viridis')
            ax.axis('off')

            if feat_idx == 0:
                ax.set_title(name, fontsize=10)

    plt.suptitle('Feature Maps Visualization', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    if show:
        plt.show()

    return fig
