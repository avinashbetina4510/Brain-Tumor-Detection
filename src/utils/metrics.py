"""
Metrics utilities for Brain Tumor Detection.
Provides functions for calculating evaluation metrics.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA_CONFIG


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    average: str = 'weighted'
) -> Dict[str, float]:
    """
    Calculate classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Prediction probabilities (optional)
        average: Averaging method for multi-class metrics

    Returns:
        Dictionary of metric names to values
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0),
    }

    # Calculate AUC if probabilities are provided
    if y_prob is not None:
        try:
            if len(np.unique(y_true)) == 2:
                # Binary classification
                metrics['auc'] = roc_auc_score(y_true, y_prob[:, 1])
            else:
                # Multi-class classification
                metrics['auc'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average=average)
        except ValueError:
            metrics['auc'] = 0.0

    return metrics


def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = None,
    output_dict: bool = False
) -> Any:
    """
    Generate a detailed classification report.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        output_dict: Whether to return as dictionary

    Returns:
        Classification report (string or dictionary)
    """
    class_names = class_names or DATA_CONFIG["class_names"]

    return classification_report(
        y_true, y_pred,
        target_names=class_names,
        output_dict=output_dict,
        zero_division=0
    )


def calculate_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: Optional[str] = None
) -> np.ndarray:
    """
    Calculate confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        normalize: Normalization method ('true', 'pred', 'all', or None)

    Returns:
        Confusion matrix array
    """
    return confusion_matrix(y_true, y_pred, normalize=normalize)


def calculate_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = None
) -> Dict[str, Dict[str, float]]:
    """
    Calculate metrics for each class.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names

    Returns:
        Dictionary mapping class names to their metrics
    """
    class_names = class_names or DATA_CONFIG["class_names"]

    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    per_class = {}
    for class_name in class_names:
        if class_name in report:
            per_class[class_name] = {
                'precision': report[class_name]['precision'],
                'recall': report[class_name]['recall'],
                'f1_score': report[class_name]['f1-score'],
                'support': int(report[class_name]['support'])
            }

    return per_class


def calculate_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str] = None
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Calculate ROC curves for each class.

    Args:
        y_true: True labels
        y_prob: Prediction probabilities
        class_names: List of class names

    Returns:
        Dictionary mapping class names to (fpr, tpr, thresholds)
    """
    class_names = class_names or DATA_CONFIG["class_names"]
    num_classes = len(class_names)

    # Convert to one-hot if needed
    if len(y_true.shape) == 1:
        y_true_onehot = np.eye(num_classes)[y_true]
    else:
        y_true_onehot = y_true

    roc_curves = {}
    for i, class_name in enumerate(class_names):
        fpr, tpr, thresholds = roc_curve(y_true_onehot[:, i], y_prob[:, i])
        roc_curves[class_name] = (fpr, tpr, thresholds)

    return roc_curves


def calculate_precision_recall_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str] = None
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Calculate precision-recall curves for each class.

    Args:
        y_true: True labels
        y_prob: Prediction probabilities
        class_names: List of class names

    Returns:
        Dictionary mapping class names to (precision, recall, thresholds)
    """
    class_names = class_names or DATA_CONFIG["class_names"]
    num_classes = len(class_names)

    # Convert to one-hot if needed
    if len(y_true.shape) == 1:
        y_true_onehot = np.eye(num_classes)[y_true]
    else:
        y_true_onehot = y_true

    pr_curves = {}
    for i, class_name in enumerate(class_names):
        precision, recall, thresholds = precision_recall_curve(
            y_true_onehot[:, i], y_prob[:, i]
        )
        pr_curves[class_name] = (precision, recall, thresholds)

    return pr_curves


def calculate_average_precision(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str] = None
) -> Dict[str, float]:
    """
    Calculate average precision (AP) for each class.

    Args:
        y_true: True labels
        y_prob: Prediction probabilities
        class_names: List of class names

    Returns:
        Dictionary mapping class names to AP scores
    """
    class_names = class_names or DATA_CONFIG["class_names"]
    num_classes = len(class_names)

    # Convert to one-hot if needed
    if len(y_true.shape) == 1:
        y_true_onehot = np.eye(num_classes)[y_true]
    else:
        y_true_onehot = y_true

    ap_scores = {}
    for i, class_name in enumerate(class_names):
        ap_scores[class_name] = average_precision_score(
            y_true_onehot[:, i], y_prob[:, i]
        )

    # Calculate mean AP
    ap_scores['mAP'] = np.mean(list(ap_scores.values()))

    return ap_scores


def calculate_detection_metrics(
    pred_boxes: List[np.ndarray],
    pred_labels: List[np.ndarray],
    pred_scores: List[np.ndarray],
    gt_boxes: List[np.ndarray],
    gt_labels: List[np.ndarray],
    iou_threshold: float = 0.5,
    class_names: List[str] = None
) -> Dict[str, float]:
    """
    Calculate object detection metrics.

    Args:
        pred_boxes: List of predicted bounding boxes per image
        pred_labels: List of predicted labels per image
        pred_scores: List of prediction scores per image
        gt_boxes: List of ground truth bounding boxes per image
        gt_labels: List of ground truth labels per image
        iou_threshold: IoU threshold for matching
        class_names: List of class names

    Returns:
        Dictionary of detection metrics
    """
    from config import DETECTION_CONFIG
    class_names = class_names or DETECTION_CONFIG["class_names"]

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for pred_box, pred_label, gt_box, gt_label in zip(pred_boxes, pred_labels, gt_boxes, gt_labels):
        if len(pred_box) == 0:
            total_fn += len(gt_box)
            continue

        if len(gt_box) == 0:
            total_fp += len(pred_box)
            continue

        # Calculate IoU matrix
        iou_matrix = calculate_iou_matrix(pred_box, gt_box)

        # Match predictions to ground truth
        matched_gt = set()
        for i in range(len(pred_box)):
            best_iou = 0
            best_gt = -1

            for j in range(len(gt_box)):
                if j in matched_gt:
                    continue

                if iou_matrix[i, j] > best_iou and pred_label[i] == gt_label[j]:
                    best_iou = iou_matrix[i, j]
                    best_gt = j

            if best_iou >= iou_threshold:
                total_tp += 1
                matched_gt.add(best_gt)
            else:
                total_fp += 1

        total_fn += len(gt_box) - len(matched_gt)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'true_positives': total_tp,
        'false_positives': total_fp,
        'false_negatives': total_fn
    }


def calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Calculate Intersection over Union (IoU) between two boxes.

    Args:
        box1: First box [xmin, ymin, xmax, ymax]
        box2: Second box [xmin, ymin, xmax, ymax]

    Returns:
        IoU value
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def calculate_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Calculate IoU matrix between two sets of boxes.

    Args:
        boxes1: First set of boxes (N, 4)
        boxes2: Second set of boxes (M, 4)

    Returns:
        IoU matrix (N, M)
    """
    n = len(boxes1)
    m = len(boxes2)
    iou_matrix = np.zeros((n, m))

    for i in range(n):
        for j in range(m):
            iou_matrix[i, j] = calculate_iou(boxes1[i], boxes2[j])

    return iou_matrix
