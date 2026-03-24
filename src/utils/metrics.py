import torch
import numpy as np

def calculate_dice(preds, targets, smooth=1e-6):
    preds = (torch.sigmoid(preds) > 0.5).float()
    preds = preds.view(-1)
    targets = targets.view(-1)
    
    intersection = (preds * targets).sum()
    dice = (2. * intersection + smooth) / (preds.sum() + targets.sum() + smooth)
    return dice.item()

def calculate_accuracy(preds, targets):
    preds = (torch.sigmoid(preds) > 0.5).float()
    correct = (preds == targets).float()
    acc = correct.mean()
    return acc.item()

def calculate_iou(preds, targets, smooth=1e-6):
    preds = (torch.sigmoid(preds) > 0.5).float()
    preds = preds.view(-1)
    targets = targets.view(-1)
    
    intersection = (preds * targets).sum()
    total = (preds + targets).sum()
    union = total - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    return iou.item()

def calculate_per_class_metrics(preds, targets):
    """
    Calculate accuracy, precision, recall, and F1 for each class.
    Accuracy can be high if most samples are negative and model predicts negative (Acc 1.0),
    but Precision and Recall will be 0 because there are no true positives identified.
    """
    preds = (torch.sigmoid(preds) > 0.5).float()
    num_classes = targets.shape[1]
    
    metrics = {}
    for i in range(num_classes):
        p = preds[:, i]
        t = targets[:, i]
        
        tp = (p * t).sum().item()
        fp = (p * (1 - t)).sum().item()
        fn = ((1 - p) * t).sum().item()
        tn = ((1 - p) * (1 - t)).sum().item()
        
        acc = (tp + tn) / (tp + tn + fp + fn + 1e-6)
        prec = tp / (tp + fp + 1e-6)
        rec = tp / (tp + fn + 1e-6)
        f1 = 2 * (prec * rec) / (prec + rec + 1e-6)
        
        metrics[i] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1
        }
    return metrics
