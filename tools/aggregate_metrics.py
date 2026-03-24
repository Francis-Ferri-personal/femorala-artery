import os
import json
import argparse
import numpy as np
import sys
from loguru import logger

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

def aggregate_metrics(exp_name):
    exp_dir = os.path.join("outputs", exp_name)
    if not os.path.exists(exp_dir):
        logger.error(f"Experiment directory {exp_dir} not found.")
        return

    folds = [f for f in os.listdir(exp_dir) if f.startswith("fold_")]
    
    logger.info(f"Aggregating metrics for experiment: {exp_name} ({len(folds)} folds found)")
    
    global_dice = []
    global_iou = []
    global_acc = []
    
    per_class_agg = {} # {class_idx: {metric: [values]}}

    for fold in folds:
        metrics_path = os.path.join(exp_dir, fold, "best_metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                data = json.load(f)
                global_dice.append(data['dice'])
                global_iou.append(data['iou'])
                global_acc.append(data['accuracy'])
                
                pc = data['per_class']
                for c_idx, m in pc.items():
                    c_idx = str(c_idx)
                    if c_idx not in per_class_agg:
                        per_class_agg[c_idx] = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
                    per_class_agg[c_idx]['accuracy'].append(m['accuracy'])
                    per_class_agg[c_idx]['precision'].append(m['precision'])
                    per_class_agg[c_idx]['recall'].append(m['recall'])
                    per_class_agg[c_idx]['f1'].append(m['f1'])

    if not global_dice:
        logger.warning("No metrics found yet. Check if best_metrics.json exists in fold directories.")
        return

    logger.info("="*40)
    logger.info(f" AGGREGATED RESULTS FOR: {exp_name}")
    logger.info(f" (Based on {len(global_dice)} folds)")
    logger.info("="*40)
    logger.info(f"Global Dice:    {np.mean(global_dice):.4f} (+/- {np.std(global_dice):.4f})")
    logger.info(f"Global IoU:     {np.mean(global_iou):.4f} (+/- {np.std(global_iou):.4f})")
    logger.info(f"Global Acc:     {np.mean(global_acc):.4f} (+/- {np.std(global_acc):.4f})")
    logger.info("-" * 40)
    
    class_names = ["High position", "Low position", "Aneurysm", "Dissection", "Stenosis", "Obstruction", "Abnormal"]
    header = f"{'Class Name':<15} | {'Acc':<6} | {'Prec':<6} | {'Rec':<6} | {'F1':<6}"
    logger.info(header)
    logger.info("-" * 40)
    
    for i, name in enumerate(class_names):
        idx = str(i)
        if idx in per_class_agg:
            m = per_class_agg[idx]
            logger.info(f"{name:<15} | {np.mean(m['accuracy']):.4f} | {np.mean(m['precision']):.4f} | {np.mean(m['recall']):.4f} | {np.mean(m['f1']):.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, required=True, help="Experiment name (folder in outputs/)")
    args = parser.parse_args()
    aggregate_metrics(args.exp)
