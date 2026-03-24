import os
import sys

# Add project root to path so 'src' can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import argparse
import json
from tqdm import tqdm
from loguru import logger

from src.models.baseline import MultiTaskUNet
from src.data.dataset import FemoralDataset
from src.utils.config_parser import load_config

def predict_fold(config_path, fold, gpu_id):
    # Setup
    config = load_config(config_path)
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    
    # Paths
    exp_name = config.get('experiment_name', 'femoral_experiment')
    fold_dir = os.path.join("outputs", exp_name, f"fold_{fold}")
    model_path = os.path.join(fold_dir, "best_model.pth")
    output_pred_dir = os.path.join(fold_dir, "validation_predictions")
    os.makedirs(output_pred_dir, exist_ok=True)
    
    if not os.path.exists(model_path):
        logger.error(f"Model not found: {model_path}")
        return

    # Dataset (Validation)
    dataset = FemoralDataset(
        data_dir=config['data_dir'],
        metadata_json=config['metadata_json'],
        fold=fold,
        mode='val',
        input_size=config['input_size']
    )
    
    # Model
    model = MultiTaskUNet(
        in_channels=3,
        num_classes_seg=1,
        num_classes_cls=7,
        use_instance_norm=config.get('use_instance_norm', False),
        use_leaky_relu=config.get('use_leaky_relu', False),
        deep_supervision=False # No deep supervision during inference
    ).to(device)
    
    # Load weights
    state_dict = torch.load(model_path, map_location=device)
    # Handle DataParallel if necessary
    if any(k.startswith('module.') for k in state_dict.keys()):
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_state_dict[k.replace('module.', '')] = v
        state_dict = new_state_dict
        
    model.load_state_dict(state_dict)
    model.eval()
    
    logger.info(f"Starting inference for Fold {fold} on {len(dataset)} validation samples...")
    
    results = {}
    
    with torch.no_grad():
        for i in tqdm(range(len(dataset))):
            image, mask, labels, case_name = dataset[i]
            
            # Pad batch dimension
            input_tensor = image.unsqueeze(0).to(device)
            
            # Predict
            seg_out, cls_out = model(input_tensor)
            
            # Process segmentation
            seg_prob = torch.sigmoid(seg_out).squeeze().cpu().numpy()
            seg_mask = (seg_prob > 0.5).astype(np.uint8) * 255
            
            # Process classification
            cls_prob = torch.sigmoid(cls_out).squeeze().cpu().numpy()
            cls_pred = (cls_prob > 0.5).astype(int)
            
            # Save Mask
            pred_filename = f"{case_name}_pred.png"
            cv2.imwrite(os.path.join(output_pred_dir, pred_filename), seg_mask)
            
            # Store metadata
            results[case_name] = {
                "cls_probs": cls_prob.tolist(),
                "cls_preds": cls_pred.tolist(),
                "gt_labels": labels.tolist()
            }
            
    # Save metadata
    with open(os.path.join(output_pred_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=4)
        
    logger.success(f"Predictions saved to {output_pred_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--fold", type=int, default=0, help="Fold to predict")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    args = parser.parse_args()
    
    predict_fold(args.config, args.fold, args.gpu)
