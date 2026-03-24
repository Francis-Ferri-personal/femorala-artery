import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import json
from pathlib import Path

class ArteryViewer:
    def __init__(self, data_dir, pred_dir, results_json=None):
        self.data_dir = Path(data_dir)
        self.pred_dir = Path(pred_dir)
        
        # Load results mapping if exists
        self.results = {}
        if results_json and os.path.exists(results_json):
            with open(results_json, 'r') as f:
                self.results = json.load(f)
        
        # Get all predictions
        self.pred_files = sorted(list(self.pred_dir.glob("*_pred.png")))
        self.index = 0
        
        if not self.pred_files:
            print(f"No predictions found in {pred_dir}")
            exit()

        self.fig, self.ax = plt.subplots(figsize=(15, 10))
        self.fig.canvas.manager.set_window_title('Femoral Artery - Results Viewer')
        
        # Connect keyboard
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.update_plot()
        plt.show()

    def update_plot(self):
        pred_path = self.pred_files[self.index]
        case_name = pred_path.name.replace("_pred.png", "")
        
        # Resolve original data paths (mirrors dataset.py logic)
        case_folder = case_name.lower()
        img_path = self.data_dir / case_folder / 'Front' / 'bones.png'
        mask_path = self.data_dir / case_folder / 'Front' / 'mask.png'

        if not img_path.exists():
            print(f"Image not found: {img_path}")
            return

        # Load
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        pred_mask = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
        
        # Overlay Logic
        overlay = img.copy()
        
        # GT in GREEN (if exists)
        if gt_mask is not None:
             gt_mask = cv2.resize(gt_mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
             overlay[gt_mask > 127] = [0, 255, 0] # Green
        
        # Prediction in RED
        pred_mask = cv2.resize(pred_mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        overlay[pred_mask > 127] = [255, 0, 0] # Red
        
        # Blend
        combined = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)

        # Classification results
        title_extra = ""
        if case_name in self.results:
            res = self.results[case_name]
            labels = ["H", "L", "A", "D", "S", "O", "Ab"] # Short names
            pred_labels = [labels[i] for i, v in enumerate(res['cls_preds']) if v > 0]
            gt_labels = [labels[i] for i, v in enumerate(res['gt_labels']) if v > 0]
            title_extra = f"\nGT Cls: {gt_labels} | Pred Cls: {pred_labels}"

        # Render
        self.ax.clear()
        self.ax.imshow(combined)
        self.ax.set_title(f"Case: {case_name} (Green=GT, Red=Pred) {title_extra}\n({self.index + 1}/{len(self.pred_files)}) - Left/Right to browse")
        self.ax.axis('off')
        self.fig.canvas.draw()

    def on_key(self, event):
        if event.key == 'right':
            self.index = (self.index + 1) % len(self.pred_files)
            self.update_plot()
        elif event.key == 'left':
            self.index = (self.index - 1) % len(self.pred_files)
            self.update_plot()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, default="femoral_sota_alignment", help="Experiment name")
    parser.add_argument("--fold", type=int, default=0, help="Fold index")
    parser.add_argument("--data_dir", type=str, default="data", help="Path to data directory")
    args = parser.parse_args()
    
    # Resolve paths relative to project root
    base_dir = Path(__file__).resolve().parent.parent
    data_path = (base_dir / args.data_dir).resolve()
    pred_path = (base_dir / "outputs" / args.exp / f"fold_{args.fold}" / "validation_predictions").resolve()
    results_json = pred_path / "results.json"
    
    print(f"Loading data from: {data_path}")
    print(f"Loading predictions from: {pred_path}")
    
    if not pred_path.exists():
        print(f"Error: Prediction directory not found: {pred_path}")
        print("Did you run 'python tools/predict_fold.py' first?")
        exit(1)
        
    ArteryViewer(str(data_path), str(pred_path), str(results_json) if results_json.exists() else None)
