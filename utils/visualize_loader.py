import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from loguru import logger

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.dataset import FemoralDataset
from src.data.transforms import get_transforms
from src.utils.config_parser import load_config

def visualize_batch(config_path):
    if not os.path.exists(config_path):
        logger.error(f"Config file not found: {config_path}")
        return

    config = load_config(config_path)
    
    # Use training transforms
    transforms = get_transforms(config, mode='train')
    
    # Initialize Dataset
    dataset = FemoralDataset(
        data_dir=config['data_dir'],
        metadata_json=config['metadata_json'],
        fold=0,
        mode='train',
        transform=transforms
    )
    
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # Get one batch
    try:
        images, masks, labels, names = next(iter(loader))
    except Exception as e:
        logger.exception(f"Failed to load batch: {e}")
        return
    
    logger.info(f"Batch loaded successfully!")
    logger.info(f"Images shape: {images.shape}")
    logger.info(f"Masks shape: {masks.shape}")
    logger.info(f"Labels shape: {labels.shape}")
    
    # Visualization
    fig, axes = plt.subplots(4, 2, figsize=(10, 20))
    plt.suptitle("DataLoader Example: Images and Masks", fontsize=16)
    
    for i in range(4):
        # Image (Un-normalize for display)
        img = images[i].permute(1, 2, 0).numpy()
        img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img = np.clip(img, 0, 1)
        
        # Mask
        mask = masks[i].squeeze().numpy()
        
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"Case: {names[i]}")
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(mask, cmap='gray')
        axes[i, 1].set_title("Ground Truth Mask")
        axes[i, 1].axis('off')
        
    plt.tight_layout()
    output_path = "dataloader_example.png"
    plt.savefig(output_path)
    logger.success(f"Visualization saved to {output_path}")

if __name__ == "__main__":
    logger.info("Starting visualization tool...")
    visualize_batch("config/baseline.yaml")
