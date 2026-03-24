import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import gc
import json
import argparse
from loguru import logger
from torch.utils.data import DataLoader
from src.data.dataset import FemoralDataset
from src.models.unet import MultiTaskUNet
from src.models.attention_unet import MultiTaskAttentionUNet
from src.models.res_unet_plus_plus import MultiTaskResUNetPlusPlus
from src.models.transunet import MultiTaskTransUNet
from src.models.segformer import MultiTaskSegFormer
from src.models.vmamba_model import MultiTaskVMamba
from src.losses.losses import DiceBCELoss
from src.utils.config_parser import load_config
from src.utils.metrics import calculate_dice, calculate_iou, calculate_accuracy, calculate_per_class_metrics

class EarlyStopping:
    def __init__(self, patience=5, delta=0):
        self.patience = patience
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.delta = delta

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def train_one_epoch(model, loader, optimizer, criterion, device, config, epoch, warmup_scheduler, poly_scheduler, warmup_steps):
    model.train()
    total_loss = 0
    log_interval = config.get('log_interval', 10)
    iters_per_epoch = len(loader)
    
    for i, (images, masks, labels, _) in enumerate(loader):
        current_step = (epoch - 1) * iters_per_epoch + i
        
        # LR Scheduling
        if current_step < warmup_steps:
            warmup_scheduler.step(current_step)
        else:
            poly_scheduler.step(current_step)
            
        images, masks, labels = images.to(device), masks.to(device), labels.to(device)
        optimizer.zero_grad()
        seg_preds, cls_preds = model(images)
        
        # Prepare targets for Deep Supervision (Optimized)
        if isinstance(seg_preds, list):
            seg_targets = []
            with torch.no_grad():
                for pred in seg_preds:
                    size = pred.shape[2:]
                    target = F.interpolate(masks, size=size, mode='nearest')
                    seg_targets.append(target)
        else:
            seg_targets = masks

        loss, _, _ = criterion(seg_preds, seg_targets, cls_preds, labels)
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
        if i % log_interval == 0:
            current_lr = optimizer.param_groups[0]['lr']
            logger.info(f"Epoch [{epoch}] Batch [{i+1}/{len(loader)}] Loss: {loss.item():.4f} LR: {current_lr:.6f}")
        
        # Free memory
        del seg_preds, cls_preds, loss
        if i % 10 == 0:
            torch.cuda.empty_cache()
            
    return total_loss / len(loader)

def validate(model, loader, criterion, device, config):
    model.eval()
    total_dice, total_iou, total_acc, total_loss = 0, 0, 0, 0
    all_cls_preds = []
    all_cls_targets = []
    
    with torch.no_grad():
        for images, masks, labels, _ in loader:
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            seg_preds, cls_preds = model(images)
            
            # Prepare targets for Deep Supervision
            if isinstance(seg_preds, list):
                seg_targets = []
                for pred in seg_preds:
                    size = pred.shape[2:]
                    target = F.interpolate(masks, size=size, mode='nearest')
                    seg_targets.append(target)
                # For metrics, we only use the highest resolution prediction
                main_seg_pred = seg_preds[0]
            else:
                seg_targets = masks
                main_seg_pred = seg_preds

            loss, _, _ = criterion(seg_preds, seg_targets, cls_preds, labels)
            total_loss += loss.item()
            
            total_dice += calculate_dice(main_seg_pred, masks)
            total_iou += calculate_iou(main_seg_pred, masks)
            total_acc += calculate_accuracy(cls_preds, labels)
            
            all_cls_preds.append(cls_preds.cpu())
            all_cls_targets.append(labels.cpu())
            
            # Clean up validation batch
            torch.cuda.empty_cache()
            
    avg_loss = total_loss / len(loader)
    avg_dice = total_dice / len(loader)
    avg_iou = total_iou / len(loader)
    avg_acc = total_acc / len(loader)
    
    all_cls_preds = torch.cat(all_cls_preds, dim=0)
    all_cls_targets = torch.cat(all_cls_targets, dim=0)
    per_class = calculate_per_class_metrics(all_cls_preds, all_cls_targets)
    
    return avg_loss, avg_dice, avg_iou, avg_acc, per_class

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/unet.yaml')
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--gpu', type=str, default=None, help="GPU IDs to use (e.g. '0,1'), overrides config")
    args = parser.parse_args()

    config = load_config(args.config)
    
    # Output directory setup
    output_dir = os.path.join("outputs", config['experiment_name'], f"fold_{args.fold}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Setup loguru
    # Remove default handler to use a custom one for console
    import sys
    logger.remove() 
    # Console handler: Clean and simple
    logger.add(sys.stderr, format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>", level="INFO")
    # File handler: Detailed
    logger.add(os.path.join(output_dir, "training.log"), rotation="500 MB", level="INFO")
    
    logger.info(f"Initializing Enhanced Training Pipeline for Experiment: {config['experiment_name']} (Fold {args.fold})")

    gpu_ids = args.gpu if args.gpu is not None else ",".join(map(str, config.get('gpu_ids', [0])))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    train_dataset = FemoralDataset(data_dir=config['data_dir'], metadata_json=config['metadata_json'], fold=args.fold, mode='train', input_size=config['input_size'])
    val_dataset = FemoralDataset(data_dir=config['data_dir'], metadata_json=config['metadata_json'], fold=args.fold, mode='val', input_size=config['input_size'])
    
    # Calculate pos_weight for imbalance
    logger.info("Calculating class weights for imbalance...")
    labels_keys = train_dataset.labels_keys
    counts = {l: 0 for l in labels_keys}
    for item in train_dataset.metadata:
        for l in labels_keys:
            if item[l]: counts[l] += 1
    
    total = len(train_dataset.metadata)
    pos_weights = []
    for l in labels_keys:
        pos = counts[l]
        neg = total - pos
        weight = min(neg / (pos + 1e-6), 20.0)
        pos_weights.append(weight)
    
    pos_weight_tensor = torch.tensor(pos_weights).to(device)
    formatted_weights = [f"{w:.2f}" for w in pos_weights]
    logger.info(f"Class Weights (capped at 20): {formatted_weights}")

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0, pin_memory=False)

    model_name = config.get('model_name', 'MultiTaskUNet')
    if model_name == 'MultiTaskAttentionUNet':
        model_class = MultiTaskAttentionUNet
    elif model_name == 'MultiTaskResUNetPlusPlus':
        model_class = MultiTaskResUNetPlusPlus
    elif model_name == 'MultiTaskTransUNet':
        model_class = MultiTaskTransUNet
    elif model_name == 'MultiTaskSegFormer':
        model_class = MultiTaskSegFormer
    elif model_name == 'MultiTaskVMamba':
        model_class = MultiTaskVMamba
    else:
        model_class = MultiTaskUNet
        
    logger.info(f"Building Model: {model_name}")
    model = model_class(
        in_channels=3, 
        num_classes_seg=1, 
        num_classes_cls=7,
        use_instance_norm=config.get('use_instance_norm', False),
        use_leaky_relu=config.get('use_leaky_relu', False),
        deep_supervision=config.get('deep_supervision', False),
        input_size=config['input_size'][0],
        pretrained_path=config.get('pretrained_path', None)
    ).to(device)
    
    if torch.cuda.device_count() > 1:
        logger.info(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = nn.DataParallel(model)
        
    from src.losses.losses import MultiTaskLoss
    from src.losses.deep_supervision import DeepSupervisionWrapper
    
    # Initialize segmentation loss
    seg_criterion = DiceBCELoss()
    
    if config.get('deep_supervision', False):
        # Calculate weights 1/(2^i)
        num_scales = 4 # Based on MultiTaskUNet implementation
        weights = [1.0 / (2**i) for i in range(num_scales)]
        logger.info(f"Deep Supervision enabled with weights: {weights}")
        seg_criterion = DeepSupervisionWrapper(seg_criterion, weight_factors=weights)
    
    criterion = MultiTaskLoss(config)
    # Inject our wrapped segmentation criterion into MultiTaskLoss
    criterion.seg_criterion = seg_criterion
    
    optimizer = optim.AdamW(model.parameters(), lr=float(config['learning_rate']), weight_decay=float(config['weight_decay']))
    
    # Scheduler Setup
    from src.optim.warmup import Lin_incr_LRScheduler, PolyLRScheduler_offset
    
    iters_per_epoch = len(train_loader)
    total_steps = config['epochs'] * iters_per_epoch
    warmup_steps = config.get('warmup_epochs', 0) * iters_per_epoch
    
    warmup_scheduler = Lin_incr_LRScheduler(optimizer, max_lr=float(config['learning_rate']), max_steps=warmup_steps)
    poly_scheduler = PolyLRScheduler_offset(optimizer, initial_lr=float(config['learning_rate']), max_steps=total_steps, start_step=warmup_steps)
    
    early_stopping = EarlyStopping(patience=config.get('early_stopping_patience', 5))
    class_names = ["High position", "Low position", "Aneurysm", "Dissection", "Stenosis", "Obstruction", "Abnormal"]

    best_val_loss = float('inf')

    for epoch in range(1, config['epochs'] + 1):
        logger.info(f"--- Epoch {epoch}/{config['epochs']} ---")
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, config, epoch, 
            warmup_scheduler, poly_scheduler, warmup_steps
        )
        
        if epoch % config.get('eval_interval', 1) == 0:
            val_loss, dice, iou, acc, per_class = validate(model, val_loader, criterion, device, config)
            logger.info(f"[Validation] Loss: {val_loss:.4f} | Dice: {dice:.4f} | IoU: {iou:.4f} | Avg Acc: {acc:.4f}")
            
            logger.info("Per-Class Details:")
            for i, name in enumerate(class_names):
                m = per_class[i]
                logger.info(f"  {name:15}: Acc: {m['accuracy']:.4f}, Prec: {m['precision']:.4f}, Rec: {m['recall']:.4f}, F1: {m['f1']:.4f}")
            
            # Save latest model (always)
            torch.save(model.state_dict(), os.path.join(output_dir, "last_model.pth"))
            latest_metrics = {
                "epoch": epoch,
                "val_loss": val_loss,
                "dice": dice,
                "iou": iou,
                "accuracy": acc,
                "per_class": per_class
            }
            with open(os.path.join(output_dir, "last_metrics.json"), "w") as f:
                json.dump(latest_metrics, f, indent=4)
            logger.info(f"  [Latest] Model updated at epoch {epoch}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))
                
                # Save latest best metrics
                with open(os.path.join(output_dir, "best_metrics.json"), "w") as f:
                    json.dump(latest_metrics, f, indent=4)
                logger.success(f"Best model saved to {output_dir}")

            early_stopping(val_loss)
            if early_stopping.early_stop:
                logger.warning(f"Early stopping triggered at epoch {epoch}")
                break
        
        # Clean up memory after each epoch
        torch.cuda.empty_cache()
        gc.collect()

if __name__ == "__main__":
    main()
