import torch
import torch.nn as nn
import torch.nn.functional as F

class MemoryEfficientSoftDiceLoss(nn.Module):
    def __init__(self, apply_nonlin: bool = True, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1e-6):
        """
        Standalone memory-efficient dice loss. 
        Calculates intersection without materializing large tensors.
        """
        super(MemoryEfficientSoftDiceLoss, self).__init__()
        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth

    def forward(self, x, y):
        if self.apply_nonlin:
            x = torch.sigmoid(x)

        # Ensure y is (B, 1, H, W)
        if y.ndim != x.ndim:
            y = y.view((y.shape[0], 1, *y.shape[1:]))

        # make everything shape (b, c, -1)
        axes = tuple(range(2, x.ndim))

        with torch.no_grad():
            if x.shape == y.shape:
                y_onehot = y.to(torch.float32)
            else:
                y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.float32)
                y_onehot.scatter_(1, y.long(), 1)

            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]
                
            sum_gt = y_onehot.sum(axes)

        if not self.do_bg:
            x = x[:, 1:]

        # These operations are memory efficient as they operate on fragments
        intersect = (x * y_onehot).sum(axes)
        sum_pred = x.sum(axes)

        if self.batch_dice:
            intersect = intersect.sum(0)
            sum_pred = sum_pred.sum(0)
            sum_gt = sum_gt.sum(0)

        dc = (2 * intersect + self.smooth) / (sum_gt + sum_pred + self.smooth).clamp_min(1e-8)
        return -dc.mean()

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        preds = torch.sigmoid(preds)
        preds = preds.view(-1)
        targets = targets.view(-1)
        intersection = (preds * targets).sum()
        dice = (2. * intersection + self.smooth) / (preds.sum() + targets.sum() + self.smooth)
        return 1 - dice

class DiceBCELoss(nn.Module):
    def __init__(self, weight_ce=1.0, weight_dice=1.0):
        super(DiceBCELoss, self).__init__()
        self.dice = MemoryEfficientSoftDiceLoss(apply_nonlin=True)
        self.bce = nn.BCEWithLogitsLoss()
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice

    def forward(self, preds, targets):
        dice_loss = self.dice(preds, targets)
        bce_loss = self.bce(preds, targets)
        return self.weight_ce * bce_loss + self.weight_dice * dice_loss

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, pos_weight=None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        # BCE with logits
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none', pos_weight=self.pos_weight)
        pt = torch.exp(-bce_loss)  # prevents nans when probability 0
        focal_loss = self.alpha * (1 - pt)**self.gamma * bce_loss
        return focal_loss.mean()

class SurfaceLoss(nn.Module):
    """
    Implementation of Boundary (Surface) Loss.
    Requires distance transform maps as input alongside ground truth.
    """
    def __init__(self):
        super(SurfaceLoss, self).__init__()

    def forward(self, probs, dist_maps):
        """
        probs: (B, 1, H, W) - network output after sigmoid
        dist_maps: (B, 1, H, W) - pre-computed distance transform
        """
        # Element-wise multiplication of probabilities and distance maps
        multipled = probs * dist_maps
        loss = multipled.mean()
        return loss

class MultiTaskLoss(nn.Module):
    def __init__(self, config):
        super(MultiTaskLoss, self).__init__()
        self.seg_criterion = DiceBCELoss()
        self.cls_criterion = nn.BCEWithLogitsLoss()
        self.surface_criterion = SurfaceLoss()
        self.config = config

    def forward(self, seg_preds, seg_targets, cls_preds, cls_targets, dist_maps=None):
        seg_loss = self.seg_criterion(seg_preds, seg_targets)
        cls_loss = self.cls_criterion(cls_preds, cls_targets)
        
        total_loss = (self.config['loss_weights']['segmentation'] * seg_loss + 
                      self.config['loss_weights']['classification'] * cls_loss)
        
        if dist_maps is not None and self.config['loss_weights'].get('boundary', 0) > 0:
            probs = torch.sigmoid(seg_preds)
            surf_loss = self.surface_criterion(probs, dist_maps)
            total_loss += self.config['loss_weights']['boundary'] * surf_loss
            
        return total_loss, seg_loss, cls_loss
