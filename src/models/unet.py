import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_instance_norm=False, use_leaky_relu=False):
        super(ConvBlock, self).__init__()
        
        # Select Normalization
        norm_layer = nn.InstanceNorm2d(out_ch, affine=True) if use_instance_norm else nn.BatchNorm2d(out_ch)
        
        # Select Activation
        activation = nn.LeakyReLU(0.01, inplace=True) if use_leaky_relu else nn.ReLU(inplace=True)
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            norm_layer,
            activation,
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.InstanceNorm2d(out_ch, affine=True) if use_instance_norm else nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.01, inplace=True) if use_leaky_relu else nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class MultiTaskUNet(nn.Module):
    def __init__(self, in_channels=3, num_classes_seg=1, num_classes_cls=7, use_instance_norm=False, use_leaky_relu=False, deep_supervision=False, **kwargs):
        super(MultiTaskUNet, self).__init__()
        self.deep_supervision = deep_supervision
        
        # Encoder
        self.enc1 = ConvBlock(in_channels, 64, use_instance_norm, use_leaky_relu)
        self.enc2 = ConvBlock(64, 128, use_instance_norm, use_leaky_relu)
        self.enc3 = ConvBlock(128, 256, use_instance_norm, use_leaky_relu)
        self.enc4 = ConvBlock(256, 512, use_instance_norm, use_leaky_relu)
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024, use_instance_norm, use_leaky_relu)
        
        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(1024, 512, use_instance_norm, use_leaky_relu)
        
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(512, 256, use_instance_norm, use_leaky_relu)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(256, 128, use_instance_norm, use_leaky_relu)
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(128, 64, use_instance_norm, use_leaky_relu)
        
        # Final Segmentation Head
        self.seg_head = nn.Conv2d(64, num_classes_seg, kernel_size=1)
        
        # Deep Supervision Heads
        if self.deep_supervision:
            self.seg_head4 = nn.Conv2d(512, num_classes_seg, kernel_size=1)
            self.seg_head3 = nn.Conv2d(256, num_classes_seg, kernel_size=1)
            self.seg_head2 = nn.Conv2d(128, num_classes_seg, kernel_size=1)
        
        # Classification Head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.cls_head = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.01, inplace=True) if use_leaky_relu else nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes_cls)
        )

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e4))
        
        # Classifier output from bottleneck
        cls_feat = self.avgpool(b)
        cls_feat = torch.flatten(cls_feat, 1)
        cls_out = self.cls_head(cls_feat)
        
        # Decoder
        d4 = self.up4(b)
        d4 = torch.cat((d4, e4), dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        d3 = torch.cat((d3, e3), dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat((d2, e2), dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat((d1, e1), dim=1)
        d1 = self.dec1(d1)
        
        # Segmentation outputs
        seg_out = self.seg_head(d1)
        
        if self.deep_supervision:
            return [
                seg_out,                      # Full resolution (1024x1280)
                self.seg_head2(d2),           # 1/2 (512x640)
                self.seg_head3(d3),           # 1/4 (256x320)
                self.seg_head4(d4),           # 1/8 (128x160)
            ], cls_out
        
        return seg_out, cls_out

if __name__ == "__main__":
    # Test model
    model = MultiTaskUNet(in_channels=3, num_classes_seg=1, num_classes_cls=7)
    x = torch.randn(1, 3, 256, 256)
    seg, cls = model(x)
    print(f"Input: {x.shape}")
    print(f"Seg output: {seg.shape}")
    print(f"Cls output: {cls.shape}")
