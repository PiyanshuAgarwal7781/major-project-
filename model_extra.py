"""
model_extra.py
==============
Extra backbones for the comparison table (ConvNeXt now; DINO / RETFound later).
Same recipe as swin_only: backbone -> norm -> 1x1 proj -> GAP -> LayerNorm
-> classifier head, so the comparison against the existing models is fair.

model.py is NOT modified. Use via train_extra.py / run_seeds_extra.py.
"""

import torch.nn as nn
import torchvision

from model import SingleBranchProjection, ClassifierHead

EXTRA_MODES = ("convnext_tiny",)


class ConvNeXtTinyBranch(nn.Module):
    """ConvNeXt-Tiny (ImageNet weights): returns the final feature map."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = torchvision.models.convnext_tiny(weights=weights)
        self.features = backbone.features
        self.norm = backbone.classifier[0]      # LayerNorm2d (same role as Swin's final norm)
        self.out_channels = 768

    def forward(self, x):
        return self.norm(self.features(x))      # (B, 768, H/32, W/32)


class ExtraNet(nn.Module):
    def __init__(self, mode, num_classes=4, fused_dim=512, hidden=128,
                 p1=0.4, p2=0.2, pretrained=True):
        super().__init__()
        if mode not in EXTRA_MODES:
            raise ValueError(f"mode must be one of {EXTRA_MODES}, got {mode!r}")
        self.mode = mode
        self.backbone = ConvNeXtTinyBranch(pretrained)
        self.single_proj = SingleBranchProjection(self.backbone.out_channels, fused_dim)
        self.classifier = ClassifierHead(fused_dim, hidden, num_classes, p1, p2)

    def forward(self, x, return_features=False):
        f = self.backbone(x)
        fused = self.single_proj(f)
        logits = self.classifier(fused)
        if return_features:
            return logits, fused, f, None
        return logits

    def get_param_groups(self, lr_head, lr_backbone, weight_decay):
        head = list(self.single_proj.parameters()) + list(self.classifier.parameters())
        return [
            {"params": list(self.backbone.parameters()), "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": head, "lr": lr_head, "weight_decay": weight_decay},
        ]


def build_model_extra(cfg):
    return ExtraNet(
        mode=cfg.model_mode,
        num_classes=cfg.num_classes,
        fused_dim=cfg.fused_dim,
        hidden=cfg.classifier_hidden_dim,
        p1=cfg.dropout_1,
        p2=cfg.dropout_2,
    )