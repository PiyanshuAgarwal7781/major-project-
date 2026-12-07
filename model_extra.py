"""
model_extra.py
==============
Extra backbones for the comparison table:
    convnext_tiny  : ConvNeXt-Tiny (ImageNet, torchvision)
    dinov2_vits14  : DINOv2 ViT-S/14 (self-supervised, torch.hub facebookresearch/dinov2)
    (RETFound will be added later)

Same recipe as swin_only for every model: backbone -> (norm) -> 1x1 proj
-> GAP -> LayerNorm -> classifier head, so the comparison is fair.

model.py is NOT modified. Use via train_extra.py / run_seeds_extra.py.
"""

import torch.nn as nn
import torch.nn.functional as F
import torchvision

from model import SingleBranchProjection, ClassifierHead

EXTRA_MODES = ("convnext_tiny", "dinov2_vits14")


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


class DINOv2ViTS14Branch(nn.Module):
    """
    DINOv2 ViT-S/14. The 300x300 input is resized to 224x224 inside the branch
    (patch size 14 -> 16x16 token grid). This loses nothing: preprocessing already
    squeezes every image to 224 before upscaling to 300.
    Returns the patch-token grid as (B, 384, 16, 16).
    """

    def __init__(self, pretrained: bool = True, input_size: int = 224):
        super().__init__()
        import torch
        self.vit = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14", pretrained=pretrained
        )
        self.input_size = input_size
        self.out_channels = 384

    def forward(self, x):
        x = F.interpolate(
            x, size=(self.input_size, self.input_size),
            mode="bilinear", align_corners=False, antialias=True,
        )
        feats = self.vit.forward_features(x)
        tokens = feats["x_norm_patchtokens"]            # (B, N, 384)
        b, n, c = tokens.shape
        g = int(n ** 0.5)
        return tokens.transpose(1, 2).reshape(b, c, g, g).contiguous()


def _make_branch(mode: str, pretrained: bool):
    if mode == "convnext_tiny":
        return ConvNeXtTinyBranch(pretrained)
    if mode == "dinov2_vits14":
        return DINOv2ViTS14Branch(pretrained)
    raise ValueError(f"mode must be one of {EXTRA_MODES}, got {mode!r}")


class ExtraNet(nn.Module):
    def __init__(self, mode, num_classes=4, fused_dim=512, hidden=128,
                 p1=0.4, p2=0.2, pretrained=True):
        super().__init__()
        if mode not in EXTRA_MODES:
            raise ValueError(f"mode must be one of {EXTRA_MODES}, got {mode!r}")
        self.mode = mode
        self.backbone = _make_branch(mode, pretrained)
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