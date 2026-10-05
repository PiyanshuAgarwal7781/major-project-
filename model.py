r"""
model.py
========
Section 3: Novel Hybrid Architecture -- "Retinal-SwinNet".

Design (mode="hybrid", the paper model):
    Fundus Image
        |--------------------------------------------|
        v                                              v
    EfficientNet-B3 (local CNN branch)        Swin-Transformer (global branch)
    -> spatial feature map F_CNN               -> spatial token grid F_Swin
        |                                              |
        v                                              v
      1x1 Conv projection                     1x1 Conv projection
        \___________________  fused token dim (d) __________________/
                              |
                       Bidirectional Cross-Attention
                  (CNN tokens <-> Swin tokens, multi-head)
                              |
                    Global-Average-Pool + Concat
                         -> F_Fused in R^(B x 512)
                              |
                 Dropout(0.4) -> Linear(512,128) -> ReLU
                              |
                 Dropout(0.2) -> Linear(128, 4)
                              |
                     4-class logits

REVISED: `mode` selects an ablation variant so the paper can show what each
component contributes (layer names of the hybrid model are unchanged, so
old hybrid checkpoints still load):

    "hybrid"    : both branches + bidirectional cross-attention   (paper model)
    "concat"    : both branches, projected + pooled + concatenated (no attention)
    "cnn_only"  : EfficientNet-B3 branch only
    "swin_only" : Swin branch only
"""

import torch
import torch.nn as nn
import torchvision

VALID_MODES = ("hybrid", "concat", "cnn_only", "swin_only")


# --------------------------------------------------------------------- #
# Branch 1: CNN local feature extractor
# --------------------------------------------------------------------- #

class EfficientNetB3Branch(nn.Module):
    """Truncated EfficientNet-B3: returns the last conv feature map."""

    def __init__(self, pretrained: bool = True):
        super().__init__()

        weights = (
            torchvision.models.EfficientNet_B3_Weights.DEFAULT
            if pretrained else None
        )
        backbone = torchvision.models.efficientnet_b3(weights=weights)

        self.features = backbone.features
        self.out_channels = 1536

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, 1536, H', W')."""
        return self.features(x)


# --------------------------------------------------------------------- #
# Branch 2: Swin Transformer global contextual engine
# --------------------------------------------------------------------- #

class SwinTransformerBranch(nn.Module):
    """Truncated Swin backbone (swin_t / swin_b): returns final token grid."""

    def __init__(self, variant: str = "swin_t", pretrained: bool = True):
        super().__init__()

        if variant == "swin_t":
            weights = torchvision.models.Swin_T_Weights.DEFAULT if pretrained else None
            backbone = torchvision.models.swin_t(weights=weights)
            self.out_channels = 768
        elif variant == "swin_b":
            weights = torchvision.models.Swin_B_Weights.DEFAULT if pretrained else None
            backbone = torchvision.models.swin_b(weights=weights)
            self.out_channels = 1024
        else:
            raise ValueError(f"Unsupported swin variant: {variant}")

        self.features = backbone.features
        self.norm = backbone.norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.features(x)
        tokens = self.norm(tokens)
        # (B, H, W, C) -> (B, C, H, W)
        return tokens.permute(0, 3, 1, 2).contiguous()


# --------------------------------------------------------------------- #
# Fusion: Projection + Bidirectional Cross-Attention
# --------------------------------------------------------------------- #

class CrossAttentionFusion(nn.Module):
    """
    Projects CNN and Swin features into a shared dimension; CNN tokens
    attend to Swin tokens and vice-versa; results are pooled and
    concatenated into F_Fused in R^(B x fused_dim).
    """

    def __init__(
        self,
        cnn_channels: int,
        swin_channels: int,
        proj_dim: int = 256,
        fused_dim: int = 512,
        num_heads: int = 8,
    ):
        super().__init__()

        assert fused_dim == 2 * proj_dim, (
            "fused_dim must equal 2 * proj_dim since "
            "the two attended representations are concatenated."
        )

        self.cnn_proj = nn.Conv2d(cnn_channels, proj_dim, kernel_size=1)
        self.swin_proj = nn.Conv2d(swin_channels, proj_dim, kernel_size=1)

        self.cnn_to_swin_attn = nn.MultiheadAttention(
            embed_dim=proj_dim, num_heads=num_heads, batch_first=True
        )
        self.swin_to_cnn_attn = nn.MultiheadAttention(
            embed_dim=proj_dim, num_heads=num_heads, batch_first=True
        )

        self.cnn_norm = nn.LayerNorm(proj_dim)
        self.swin_norm = nn.LayerNorm(proj_dim)

    @staticmethod
    def _flatten(x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) -> (B, H*W, C)"""
        return x.flatten(2).transpose(1, 2)

    def forward(self, f_cnn: torch.Tensor, f_swin: torch.Tensor) -> torch.Tensor:
        cnn_tok = self._flatten(self.cnn_proj(f_cnn))
        swin_tok = self._flatten(self.swin_proj(f_swin))

        # CNN tokens query Swin tokens
        cnn_attended, _ = self.cnn_to_swin_attn(
            query=cnn_tok, key=swin_tok, value=swin_tok
        )
        cnn_attended = self.cnn_norm(cnn_attended + cnn_tok)

        # Swin tokens query CNN tokens
        swin_attended, _ = self.swin_to_cnn_attn(
            query=swin_tok, key=cnn_tok, value=cnn_tok
        )
        swin_attended = self.swin_norm(swin_attended + swin_tok)

        # Global average pooling + concat
        return torch.cat([cnn_attended.mean(dim=1), swin_attended.mean(dim=1)], dim=1)


class ConcatFusion(nn.Module):
    """
    Ablation: same projections / pooling / output size as CrossAttentionFusion
    but WITHOUT cross-attention. Shows whether the attention actually helps.
    """

    def __init__(
        self,
        cnn_channels: int,
        swin_channels: int,
        proj_dim: int = 256,
        fused_dim: int = 512,
    ):
        super().__init__()
        assert fused_dim == 2 * proj_dim

        self.cnn_proj = nn.Conv2d(cnn_channels, proj_dim, kernel_size=1)
        self.swin_proj = nn.Conv2d(swin_channels, proj_dim, kernel_size=1)
        self.cnn_norm = nn.LayerNorm(proj_dim)
        self.swin_norm = nn.LayerNorm(proj_dim)

    def forward(self, f_cnn: torch.Tensor, f_swin: torch.Tensor) -> torch.Tensor:
        c = self.cnn_norm(self.cnn_proj(f_cnn).mean(dim=(2, 3)))
        s = self.swin_norm(self.swin_proj(f_swin).mean(dim=(2, 3)))
        return torch.cat([c, s], dim=1)


class SingleBranchProjection(nn.Module):
    """Ablation head for one-branch models: 1x1 conv -> GAP -> LayerNorm -> fused_dim."""

    def __init__(self, in_channels: int, fused_dim: int = 512):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, fused_dim, kernel_size=1)
        self.norm = nn.LayerNorm(fused_dim)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(f).mean(dim=(2, 3)))


# --------------------------------------------------------------------- #
# Classifier head
# --------------------------------------------------------------------- #

class ClassifierHead(nn.Module):
    """Dropout(p1) -> Linear(in,hidden) -> ReLU -> Dropout(p2) -> Linear(hidden,classes)."""

    def __init__(
        self,
        in_dim: int = 512,
        hidden_dim: int = 128,
        num_classes: int = 4,
        p1: float = 0.4,
        p2: float = 0.2,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Dropout(p1),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --------------------------------------------------------------------- #
# Full Retinal-SwinNet model
# --------------------------------------------------------------------- #

class RetinalSwinNet(nn.Module):
    """
    Hybrid CNN-Swin Transformer for:
        Glaucoma / Cataracts / Diabetic Retinopathy / Normal

    `mode` picks the full model or one of the ablation variants
    (see module docstring).
    """

    def __init__(
        self,
        num_classes: int = 4,
        swin_variant: str = "swin_t",
        proj_dim: int = 256,
        fused_dim: int = 512,
        cross_attn_heads: int = 8,
        classifier_hidden_dim: int = 128,
        dropout_1: float = 0.4,
        dropout_2: float = 0.2,
        pretrained: bool = True,
        mode: str = "hybrid",
    ):
        super().__init__()

        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
        self.mode = mode

        use_cnn = mode in ("hybrid", "concat", "cnn_only")
        use_swin = mode in ("hybrid", "concat", "swin_only")

        self.cnn_branch = EfficientNetB3Branch(pretrained=pretrained) if use_cnn else None
        self.swin_branch = (
            SwinTransformerBranch(variant=swin_variant, pretrained=pretrained)
            if use_swin else None
        )

        self.fusion = None
        self.single_proj = None

        if mode == "hybrid":
            self.fusion = CrossAttentionFusion(
                cnn_channels=self.cnn_branch.out_channels,
                swin_channels=self.swin_branch.out_channels,
                proj_dim=proj_dim,
                fused_dim=fused_dim,
                num_heads=cross_attn_heads,
            )
        elif mode == "concat":
            self.fusion = ConcatFusion(
                cnn_channels=self.cnn_branch.out_channels,
                swin_channels=self.swin_branch.out_channels,
                proj_dim=proj_dim,
                fused_dim=fused_dim,
            )
        elif mode == "cnn_only":
            self.single_proj = SingleBranchProjection(self.cnn_branch.out_channels, fused_dim)
        else:  # swin_only
            self.single_proj = SingleBranchProjection(self.swin_branch.out_channels, fused_dim)

        self.classifier = ClassifierHead(
            in_dim=fused_dim,
            hidden_dim=classifier_hidden_dim,
            num_classes=num_classes,
            p1=dropout_1,
            p2=dropout_2,
        )

        # Cached feature maps for XAI
        self._last_cnn_feats = None
        self._last_swin_feats = None

    def forward(self, x: torch.Tensor, return_features: bool = False):
        f_cnn = self.cnn_branch(x) if self.cnn_branch is not None else None
        f_swin = self.swin_branch(x) if self.swin_branch is not None else None

        self._last_cnn_feats = f_cnn
        self._last_swin_feats = f_swin

        if self.fusion is not None:
            fused = self.fusion(f_cnn, f_swin)
        elif self.mode == "cnn_only":
            fused = self.single_proj(f_cnn)
        else:
            fused = self.single_proj(f_swin)

        logits = self.classifier(fused)

        if return_features:
            return logits, fused, f_cnn, f_swin
        return logits

    # ------------------------------------------------------------------ #
    def get_param_groups(self, lr_head: float, lr_backbone: float, weight_decay: float):
        """Pretrained backbones get the smaller LR; fusion/projection/classifier the larger."""
        backbone_params = []
        for branch in (self.cnn_branch, self.swin_branch):
            if branch is not None:
                backbone_params += list(branch.parameters())

        head_params = list(self.classifier.parameters())
        for module in (self.fusion, self.single_proj):
            if module is not None:
                head_params += list(module.parameters())

        return [
            {"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
        ]


# --------------------------------------------------------------------- #
# Model factory
# --------------------------------------------------------------------- #

def build_model(cfg) -> RetinalSwinNet:
    """Build Retinal-SwinNet (or an ablation variant) from Config."""
    return RetinalSwinNet(
        num_classes=cfg.num_classes,
        swin_variant=cfg.swin_backbone_name,
        proj_dim=cfg.fused_dim // 2,
        fused_dim=cfg.fused_dim,
        cross_attn_heads=cfg.cross_attn_heads,
        classifier_hidden_dim=cfg.classifier_hidden_dim,
        dropout_1=cfg.dropout_1,
        dropout_2=cfg.dropout_2,
        pretrained=True,
        mode=getattr(cfg, "model_mode", "hybrid"),
    )