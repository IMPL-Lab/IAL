"""Frozen DINOv2 ViT image encoder with a light trainable neck.

Drop-in replacement for ``SwiftNetResNet`` in the IAL segmentors: ``forward`` takes the
ImageNet-normalised camera images ``(N, 3, H, W)`` and returns a list with ONE feature map of
``out_channels`` channels (the segmentors resize it to the input resolution before sampling
it at the projected LiDAR points, so its stride is free).

Why frozen: the image trunk is the part of the model that sees the largest appearance shift
between source and target (day->night, sunny->rain, Boston->Singapore). A frozen foundation
model cannot over-fit its features to the source appearance; only the small neck is trained.
"""

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmdet3d.registry import MODELS

from .dinov2 import DinoVisionTransformerRaw

_ARCH = dict(
    vits14=dict(embed_dim=384, depth=12, num_heads=6),
    vitb14=dict(embed_dim=768, depth=12, num_heads=12),
    vitl14=dict(embed_dim=1024, depth=24, num_heads=16),
)


def _gn(channels: int) -> nn.GroupNorm:
    # GroupNorm: no batch statistics, so nothing in the neck depends on the domain mix of a batch
    return nn.GroupNorm(32 if channels % 32 == 0 else 1, channels)


@MODELS.register_module()
class DinoV2FPN(BaseModule):
    """
    Args:
        arch: 'vits14' | 'vitb14' | 'vitl14'.
        checkpoint: DINOv2 backbone weights (e.g. ``dinov2_vitb14_pretrain.pth``). Loaded strictly.
        pretrain_img_size: image size the checkpoint's position embedding was trained at (518 for
            the official weights); it is interpolated to the actual token grid on the fly.
        out_indices: transformer blocks whose (normalised) patch tokens are fused.
        mid_channels / out_channels: neck width / output width.
        up_factor: bilinear up-sampling inside the neck (output stride = 14 / input_scale / up_factor).
        input_scale: resize factor applied to the images before the ViT (more tokens = finer
            features, cost grows quadratically).
        frozen: keep the ViT frozen and in eval mode (the neck is always trainable).
        fp16: run the frozen ViT under autocast on GPU.
    """

    def __init__(
        self,
        arch: str = 'vitb14',
        checkpoint: Optional[str] = None,
        pretrain_img_size: int = 518,
        out_indices: Sequence[int] = (2, 5, 8, 11),
        mid_channels: int = 256,
        out_channels: int = 128,
        up_factor: int = 2,
        input_scale: float = 1.0,
        frozen: bool = True,
        fp16: bool = True,
        init_cfg=None,
    ):
        super().__init__(init_cfg)
        assert arch in _ARCH, f'unknown arch {arch}'
        self.patch_size = 14
        self.out_indices = [int(i) for i in out_indices]
        self.up_factor = up_factor
        self.input_scale = input_scale
        self.frozen = frozen
        self.fp16 = fp16
        self.checkpoint = checkpoint

        self.vit = DinoVisionTransformerRaw(
            img_size=pretrain_img_size,
            patch_size=self.patch_size,
            mlp_ratio=4,
            ffn_layer='mlp',
            init_values=1.0,
            block_chunks=0,
            qkv_bias=True,
            proj_bias=True,
            ffn_bias=True,
            out_indices=self.out_indices,
            **_ARCH[arch],
        )
        embed_dim = _ARCH[arch]['embed_dim']

        self.laterals = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(embed_dim, mid_channels, 1, bias=False), _gn(mid_channels))
                for _ in self.out_indices
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
            _gn(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
            _gn(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.out_conv = nn.Conv2d(mid_channels, out_channels, 1)
        # zero start: a model whose other parts were trained with a different image encoder first sees
        # "no image feature" (the value points outside every camera get) instead of random features
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

        self._load_vit()
        if self.frozen:
            self._freeze_vit()

    # ------------------------------------------------------------------ weights
    def _load_vit(self):
        if not self.checkpoint:
            return
        state = torch.load(self.checkpoint, map_location='cpu')
        for key in ('state_dict', 'model', 'teacher'):
            if isinstance(state, dict) and key in state and isinstance(state[key], dict):
                state = state[key]
                break
        self.vit.load_state_dict(state, strict=True)

    def _freeze_vit(self):
        self.vit.eval()
        for param in self.vit.parameters():
            param.requires_grad = False

    def init_weights(self):
        # the Runner calls init_weights() after construction: make sure the pretrained ViT survives it
        super().init_weights()
        self._load_vit()
        if self.frozen:
            self._freeze_vit()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.vit.eval()
        return self

    # ------------------------------------------------------------------ forward
    def _vit_features(self, x):
        def run(inp):
            return self.vit.get_intermediate_layers(
                inp, n=self.out_indices, reshape=True, return_class_token=False, norm=True
            )

        if not self.frozen:
            return list(run(x))
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=self.fp16 and x.is_cuda):
                feats = run(x)
        return [f.float() for f in feats]

    def forward(self, x):
        assert (
            x.dim() == 4 and x.shape[1] == 3
        ), f'expects (N, 3, H, W) images, got {tuple(x.shape)}'
        H, W = x.shape[-2:]
        ps = self.patch_size
        # resize (not pad) to a multiple of the patch size: the feature map then covers exactly the
        # image, so resizing it back to (H, W) in the segmentor keeps pixel correspondences
        th = max(ps, int(math.ceil(H * self.input_scale / ps)) * ps)
        tw = max(ps, int(math.ceil(W * self.input_scale / ps)) * ps)
        if (th, tw) != (H, W):
            x = F.interpolate(x, size=(th, tw), mode='bilinear', align_corners=False)

        feats = self._vit_features(x)
        y = self.laterals[0](feats[0])
        for lateral, feat in zip(self.laterals[1:], feats[1:]):
            y = y + lateral(feat)
        y = self.fuse(y)
        if self.up_factor != 1:
            y = F.interpolate(y, scale_factor=self.up_factor, mode='bilinear', align_corners=False)
        y = self.out_conv(self.refine(y))
        return [y]
