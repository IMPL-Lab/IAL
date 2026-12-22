import math

import torch


class StudentImgStrongAug:
    """Strong augmentation of the student's target images in the mean teacher.

    It is applied to the batch tensor right before the student's forward on the pseudo-labelled target
    frames, i.e. after the teacher has predicted on the clean images. The LiDAR input and the pseudo label
    are untouched, so no geometry has to be kept in sync.

    Per frame:
      - with probability ``jitter_prob`` every camera gets its own contrast factor c ~ U(1-contrast,
        1+contrast) and brightness shift b ~ U(-brightness, brightness) (in units of the normalised image);
      - with probability ``mask_prob`` a ratio r ~ U(mask_ratio) of the ``mask_patch`` x ``mask_patch``
        blocks of every camera is set to zero, which is the dataset mean after normalisation
        (masked image consistency: the student has to use LiDAR and image context instead).

    Args:
        imgs passed to ``__call__``: Tensor (B, V, 3, H, W) or list of (V, 3, H, W), already normalised.
    """

    def __init__(
        self,
        mask_prob=0.7,
        mask_ratio=(0.2, 0.6),
        mask_patch=32,
        jitter_prob=0.8,
        brightness=0.4,
        contrast=0.4,
    ):
        self.mask_prob = mask_prob
        self.mask_ratio = mask_ratio
        self.mask_patch = int(mask_patch)
        self.jitter_prob = jitter_prob
        self.brightness = brightness
        self.contrast = contrast

    def __call__(self, imgs):
        if isinstance(imgs, (list, tuple)):
            return [self.augment(x) for x in imgs]
        return torch.stack([self.augment(x) for x in imgs], dim=0)

    @torch.no_grad()
    def augment(self, x):
        assert x.dim() == 4, f'expected (V, C, H, W), got {tuple(x.shape)}'
        num_views, _, height, width = x.shape
        x = x.clone()
        if torch.rand(()).item() < self.jitter_prob:
            contrast = (
                1.0 + (torch.rand(num_views, 1, 1, 1, device=x.device) * 2 - 1) * self.contrast
            )
            shift = (torch.rand(num_views, 1, 1, 1, device=x.device) * 2 - 1) * self.brightness
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) * contrast.to(x.dtype) + mean + shift.to(x.dtype)
        if torch.rand(()).item() < self.mask_prob:
            lo, hi = self.mask_ratio
            ratio = lo + (hi - lo) * torch.rand(()).item()
            grid_h, grid_w = math.ceil(height / self.mask_patch), math.ceil(width / self.mask_patch)
            keep = torch.rand(num_views, 1, grid_h, grid_w, device=x.device) >= ratio
            keep = keep.repeat_interleave(self.mask_patch, dim=2).repeat_interleave(
                self.mask_patch, dim=3
            )
            x = x * keep[..., :height, :width].to(x.dtype)
        return x
