"""
Image normalization and data augmentation transforms.
"""

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import v2

from config import train_dir


class Preprocessor:
    """
    Compute normalization stats on the training split and build transforms.

    Mean and std are computed once (train split only, to prevent data leakage)
    and stored in ``self.mean`` and ``self.std``.
    """

    def __init__(self):
        self.mean, self.std = self._compute_mean_std()

    @staticmethod
    def _compute_mean_std():
        """Compute per-channel mean/std over the train split one image at a time."""
        paths = list(train_dir.glob("*/*.jpg"))
        if not paths:
            raise FileNotFoundError(
                f"No .jpg images found under {train_dir}. "
                "Run DatasetManager().download_and_split_data() first."
            )

        channel_sum = np.zeros(3, dtype=np.float64)
        channel_sq_sum = np.zeros(3, dtype=np.float64)
        n_pixels = 0

        for p in paths:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
            channel_sum += arr.sum(axis=(0, 1))
            channel_sq_sum += (arr ** 2).sum(axis=(0, 1))
            n_pixels += arr.shape[0] * arr.shape[1]

        mean = channel_sum / n_pixels
        std = np.sqrt(np.maximum(channel_sq_sum / n_pixels - mean ** 2, 0.0))
        return mean.tolist(), std.tolist()

    @staticmethod
    def _to_channels_last(x):
        """Convert a CHW image tensor to a plain HWC torch.Tensor (Keras channels-last)."""
        return x.as_subclass(torch.Tensor).permute(1, 2, 0)

    def get_transforms(self):
        """Return ``(train_transform, eval_transform)``; outputs are HWC float32 tensors."""
        # Stochastic augmentation exclusively during training.
        train_transform = v2.Compose([
            v2.ToImage(),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomChoice([v2.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
            v2.ColorJitter(brightness=0.2, contrast=0.2),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=self.mean, std=self.std),
            v2.Lambda(self._to_channels_last),
        ])

        # Deterministic preprocessing for validation and test.
        eval_transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=self.mean, std=self.std),
            v2.Lambda(self._to_channels_last),
        ])

        return train_transform, eval_transform