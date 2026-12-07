"""
Image normalization and data augmentation transforms.
"""

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import v2

from config import train_dir


def get_transforms():
    """
    Compute training-set normalization stats and build train/eval transforms.

    Normalization mean and standard deviation are computed strictly on the
    training split to prevent data leakage. Output tensors are permuted from
    CHW to HWC to match Keras channels-last input expectations.

    Returns
    -------
    tuple
        A tuple ``(train_transform, eval_transform)`` of ``torchvision.transforms.v2.Compose`` pipelines.
    """
    # Compute normalization statistics from the training set only to prevent data leakage.
    imgs = np.stack([np.asarray(Image.open(p)) for p in train_dir.glob("*/*.jpg")]) / 255.0
    MEAN = imgs.mean(axis=(0, 1, 2)).tolist()
    STD  = imgs.std(axis=(0, 1, 2)).tolist()
    del imgs

    # Apply stochastic augmentation exclusively during training.
    train_transform = v2.Compose([
        v2.ToImage(),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.RandomChoice([v2.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=MEAN, std=STD),
        v2.Lambda(lambda x: x.as_subclass(torch.Tensor).permute(1, 2, 0)), # CHW -> HWC, Keras expects channels last
    ])

    # Keep validation and test preprocessing deterministic and consistent with training normalization.
    eval_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=MEAN, std=STD),
        v2.Lambda(lambda x: x.as_subclass(torch.Tensor).permute(1, 2, 0)),
    ])

    return train_transform, eval_transform
