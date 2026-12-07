"""
Dataset downloading, splitting, and PyTorch DataLoader creation.
"""

import random
import shutil
import zipfile
import requests
from torchvision import datasets
from torch.utils.data import DataLoader

from config import data, zip_path, src_dir, train_dir, val_dir, test_dir, URL


def download_and_split_data():
    """
    Download the EuroSAT RGB dataset and split it into train, val, and test partitions.

    If the train, val, and test directories already exist, downloads and splitting
    are skipped and existing per-class and per-split image counts are printed.
    Otherwise, the archive is downloaded from Zenodo, extracted, shuffled per class
    with a fixed seed, split into 70% train / 15% val / 15% test, and intermediate
    files are removed.
    """
    # Reuse existing dataset partitions to avoid unnecessary downloads and preprocessing.
    if train_dir.exists() and val_dir.exists() and test_dir.exists():
      print("Train/val/test already exist, skipping download.")

      print("\nImages per class (full dataset)")
      for cls_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        n_train = sum(1 for f in cls_dir.iterdir() if f.is_file())
        n_val = sum(1 for f in (val_dir / cls_dir.name).iterdir() if f.is_file())
        n_test = sum(1 for f in (test_dir / cls_dir.name).iterdir() if f.is_file())
        print(f"  {cls_dir.name}: {n_train + n_val + n_test}")

      # Report per-class and aggregate sample counts for each partition.
      total = 0
      for split in ("train", "val", "test"):
        print(f"\n[{split}]")
        split_total = 0
        for cls_dir in sorted(p for p in (data / split).iterdir() if p.is_dir()):
          n = sum(1 for f in cls_dir.iterdir() if f.is_file())
          print(f"  {cls_dir.name}: {n}")
          split_total += n
        print(f"  total: {split_total}")
        total += split_total
      print(f"\nAll images: {total}")

    else:
      data.mkdir(parents=True, exist_ok=True)

      if not zip_path.exists():
        print('Downloading EuroSAT_RGB.zip...')
        # Use a temporary file to prevent incomplete downloads from being treated as valid archives.
        tmp_path = zip_path.with_suffix(".zip.part")

        r = requests.get(URL, stream=True)
        r.raise_for_status()
        with open(tmp_path, 'wb') as f:
          for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB
            f.write(chunk)

        tmp_path.rename(zip_path)

      if not src_dir.exists():
        print('Extracting EuroSAT_RGB.zip...')
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
          zip_ref.extractall(data)

      print("\nImages per class (before split):")
      for cls_path in sorted(p for p in src_dir.iterdir() if p.is_dir()):
        print(f"  {cls_path.name}: {sum(1 for f in cls_path.iterdir() if f.is_file())}")

      # Define reproducible dataset partitioning parameters and supported image formats.
      TEST_RATIO = 0.15
      VAL_RATIO = 0.15
      SEED = 42
      IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
      random.seed(SEED)

      print("\nImages per class (after split):")
      # Apply a deterministic, per-class shuffle to preserve class representation across partitions.
      for cls_path in sorted(p for p in src_dir.iterdir() if p.is_dir()):
        images = sorted(f for f in cls_path.iterdir() if f.suffix.lower() in IMG_EXT)
        random.shuffle(images)

        n_test = int(len(images) * TEST_RATIO)
        n_val = int(len(images) * VAL_RATIO)

        splits = {
            "test":  images[:n_test],
            "val":   images[n_test:n_test + n_val],
            "train": images[n_test + n_val:],
        }

        for split_name, imgs in splits.items():
          out = data / split_name / cls_path.name
          out.mkdir(parents=True, exist_ok=True)
          for img in imgs:
            shutil.copy2(img, out / img.name)

        print(f"{cls_path.name}: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")

      # Clean up intermediate files after the dataset partitions have been created.
      zip_path.unlink()
      shutil.rmtree(src_dir)
      print("Split done!")


def create_datasets(train_transform, eval_transform):
    """
    Create ImageFolder dataset objects for train, test, and validation splits.

    Parameters
    ----------
    train_transform : callable
        Transform pipeline applied to training images.
    eval_transform : callable
        Deterministic transform pipeline applied to validation and test images.

    Returns
    -------
    tuple
        A tuple ``(train, test, val)`` of ``torchvision.datasets.ImageFolder`` objects.
    """
    # Create dataset objects with training augmentation and deterministic evaluation preprocessing.
    train = datasets.ImageFolder(root = train_dir, transform = train_transform)
    test = datasets.ImageFolder(root = test_dir, transform = eval_transform)
    val = datasets.ImageFolder(root = val_dir, transform = eval_transform)

    return train, test, val


def create_dataloaders(train, val, test):
    """
    Create PyTorch DataLoaders for training, validation, and test datasets.

    Parameters
    ----------
    train : torchvision.datasets.ImageFolder
        Training dataset.
    val : torchvision.datasets.ImageFolder
        Validation dataset.
    test : torchvision.datasets.ImageFolder
        Test dataset.

    Returns
    -------
    tuple
        A tuple ``(train_loader, val_loader, test_loader)`` of ``DataLoader`` instances.
    """
    # Configure batched data loading, shuffling training samples while preserving evaluation order.
    BATCH_SIZE = 32
    train_loader = DataLoader(train, batch_size=BATCH_SIZE , shuffle = True)
    val_loader = DataLoader(val, batch_size=BATCH_SIZE , shuffle = False)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE , shuffle = False)

    # Inspect the shape of a sample training batch.
    x , y = next(iter(train_loader))
    print(x.shape)

    return train_loader, val_loader, test_loader
