"""
Dataset downloading, splitting, and PyTorch DataLoader creation.
"""

import os
import random
import shutil
import zipfile
import requests
import torch
from torchvision import datasets
from torch.utils.data import DataLoader
from config import data, zip_path, src_dir, train_dir, val_dir, test_dir, URL


class DatasetManager:
    """
    Download EuroSAT RGB, split it into train/val/test (70/15/15) and validate the result.

    No directory is ever renamed (Windows refuses to rename a folder while an
    antivirus or indexer holds a handle on files inside it). Instead:
      - the archive is downloaded to a .part file and swapped in with os.replace;
      - extraction writes directly into data/ and a marker file is created only
        after it succeeds;
      - the split writes directly into train/val/test and is validated afterwards,
        with everything removed again if anything goes wrong.
    An interrupted run therefore never leaves something a later run could mistake
    for a complete dataset.
    """

    EXPECTED_NUM_CLASSES = 10
    EXPECTED_TOTAL_IMAGES = 27000
    TEST_RATIO = 0.15
    VAL_RATIO = 0.15
    SEED = 42
    IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

    def __init__(self):
        self.split_dirs = (train_dir, val_dir, test_dir)
        self.extract_marker = data / ".extract_ok"

    def _count_images(self, folder):
        """Count image files with supported extensions directly inside ``folder``."""
        return sum(
            1 for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in self.IMG_EXT
        )

    def _split_is_complete(self):
        """Check that train/val/test exist, share the same 10 non-empty class folders, and have the expected total."""
        for d in self.split_dirs:
            if not d.is_dir():
                return False, f"missing directory: {d}"

        class_sets = [{p.name for p in d.iterdir() if p.is_dir()} for d in self.split_dirs]
        if not (class_sets[0] == class_sets[1] == class_sets[2]):
            return False, "splits contain different class folders"
        if len(class_sets[0]) != self.EXPECTED_NUM_CLASSES:
            return False, f"expected {self.EXPECTED_NUM_CLASSES} classes, found {len(class_sets[0])}"

        total = 0
        for d in self.split_dirs:
            for cls in sorted(class_sets[0]):
                n = self._count_images(d / cls)
                if n == 0:
                    return False, f"empty class folder: {d / cls}"
                total += n
        if total != self.EXPECTED_TOTAL_IMAGES:
            return False, f"expected {self.EXPECTED_TOTAL_IMAGES} images, found {total}"
        return True, "ok"

    def _print_split_summary(self):
        """Print per-class and per-split image counts."""
        print("\nImages per class (full dataset)")
        for cls_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
            n_train = self._count_images(cls_dir)
            n_val = self._count_images(val_dir / cls_dir.name)
            n_test = self._count_images(test_dir / cls_dir.name)
            print(f"  {cls_dir.name}: {n_train + n_val + n_test}")

        total = 0
        for split in ("train", "val", "test"):
            print(f"\n[{split}]")
            split_total = 0
            for cls_dir in sorted(p for p in (data / split).iterdir() if p.is_dir()):
                n = self._count_images(cls_dir)
                print(f"  {cls_dir.name}: {n}")
                split_total += n
            print(f"  total: {split_total}")
            total += split_total
        print(f"\nAll images: {total}")

    def _download(self):
        """Download the archive to a .part file and swap it in only when finished."""
        print("Downloading EuroSAT_RGB.zip...")
        tmp_path = zip_path.with_suffix(".zip.part")
        try:
            with requests.get(URL, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB
                        f.write(chunk)
            os.replace(tmp_path, zip_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def _extract(self):
        """Extract straight into data/; the marker file is written only after success."""
        print("Extracting EuroSAT_RGB.zip...")
        self.extract_marker.unlink(missing_ok=True)
        shutil.rmtree(src_dir, ignore_errors=True)
        try:
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(data)
            if not src_dir.is_dir():
                raise RuntimeError(f"Archive did not contain the expected folder: {src_dir.name}")
            self.extract_marker.touch()
        except zipfile.BadZipFile:
            shutil.rmtree(src_dir, ignore_errors=True)
            zip_path.unlink(missing_ok=True)
            raise RuntimeError("Archive was corrupt and has been deleted. Re-run to download it again.")
        except BaseException:
            shutil.rmtree(src_dir, ignore_errors=True)
            raise

    def _split(self):
        """Split the raw data straight into train/val/test; clean up on any failure."""
        print("\nImages per class (before split):")
        for cls_path in sorted(p for p in src_dir.iterdir() if p.is_dir()):
            print(f"  {cls_path.name}: {self._count_images(cls_path)}")

        rng = random.Random(self.SEED)

        print("\nImages per class (after split):")
        try:
            for cls_path in sorted(p for p in src_dir.iterdir() if p.is_dir()):
                images = sorted(
                    f for f in cls_path.iterdir()
                    if f.is_file() and f.suffix.lower() in self.IMG_EXT
                )
                rng.shuffle(images)

                n_test = int(len(images) * self.TEST_RATIO)
                n_val = int(len(images) * self.VAL_RATIO)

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
        except BaseException:
            for d in self.split_dirs:
                shutil.rmtree(d, ignore_errors=True)
            raise

    def download_and_split_data(self):
        """Download, extract and split the dataset unless a complete split already exists."""
        ok, reason = self._split_is_complete()
        if ok:
            print("Train/val/test already exist and are complete, skipping download.")
            self._print_split_summary()
            return

        if any(d.exists() for d in self.split_dirs):
            print(f"Incomplete split detected ({reason}). Rebuilding...")
            for d in self.split_dirs:
                shutil.rmtree(d, ignore_errors=True)

        data.mkdir(parents=True, exist_ok=True)

        if not zip_path.exists() and not (self.extract_marker.exists() and src_dir.is_dir()):
            self._download()

        if not (self.extract_marker.exists() and src_dir.is_dir()):
            self._extract()

        self._split()

        # Final validation; only then delete the raw data.
        ok, reason = self._split_is_complete()
        if not ok:
            for d in self.split_dirs:
                shutil.rmtree(d, ignore_errors=True)
            self.extract_marker.unlink(missing_ok=True)
            shutil.rmtree(src_dir, ignore_errors=True)
            raise RuntimeError(f"Split validation failed: {reason}. Partial output removed; re-run.")

        zip_path.unlink(missing_ok=True)
        shutil.rmtree(src_dir, ignore_errors=True)
        self.extract_marker.unlink(missing_ok=True)
        print("Split done!")


def create_datasets(train_transform, eval_transform):
    """
    Create ImageFolder dataset objects for train, validation, and test splits.

    Parameters
    ----------
    train_transform : callable
        Transform pipeline applied to training images.
    eval_transform : callable
        Deterministic transform pipeline applied to validation and test images.

    Returns
    -------
    tuple
        A tuple ``(train, val, test)`` of ``torchvision.datasets.ImageFolder`` objects.
    """
    for split_dir in (train_dir, val_dir, test_dir):
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Directory not found: {split_dir}. "
                "Run DatasetManager().download_and_split_data() first."
            )

    # Create dataset objects with training augmentation and deterministic evaluation preprocessing.
    train = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val = datasets.ImageFolder(root=val_dir, transform=eval_transform)
    test = datasets.ImageFolder(root=test_dir, transform=eval_transform)

    return train, val, test


def create_dataloaders(train, val, test, batch_size=32 , seed = 42):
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
    batch_size : int, default=32
        Number of samples per batch.

    Returns
    -------
    tuple
        A tuple ``(train_loader, val_loader, test_loader)`` of ``DataLoader`` instances.
    """

    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    # Configure batched data loading, shuffling training samples while preserving evaluation order.
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True , generator = g)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)

    # Inspect the shape of a sample training batch.
    x, y = next(iter(train_loader))
    print(x.shape)

    return train_loader, val_loader, test_loader