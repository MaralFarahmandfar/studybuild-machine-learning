"""
Exploratory data analysis, dataset validation, and visualization functions.
"""

import itertools
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from config import data, train_dir, figures_dir


def list_images(folder, pattern="*.jpg"):
    """Return image paths under ``folder`` or raise a clear error if none exist."""
    if not folder.exists():
        raise FileNotFoundError(
            f"Directory not found: {folder}. Run DatasetManager().download_and_split_data() first."
        )
    paths = list(folder.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No images matching '{pattern}' in {folder}.")
    return paths


def get_classes():
    """Return sorted class names from train_dir or raise a clear error."""
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Directory not found: {train_dir}. Run DatasetManager().download_and_split_data() first."
        )
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    if not classes:
        raise FileNotFoundError(f"No class folders found in {train_dir}.")
    return classes


def plot_class_distribution():
    """
    Plot a stacked bar chart of image counts per class across train, val, and test splits.

    Saves the figure to ``results/figures/class_distribution.png``.

    Returns
    -------
    list of str
        Sorted list of class directory names derived from the training split.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Retrieve class labels in a deterministic order and define the dataset partitions to visualize.
    classes = get_classes()
    splits = ("train", "val", "test")

    # Initialize cumulative counts for the stacked bar chart.
    bottom = np.zeros(len(classes))

    plt.figure(figsize=(12, 6))

    for split in splits:
        counts = np.array([len(list_images(data / split / c)) for c in classes])

        bars = plt.bar(classes, counts, bottom=bottom, label=split)

        plt.bar_label(bars, labels=[str(n) for n in counts], label_type="center", fontsize=8)

        # Accumulate partition counts to position subsequent bars correctly.
        bottom += counts

    # +20 y-offset tuned for class totals in the hundreds/thousands
    for i, total in enumerate(bottom):
        plt.text(i, total + 20, str(int(total)), ha="center", fontsize=9, fontweight="bold")

    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Number of images")
    plt.title("Images per class (train / val / test)")
    plt.legend()

    plt.tight_layout()
    plt.savefig(figures_dir / "class_distribution.png")
    plt.show()

    return classes


def plot_random_sample():
    """
    Visualize a single randomly sampled image along with its class and shape.

    Saves the figure to ``results/figures/random_sample.png``.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)

    image_path_list = list_images(train_dir, "*/*.jpg")
    random_image_path = random.choice(image_path_list)
    image_class = random_image_path.parent.stem

    with Image.open(random_image_path) as img:
        img_as_array = np.asarray(img)

    # Visualize a randomly sampled image and inspect its class label and dimensions.
    plt.figure(figsize=(10, 7))
    plt.imshow(img_as_array)
    plt.title(f"Image class: {image_class} | Image shape: {img_as_array.shape} -> [height, width, color_channels]")
    plt.axis(False)
    plt.savefig(figures_dir / "random_sample.png")
    plt.show()


def plot_one_image_per_class():
    """
    Display one random training image per class in a 2x5 grid.

    Saves the figure to ``results/figures/one_image_per_class.png``.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Derive deterministic class ordering from the training split.
    classes = get_classes()

    # Fixed 2x5 grid assumes 10 classes; extra classes are silently truncated by zip()
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))

    for ax, cls in zip(axes.flat, classes):
        img_path = random.choice(list_images(train_dir / cls))
        with Image.open(img_path) as img:
            img_arr = np.asarray(img)

        ax.imshow(img_arr)
        ax.set_title(f"{cls}\n{img_arr.shape}")
        ax.axis(False)

    plt.tight_layout()
    plt.savefig(figures_dir / "one_image_per_class.png")
    plt.show()


def check_size_and_mode_consistency():
    """
    Verify image dimension and color-mode consistency across train, val, and test splits.
    """
    # Verify image dimension and color-mode consistency across dataset partitions before batching.
    for split in ("train", "val", "test"):
        sizes = {}

        for p in list_images(data / split, "*/*.jpg"):
            with Image.open(p) as im:
                key = (im.size, im.mode)
                sizes[key] = sizes.get(key, 0) + 1

        print(split, sizes)


def check_integrity():
    """
    Validate all JPEG images for corruption, blank content, or unexpected size/mode.
    """
    # Collect files that fail integrity, content, or format validation.
    bad_files, blank_files, odd_files = [], [], []

    paths = [p for split in ("train", "val", "test") for p in list_images(data / split, "*/*.jpg")]

    for p in paths:
        try:
            with Image.open(p) as im:
                im.verify()

            with Image.open(p) as im:
                arr = np.asarray(im)

                if im.size != (64, 64) or im.mode != "RGB":
                    odd_files.append(p)

                if arr.std() < 1:
                    blank_files.append(p)

        except Exception:
            bad_files.append(p)

    # Summarize dataset validation results.
    print("corrupt:", len(bad_files))
    print("blank:  ", len(blank_files))
    print("odd size/mode:", len(odd_files))


def compute_color_histograms(classes):
    """
    Compute per-class normalized RGB histograms and pairwise Euclidean distances.

    Parameters
    ----------
    classes : list of str
        List of class directory names in the training split.

    Returns
    -------
    tuple
        A tuple ``(hists, dists, BINS)`` where ``hists`` maps class names to
        normalized RGB histogram arrays, ``dists`` is a list of ``(distance, cls_a, cls_b)``
        tuples, and ``BINS`` is the number of bins per color channel.
    """
    # Number of bins per color channel (the 0-255 range is split into 8 groups)
    BINS = 8

    # Compute normalized RGB histograms to compare color distributions across classes.
    hists = {}
    for cls in classes:
        h = np.zeros(3 * BINS)
        paths = list_images(train_dir / cls)

        for p in paths:
            with Image.open(p) as im:
                arr = np.asarray(im)

            for c in range(3):
                h[c*BINS:(c+1)*BINS] += np.histogram(arr[..., c], bins=BINS, range=(0, 256))[0]

        hists[cls] = h / h.sum()

    # Calculate pairwise Euclidean distances between class-level color histograms.
    dists = []
    for a, b in itertools.combinations(classes, 2):
        d = np.linalg.norm(hists[a] - hists[b])
        dists.append((d, a, b))

    # Identify class pairs with the most similar color distributions.
    for d, a, b in sorted(dists)[:5]:
        print(f"{a} <-> {b}: {d:.4f}")

    return hists, dists, BINS


def plot_color_distributions(classes, hists, BINS=8):
    """
    Plot RGB color distribution histograms for each class in a 2x5 grid.

    Saves the figure to ``results/figures/color_distributions.png``.

    Parameters
    ----------
    classes : list of str
        List of class directory names.
    hists : dict
        Mapping from class name to normalized RGB histogram array.
    BINS : int, default=8
        Number of histogram bins per channel.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Visualize class-level RGB color distributions.
    fig, axes = plt.subplots(2, 5, figsize=(16, 6))

    for ax, cls in zip(axes.flat, classes):
        h = hists[cls]
        x = np.arange(BINS)

        # Draw the three channels side by side inside each bin
        ax.bar(x, h[:BINS], width=0.25, color="r")
        ax.bar(x + 0.25, h[BINS:2*BINS], width=0.25, color="g")
        ax.bar(x + 0.5, h[2*BINS:], width=0.25, color="b")

        ax.set_title(cls)

    plt.tight_layout()
    plt.savefig(figures_dir / "color_distributions.png")
    plt.show()


def compare_classes(cls_a, cls_b, n=6, title=None, save_name=None):
    """
    Visually compare randomly sampled training images from two classes.

    Parameters
    ----------
    cls_a : str
        Name of the first class directory.
    cls_b : str
        Name of the second class directory.
    n : int, default=6
        Number of images to sample from each class.
    title : str, optional
        Optional title displayed above the figure.
    save_name : str, optional
        Filename used to save the figure inside ``results/figures/``.
        Defaults to ``compare_{cls_a}_vs_{cls_b}.png``.

    Notes
    -----
    Sampling is performed without replacement. Each invocation may
    produce a different set of images.

    Examples
    --------
    >>> compare_classes("Pasture", "River")
    >>> compare_classes("Highway", "River", n=4, title="Highway vs River")
    """
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 5.5))

    for row, cls in enumerate((cls_a, cls_b)):
        paths = random.sample(list_images(train_dir / cls), n)

        for ax, p in zip(axes[row], paths):
            with Image.open(p) as im:
                ax.imshow(np.asarray(im))
            ax.axis(False)

        axes[row][0].set_title(cls, loc="left", pad=8)

    if title:
        fig.suptitle(title, fontsize=14)

    plt.tight_layout(h_pad=2.5)
    filename = save_name or f"compare_{cls_a}_vs_{cls_b}.png"
    plt.savefig(figures_dir / filename)
    plt.show()


def plot_most_similar_pairs(dists):
    """Visually inspect and save the five most similar class pairs by RGB histogram distance.

    Parameters
    ----------
    dists : list of tuple
        List of ``(distance, cls_a, cls_b)`` tuples computed from class RGB histograms.
    """
    # Visually inspect the five most similar class pairs based on RGB histogram distance.
    for rank, (d, a, b) in enumerate(sorted(dists)[:5], start=1):
        compare_classes(
            a,
            b,
            title=f"Rank {rank}: {a} <-> {b} (distance = {d:.4f})",
            save_name=f"similar_pair_rank_{rank}_{a}_vs_{b}.png",
        )


def analyze_image_characteristics(classes):
    """
    Measure edge ratio, brightness, contrast, and sharpness per class and plot boxplots.

    Prints per-class mean statistics and saves the 2x2 boxplot figure to
    ``results/figures/image_characteristics.png``.

    Parameters
    ----------
    classes : list of str
        List of class directory names in the training split.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Store per-image feature measurements, grouped by class.
    edge_ratio, brightness, contrast, sharpness = {}, {}, {}, {}

    for cls in classes:
        e, b, c, s = [], [], [], []

        for p in list_images(train_dir / cls):
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"Could not read image: {p}")

            e.append((cv2.Canny(gray, 50, 150) > 0).mean())
            b.append(gray.mean())
            c.append(gray.std())
            s.append(cv2.Laplacian(gray, cv2.CV_64F).var())

        edge_ratio[cls], brightness[cls], contrast[cls], sharpness[cls] = e, b, c, s

    # Compare mean image characteristics across classes.
    print(f"{'class':22s}{'edge':>8s}{'bright':>9s}{'contrast':>10s}{'sharp':>10s}")
    for cls in classes:
        print(f"{cls:22s}{np.mean(edge_ratio[cls]):8.3f}{np.mean(brightness[cls]):9.1f}"
              f"{np.mean(contrast[cls]):10.1f}{np.mean(sharpness[cls]):10.1f}")

    # Compare feature distributions across classes to identify potential dataset inconsistencies.
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, (name, d) in zip(axes.flat, [("Edge ratio", edge_ratio),
                                          ("Brightness", brightness),
                                          ("Contrast", contrast),
                                          ("Sharpness", sharpness)]):
        ax.boxplot([d[c] for c in classes], tick_labels=classes)
        ax.set_title(name)
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(figures_dir / "image_characteristics.png")
    plt.show()