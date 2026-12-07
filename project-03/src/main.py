"""
Main entry point for Phase 1: EuroSAT data preparation, EDA, and preprocessing pipeline.
"""

import os

os.environ["KERAS_BACKEND"] = "torch"

from data_loader import (
    download_and_split_data,
    create_datasets,
    create_dataloaders,
)
from eda import (
    plot_class_distribution,
    plot_random_sample,
    plot_one_image_per_class,
    check_size_and_mode_consistency,
    check_integrity,
    compute_color_histograms,
    plot_color_distributions,
    plot_most_similar_pairs,
    analyze_image_characteristics,
)
from preprocessing import get_transforms


def main():
    """Run the complete Phase 1 workflow: download/split, EDA, preprocessing, and DataLoaders."""
    # 1. Download and split the dataset into train / val / test partitions.
    download_and_split_data()

    # 2. Exploratory data analysis and validation.
    classes = plot_class_distribution()
    plot_random_sample()
    plot_one_image_per_class()
    check_size_and_mode_consistency()
    check_integrity()
    hists, dists, bins = compute_color_histograms(classes)
    plot_color_distributions(classes, hists, BINS=bins)
    plot_most_similar_pairs(dists)
    analyze_image_characteristics(classes)

    # 3. Build preprocessing transforms, datasets, and batched DataLoaders.
    train_transform, eval_transform = get_transforms()
    train, test, val = create_datasets(train_transform, eval_transform)
    train_loader, val_loader, test_loader = create_dataloaders(train, val, test)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    main()
