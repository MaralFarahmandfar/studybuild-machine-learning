"""
Path and source configuration for the EuroSAT Land-Use Classification project.

"""

from pathlib import Path

# Define the root directory for dataset storage.
data = Path('../data')

# Define paths for the downloaded archive and extracted source dataset.
zip_path = data / "EuroSAT_RGB.zip"
src_dir = data / "EuroSAT_RGB"  # Raw extracted folder before dataset partitioning.

# Define destination directories for the training, validation, and test subsets.
train_dir = data / "train"
val_dir = data / "val"
test_dir = data / "test"

# Use a pinned Zenodo record to ensure a reproducible dataset source.
URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"

# Directory for saving generated EDA plots.
figures_dir = Path("../results") / "figures"
