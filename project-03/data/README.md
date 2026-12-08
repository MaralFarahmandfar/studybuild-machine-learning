# 📂 Dataset Directory (`data/`)

This directory stores the partitioned **EuroSAT (RGB)** satellite imagery dataset used across all phases of the project. Raw archives and split image folders are ignored by Git and generated automatically on the first pipeline run.

---

## 📋 Dataset Summary

- **Dataset:** EuroSAT — Sentinel-2 RGB Land-Use and Land-Cover Benchmark
- **Pinned Archive Source:** [Zenodo Record `7711810`](https://zenodo.org/records/7711810) (`EuroSAT_RGB.zip`)
- **Original Repository:** [github.com/phelber/eurosat](https://github.com/phelber/eurosat)
- **Reference Paper:** Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*
- **Total Samples:** `27,000` RGB JPEG images (`64 × 64 × 3`) across `10` classes

---

## 📁 Expected Directory Layout

Once prepared, this folder has the following structure:

```text
data/
├── train/                      # 18,900 images (70%) — used for model training & normalization stats
│   ├── AnnualCrop/
│   ├── Forest/
│   ├── HerbaceousVegetation/
│   ├── Highway/
│   ├── Industrial/
│   ├── Pasture/
│   ├── PermanentCrop/
│   ├── Residential/
│   ├── River/
│   └── SeaLake/
├── val/                        #  4,050 images (15%) — used for hyperparameter tuning & model selection
│   └── <10 class folders>/
├── test/                       #  4,050 images (15%) — held-out set for final Phase 5 evaluation
│   └── <10 class folders>/
└── README.md                   # This documentation file
```

---

## ⚙️ How to Populate This Folder

Run the Phase 1 pipeline from the **project root (`project-03/`)**:

```bash
python src/main.py
```

Or invoke the dataset manager directly in Python:

```python
from src.data_loader import DatasetManager

DatasetManager().download_and_split_data()
```

### Automated Preparation Workflow (`src/data_loader.py`)
1. **Integrity Check:** Verifies whether complete `train/`, `val/`, and `test/` splits (all 10 non-empty classes, 27,000 valid images) already exist; if so, skips downloading.
2. **Atomic Download:** Streams `EuroSAT_RGB.zip` from Zenodo into a temporary `.zip.part` file and swaps it into place with `os.replace` only after completion.
3. **Verified Extraction:** Extracts into `data/EuroSAT_RGB/` and writes a `.extract_ok` marker only if extraction succeeds.
4. **Stratified Split (`SEED = 42`):** Shuffles each class deterministically and copies files into `train/` (`70%`), `val/` (`15%`), and `test/` (`15%`).
5. **Post-Split Validation & Cleanup:** Re-validates all splits and deletes `EuroSAT_RGB.zip`, `EuroSAT_RGB/`, and `.extract_ok` once verified. If an interruption occurs at any stage, partial artifacts are removed automatically.

---

## 📊 Split & Class Distribution

Class indices (`0`–`9`) correspond to alphabetical directory order as loaded by `torchvision.datasets.ImageFolder`:

| Class Index | Class Name | Train (70%) | Val (15%) | Test (15%) | Total |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | `AnnualCrop` | 2,100 | 450 | 450 | 3,000 |
| `1` | `Forest` | 2,100 | 450 | 450 | 3,000 |
| `2` | `HerbaceousVegetation` | 2,100 | 450 | 450 | 3,000 |
| `3` | `Highway` | 1,750 | 375 | 375 | 2,500 |
| `4` | `Industrial` | 1,750 | 375 | 375 | 2,500 |
| `5` | `Pasture` | 1,400 | 300 | 300 | 2,000 |
| `6` | `PermanentCrop` | 1,750 | 375 | 375 | 2,500 |
| `7` | `Residential` | 2,100 | 450 | 450 | 3,000 |
| `8` | `River` | 1,750 | 375 | 375 | 2,500 |
| `9` | `SeaLake` | 2,100 | 450 | 450 | 3,000 |
| — | **Total** | **18,900** | **4,050** | **4,050** | **27,000** |

---

## 🔍 Image Specifications

- **Resolution:** `64 × 64` pixels
- **Color Space:** 3-channel `RGB` (`uint8` on disk; scaled and normalized to `float32` HWC tensors by `src/preprocessing.py`)
- **File Format:** `.jpg`
- **Data Integrity:** Verified via `src/eda.py` (`0` corrupt files, `0` blank images, and uniform `64 × 64` RGB dimensions across all partitions)