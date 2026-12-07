# 📂 Dataset Directory (`data/`)

This directory stores the **EuroSAT RGB** satellite imagery dataset, partitioned into `train/`, `val/`, and `test/` splits.

> **Note:** Raw image files are excluded from version control via `.gitignore`. Only this `README.md` is tracked in Git.

---

## 🛰️ Dataset Overview

- **Name:** EuroSAT (RGB version)
- **Total Images:** 27,000
- **Image Format:** `64 × 64` pixels, 3-channel `RGB` (`.jpg`)
- **Classes:** 10 land-use / land-cover categories
- **Pinned Archive Source:** [Zenodo Record 7711810](https://zenodo.org/records/7711810)
- **Original Repository:** [github.com/phelber/eurosat](https://github.com/phelber/eurosat)

---

## ⚙️ How to Populate This Folder

You do **not** need to download or extract the dataset manually. Running the Phase 1 pipeline from the **project root (`project-03/`)** automatically downloads the pinned Zenodo archive, extracts it, creates a reproducible stratified split (`SEED = 42`), and cleans up temporary files:

```bash
python src/main.py
```

If `data/train/`, `data/val/`, and `data/test/` already exist, the script skips downloading and reuses the existing partitions.

---

## 📁 Expected Directory Structure

```text
data/
├── train/          # 18,900 images (70%) — used for training & normalization stats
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
├── val/            #  4,050 images (15%) — used for model selection & tuning
│   └── <10 class folders>
├── test/           #  4,050 images (15%) — held out for final evaluation (Phase 5)
│   └── <10 class folders>
└── README.md
```

---

## 📊 Split Summary (70% / 15% / 15%)

| Class | Train (70%) | Val (15%) | Test (15%) | Total |
| :--- | :---: | :---: | :---: | :---: |
| `AnnualCrop` | 2,100 | 450 | 450 | 3,000 |
| `Forest` | 2,100 | 450 | 450 | 3,000 |
| `HerbaceousVegetation` | 2,100 | 450 | 450 | 3,000 |
| `Highway` | 1,750 | 375 | 375 | 2,500 |
| `Industrial` | 1,750 | 375 | 375 | 2,500 |
| `Pasture` | 1,400 | 300 | 300 | 2,000 |
| `PermanentCrop` | 1,750 | 375 | 375 | 2,500 |
| `Residential` | 2,100 | 450 | 450 | 3,000 |
| `River` | 1,750 | 375 | 375 | 2,500 |
| `SeaLake` | 2,100 | 450 | 450 | 3,000 |
| **Total** | **18,900** | **4,050** | **4,050** | **27,000** |

---

## 📚 Citation

> Patrick Helber, Benjamin Bischke, Andreas Dengel, and Damian Borth, *"EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification,"* IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (JSTARS), 2019.