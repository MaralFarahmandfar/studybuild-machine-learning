# Phase 3 — Experiment Log

Every experiment of Phase 3 (model optimization) in one place. Code: `src/model.py`, `src/train.py`. Notebook with the outputs: `notebooks/03_cnn_optimization.ipynb`. One row per experiment is also stored in `results/phase3_all_results.csv`.

## How to read the tables

- **Setup of every search experiment:** Adam, batch size 32, Phase 1 augmentation (not tuned), search seeds `42` and `43`, last-epoch weights.
- **Val. acc.** = mean of the **last 3 epochs**, averaged over the 2 seeds; **Std** = std over the seeds (2 seeds, so it is only a rough guide).
- **Gap** = train accuracy − validation accuracy (mean of the last 3 epochs).
- **Noise floor:** ≈ 0.45 points for 4,050 validation images, or the seed std if larger. A difference below it is reported as **within noise**. Ties are broken by the lower validation loss.
- Only runs with the **same number of epochs and the same callbacks** are compared with each other.
- All numbers are **validation** numbers. The test split is untouched until Phase 5.

## 1. Experiments at 23 epochs (the baseline's epoch budget)

Constant learning rate `0.001`, no callbacks. Reference: `baseline`.

| # | Experiment | Architecture (`src/model.py`) | What changed | Val. acc. | Std | Val. loss | Train acc. | Gap | Verdict |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `baseline` | `baseline_cnn` | nothing (Phase 2 network) | 93.29 % | 0.69 | 0.2168 | 94.96 % | +1.68 | reference |
| 2 | `dropout_dense` | `cnn_dropout_dense` | Dropout 0.5 before the output layer | 93.37 % | 0.05 | 0.2178 | 92.89 % | −0.48 | within noise |
| 3 | `dropout_conv` | `cnn_dropout_conv` | Dropout 0.25 after each pooling + 0.5 before the output | 91.97 % | 1.01 | 0.2533 | 90.28 % | −1.69 | worse |
| 4 | `batchnorm` | `cnn_bn` | BatchNorm after every convolution (before ReLU) | 91.29 % | 1.30 | 0.2644 | 93.08 % | +1.79 | worse |
| 5 | `gap_head` | `cnn_gap` | `GlobalAveragePooling2D` instead of `Flatten` (111,050 parameters) | 93.48 % | 0.03 | 0.1951 | 92.92 % | −0.56 | within noise, lowest loss |
| 6 | `gap_wide` | `cnn_gap_wide` | GAP head, filters 64-128-256 (405,002 parameters) | 94.73 % | 0.47 | 0.1614 | 94.40 % | −0.34 | better (at 23 epochs) |

**Reading:** Dropout and BatchNorm bring no gain here; the GAP head matches the baseline with about 10× fewer parameters. The negative gap of the GAP models hints at under-training (section 2). Dropout in the convolutional blocks and BatchNorm look worse partly because 23 epochs is short for them; this is a result for this setup (constant learning rate, 23 epochs), not a general verdict.

## 2. Training length of the GAP model (`Study_Epochs`, `cnn_gap`, 40 epochs, constant lr)

- The best smoothed epoch is the **last one (40)** and the curve is still rising: smoothed validation accuracy goes from about 93.4 % (epoch 23) to about 95.4 % (epoch 40).
- The train / validation gap stays near zero → the model is **under-trained, not overfitting**.
- At epoch 23 the 40-epoch curve (≈ 93.4 %) agrees with the independent 23-epoch run (93.5 %), which supports the constant-learning-rate assumption of `Study_Epochs`.
- Consequence: the 23-epoch comparisons are slightly biased against GAP, so the architecture comparison is repeated at an equal 40-epoch budget.

## 3. Equal budget: 40 epochs (constant lr, no callbacks)

Reference: `gap_head_e40`.

| # | Experiment | Architecture | Val. acc. | Std | Val. loss | Train acc. | Gap | Verdict |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 7 | `gap_head_e40` | `cnn_gap` | 95.21 % | 0.06 | 0.1482 | 95.36 % | +0.15 | reference |
| 8 | `gap_wide_e40` | `cnn_gap_wide` | 95.37 % | 0.10 | 0.1498 | 96.35 % | +0.98 | within noise (+0.16, floor ≈ 0.33) |

**Reading:** the wider network only learns faster; at an equal budget it has no better loss and a larger gap. `cnn_gap` was kept as the simpler architecture for the callbacks experiment.

## 4. Callbacks (up to 60 epochs)

`ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5)` + `EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=False)`; cache key `rlrop3_es8`.

| # | Experiment | Architecture | lr | Val. acc. | Std | Val. loss | Train acc. | Gap | Verdict vs `gap_head_e40` |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 9 | `gap_head_cb` | `cnn_gap` | 0.001 | 96.25 % | 0.53 | 0.1194 | 97.45 % | +1.20 | better (+1.04, floor ≈ 0.53) |

- Both seeds improved (seed 42: 95.25 % → 95.88 %; seed 43: 95.17 % → 96.63 %); validation loss fell in both (0.1486 → 0.1218 and 0.1478 → 0.1169).
- In this search run both seeds used all 60 epochs (`EarlyStopping` did not trigger; in the final runs it stopped after 49–58 epochs). `ReduceLROnPlateau` started to reduce the learning rate at epoch 18 (seed 42) and 29 (seed 43) and reached `1e-5` at epoch 54 and 59.
- After epoch 40 the learning rate is already below `1e-4` and the curve is nearly flat, so the gain comes mainly from the **learning-rate decay**. A 60-epoch constant-lr control run was not done.

## 5. Learning rate and last regularization checks (same callbacks)

Reference: `gap_head_cb` for rows 10–13 and `gap_wide_cb` (row 13) for rows 14–15.

| # | Experiment | Architecture | What changed | Val. acc. | Std | Val. loss | Train acc. | Gap | Verdict |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 10 | `gap_cb_lr0.002` | `cnn_gap` | `lr = 0.002` | 96.37 % | 0.32 | 0.1186 | 98.04 % | +1.67 | within noise |
| 11 | `gap_cb_lr0.0005` | `cnn_gap` | `lr = 0.0005` | 94.30 % | 1.50 | 0.1722 | 94.93 % | +0.63 | worse |
| 12 | `gap_dropout_cb` | `cnn_gap_dropout` | Dropout 0.3 before the output | 96.26 % | 0.54 | 0.1203 | 96.74 % | +0.47 | within noise |
| 13 | `gap_wide_cb` | `cnn_gap_wide` | filters 64-128-256 | 96.78 % | 0.02 | 0.1037 | 98.46 % | +1.68 | within noise (+0.53), lower loss |
| 14 | `gap_wide_cb_lr0.002` | `cnn_gap_wide` | `lr = 0.002` | 96.54 % | 0.29 | 0.1142 | 98.21 % | +1.67 | within noise of `gap_wide_cb` (−0.24) |
| 15 | `gap_wide_cb_lr0.0005` | `cnn_gap_wide` | `lr = 0.0005` | 96.71 % | 0.27 | 0.1108 | 97.63 % | +0.92 | within noise of `gap_wide_cb` (−0.07) |

**Reading:**
- `lr = 0.001` stays. On `cnn_gap`, `0.0005` is clearly worse and `0.002` is within noise and widens the gap. Because `cnn_gap_wide` was selected afterwards, the grid was repeated on it (rows 14–15): both `0.002` (−0.24 points) and `0.0005` (−0.07) are within noise of `0.001`, with a higher validation loss (0.1142 and 0.1108 versus 0.1037). So `0.001` is confirmed on the selected architecture, although the accuracy is flat around it (differences within noise).
- Dropout 0.3 shrinks the gap (+1.20 → +0.47) but changes neither accuracy nor loss.
- `gap_wide_cb` is within noise in accuracy (the +0.53 difference is about the size of the noise floor), but its validation loss is clearly lower and the two seeds agree almost exactly. By the tie-break rule it is selected. Cost: 405,002 parameters instead of 111,050 (still about 2.8× fewer than the baseline's 1,143,242) and a larger gap.
- Further combinations (for example wide + `lr = 0.002`) were deliberately not tried: every extra choice made on the validation set makes the numbers slightly more optimistic.

## 6. Selected configuration

`cnn_gap_wide` — Conv 64-128-256 (3×3, same, ReLU, MaxPool 2×2 after each) → `GlobalAveragePooling2D` → `Dense(128)` → `Dense(10, softmax)` · Adam, `lr = 0.001` · `ReduceLROnPlateau` + `EarlyStopping` as above · up to 60 epochs · batch size 32.

## 7. Final comparison (fresh seeds 100, 101, 102)

Same protocol for both models; the saved model is seed 100 (`models/final_model_cnn_gap_wide.keras`).

| Seed | Val. accuracy (last epoch) | Val. accuracy (mean of last 3 epochs) | Epochs run |
| :---: | :---: | :---: | :---: |
| 100 | `0.9677` | `0.9678` | `58` |
| 101 | `0.9681` | `0.9688` | `49` |
| 102 | `0.9689` | `0.9692` | `56` |
| **Mean ± std** | `0.9682 ± 0.0006` | `0.9686 ± 0.0007` | |

| Metric | Phase 2 baseline | Phase 3 final model | Difference |
| :--- | :---: | :---: | :---: |
| Val. accuracy, mean of last 3 epochs (3 seeds) | `0.9320 ± 0.0022` | `0.9686 ± 0.0007` | **+0.0366** (noise floor 0.0040) → **better** |
| Val. accuracy, saved model (seed 100) | `0.9269` | `0.9677` | +0.0408 |
| Macro F1, saved model | `0.9245` | ≈ `0.9665` | ≈ +0.0420 |
| Misclassified images, saved model | `296 / 4,050` | `131 / 4,050` | −165 |
| Parameters | 1,143,242 | 405,002 | −738,240 |

Per-class F1 (every class improves; largest gains for `PermanentCrop` +0.081 and `HerbaceousVegetation` +0.067) is in the README (Phase 3, section 6) and in `notebooks/03_cnn_optimization.ipynb`.

## 8. Limitations

- Validation scores only; settings were chosen on the validation split, so every number is slightly optimistic. The unbiased estimate comes from the test split in Phase 5.
- The search used 2 seeds per experiment; their std is a rough guide. The final comparison uses 3 fresh seeds.
- The effect of callbacks is mostly the learning-rate decay; extra epochs alone were not separated.
- Not run: Adagrad vs Adam on the selected architecture (optional), BatchNorm with a decaying learning rate, and a deeper variant (`gap_deep`, removed from the code: `gap_wide` showed that extra capacity does not help at 40 epochs). Augmentation was not tuned by design (it is part of the baseline).

<!-- phase5:start -->
## Phase 5: test set evaluation

| model | accuracy | precision | recall | f1 | errors | parameters |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline CNN | 0.9321 | 0.9320 | 0.9309 | 0.9311 | 275 | 1143242 |
| Improved CNN | 0.9654 | 0.9643 | 0.9649 | 0.9645 | 140 | 405002 |
| MobileNetV2 frozen | 0.9459 | 0.9440 | 0.9445 | 0.9441 | 219 | 2270794 |
| MobileNetV2 fine-tuned | 0.9605 | 0.9585 | 0.9594 | 0.9589 | 160 | 2270794 |

Precision, recall and F1 are macro averages. One model per approach (seed 100), 4050 test images.
Highest test macro F1: **Improved CNN** (0.9645).

Hardest class by F1: Baseline CNN: PermanentCrop (0.881), Improved CNN: Highway (0.944), MobileNetV2 frozen: Highway (0.897), MobileNetV2 fine-tuned: Highway (0.926).

### Most frequent mistakes

**Baseline CNN**

| true | predicted | count |
| --- | --- | --- |
| PermanentCrop | HerbaceousVegetation | 29 |
| River | Highway | 17 |
| AnnualCrop | PermanentCrop | 17 |
| Residential | Industrial | 15 |
| HerbaceousVegetation | PermanentCrop | 12 |

**Improved CNN**

| true | predicted | count |
| --- | --- | --- |
| PermanentCrop | HerbaceousVegetation | 11 |
| HerbaceousVegetation | PermanentCrop | 10 |
| River | Highway | 9 |
| Highway | River | 8 |
| AnnualCrop | PermanentCrop | 8 |

**MobileNetV2 frozen**

| true | predicted | count |
| --- | --- | --- |
| River | Highway | 23 |
| Highway | River | 18 |
| PermanentCrop | HerbaceousVegetation | 15 |
| AnnualCrop | PermanentCrop | 14 |
| HerbaceousVegetation | PermanentCrop | 11 |

**MobileNetV2 fine-tuned**

| true | predicted | count |
| --- | --- | --- |
| River | Highway | 15 |
| Highway | River | 15 |
| AnnualCrop | PermanentCrop | 10 |
| PermanentCrop | HerbaceousVegetation | 10 |
| HerbaceousVegetation | PermanentCrop | 9 |

### Observations

- Improved CNN achieved the best overall performance,
outperforming all other models in accuracy, precision, recall,
and F1-score while producing the fewest errors.
MobileNetV2 fine-tuned showed competitive results,
with a clear improvement over its frozen version.
Overall, Improved CNN offered the best balance between
classification performance and computational efficiency,
using considerably fewer parameters.

Per-class values: `results/per_class_metrics.csv`. Figures: `results/figures/test_*.png`.
<!-- phase5:end -->
