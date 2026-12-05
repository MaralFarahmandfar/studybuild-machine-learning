# EuroSAT – Land Cover Classification

A Deep Learning project for satellite image classification using Convolutional Neural Networks (CNN) and Transfer Learning.

## Project Overview

In this project, we aim to classify satellite images into 10 different land-use and land-cover categories using Deep Learning techniques.

We will implement and compare different approaches, including:

- CNN built from scratch
- Improved CNN architectures
- Transfer Learning using MobileNetV2

## Dataset

We use the RGB version of the EuroSAT dataset.

- Number of classes: 10
- Image size: 64 × 64
- Number of images: Approximately 27,000
- Channels: 3 (RGB)

Dataset source: [EuroSAT GitHub Repository](https://github.com/phelber/eurosat)

## Project Structure

```text
project-03/
├── data/
├── notebooks/
├── src/
├── results/
├── requirements.txt
└── README.md
```

## Models

1. CNN Baseline
2. Improved CNN
3. MobileNetV2 Transfer Learning

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
