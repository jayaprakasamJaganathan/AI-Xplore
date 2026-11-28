# Natural Scene Image Classification with Transfer Learning (CNN)

Convolutional Neural Network (CNN) image classification model built in PyTorch to classify natural scene images into six categories (`buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`) using transfer learning with a pretrained `ResNet-18` backbone.

## Overview

Training a CNN from scratch on small image collections struggles to learn generalizable visual filters. This project applies transfer learning with an ImageNet-pretrained `ResNet-18` model and compares it directly against a 3-layer CNN trained from scratch on the same stratified split of 114 natural scene images.

## Algorithm

* **Baseline (`SmallScratchCNN`)**: 3 convolutional blocks (`16 -> 32 -> 64` channels with `ReLU` and `MaxPool2d`), `AdaptiveAvgPool2d`, and a linear classifier head trained from random initialization for 15 epochs (`Adam`, `lr=1e-3`).
* **Transfer Learning (`ResNet-18`, `ResNet18_Weights.DEFAULT`)**:
  * **Stage 1 (Feature Extraction)**: Freeze all pretrained convolutional layers, replace `fc` with `Dropout(0.3) -> Linear(512, 6)` (`3,078` trainable parameters out of `11,179,590`), and train for 15 epochs (`Adam`, `lr=1e-3`).
  * **Stage 2 (Fine-Tuning)**: Unfreeze `layer4` + `fc` (`8,396,806` trainable parameters) and train for 8 epochs (`lr=1e-4` for `layer4`, `lr=5e-4` for `fc`), retaining whichever stage achieves higher validation accuracy.

## Datasets

114 RGB JPEG images (`150 x 150` resolution) organized into six category directories under `data/`:

* `buildings/`: 18 images
* `forest/`: 18 images
* `glacier/`: 18 images
* `mountain/`: 18 images
* `sea/`: 24 images
* `street/`: 18 images

## Implementation Details

* **Stratified splits**: 72 training (64%), 19 validation (16%), and 23 held-out test (20%) images (`random_state=42`).
* **Transforms**: Images resized to `224 x 224` and normalized with ImageNet mean (`[0.485, 0.456, 0.406]`) and standard deviation (`[0.229, 0.224, 0.225]`). Training images additionally receive random horizontal flips, `±10°` rotations, and mild color jitter.
* **Checkpoint selection**: Validation accuracy tracks best model weights across epochs and across both transfer learning stages; Stage 1 (`0.7895` val accuracy) outperformed Stage 2 (`0.7368` val accuracy) and was retained for final test evaluation.

## Results

| Model | Best Val Accuracy | Test Accuracy | Correct / Total |
|---|---:|---:|---:|
| Small Scratch CNN | 0.5263 | 0.3043 | 7 / 23 |
| ResNet-18 Transfer Learning | 0.7895 | 0.7826 | 18 / 23 |

Per-class test metrics for `ResNet-18` (macro F1 `0.7913`, weighted F1 `0.7809`):

| Category | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `buildings` | 0.6667 | 0.5000 | 0.5714 | 4 |
| `forest` | 1.0000 | 1.0000 | 1.0000 | 3 |
| `glacier` | 1.0000 | 0.7500 | 0.8571 | 4 |
| `mountain` | 0.7500 | 0.7500 | 0.7500 | 4 |
| `sea` | 0.6250 | 1.0000 | 0.7692 | 5 |
| `street` | 1.0000 | 0.6667 | 0.8000 | 3 |

## How to Run

```bash
cd code/notebooks
jupyter notebook
```

Open and run `cnn_scene_classification.ipynb`.

## Key Takeaways

1. Transfer learning (`0.7826` test accuracy) dramatically outperforms training a CNN from scratch (`0.3043`) when only ~12 training images per class are available.
2. Unfreezing `layer4` (8.4M parameters) on 72 training images quickly reaches `1.000` training accuracy but slightly degrades validation accuracy (`0.7368` vs `0.7895`), showing why frozen-backbone feature extraction is safer on tiny datasets.
3. Remaining errors occur on visually overlapping scenes (`glacier` vs `mountain`, `street` vs `buildings`, and coastal `buildings` vs `sea`).
