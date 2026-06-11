# Cervical Cancer Cell Classification with EfficientNet-B6

Fine-tuned EfficientNet-B6 for 5-class cervical cell classification on the SIPaKMeD dataset, achieving **95.75% accuracy** and **95.73% weighted F1** — surpassing prior benchmarks including the original paper's reported results.

---

## Results

| Model | Accuracy | F1 Score |
|---|---|---|
| AlexNet | 0.7909 | 0.8025 |
| VGG13 | 0.8649 | 0.8760 |
| ResNet50 | 0.8484 | 0.8594 |
| EfficientNet-B2 | 0.8962 | 0.9066 |
| EfficientNet-B4 | 0.8926 | 0.8960 |
| EfficientNet-B6 (Paper) | 0.8995 | 0.9074 |
| **EfficientNet-B6 (Ours)** | **0.9575** | **0.9573** |

---

## Dataset

**SIPaKMeD** — the largest publicly available cervical cancer cell image dataset.

- **Source:** Kaggle (`prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed`)
- **Classes (5):** Dyskeratotic, Koilocytotic, Metaplastic, Parabasal, Superficial-Intermediate
- **Image formats:** BMP, PNG, JPG, JPEG, TIF, TIFF
- **Split:** 70% train / 15% val / 15% test (stratified)

---

## Methodology

### Model Architecture
- **Backbone:** EfficientNet-B6 (ImageNet pretrained)
- **Classifier head:** `Dropout(0.5)` → `Linear(in_features, 5)`
- Full network fine-tuned end-to-end

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Weight decay | 1e-4 |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |
| Loss | CrossEntropyLoss (label smoothing=0.1) |
| Epochs | 50 |
| Batch size | 32 |
| Image size | 224×224 |

### Data Augmentation (Training)
- Resize to 256×256 → Random crop to 224×224
- Random horizontal & vertical flip
- Random rotation (±30°)
- Color jitter (brightness, contrast, saturation, hue)
- ImageNet normalization

---

## Requirements

```
torch
torchvision
scikit-learn
pandas
matplotlib
seaborn
Pillow
numpy
```

This notebook is designed to run on **Kaggle** (GPU environment recommended).

---

## Usage

1. Open the notebook on Kaggle with GPU accelerator enabled.
2. Attach the SIPaKMeD dataset from Kaggle Datasets.
3. Run all cells in order — data loading, preprocessing, model definition, training, and evaluation.
4. Best model checkpoint is saved to `/kaggle/working/best_efficientnet_b6.pth`.
5. Outputs include a confusion matrix (`confusion_matrix.png`) and a model comparison bar chart (`comparison_table.png`).

---

## Outputs

- `best_efficientnet_b6.pth` — saved model weights (best validation accuracy)
- `confusion_matrix.png` — test set confusion matrix heatmap
- `comparison_table.png` — accuracy & F1 comparison across CNN baselines
