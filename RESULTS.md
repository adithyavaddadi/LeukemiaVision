# LeukemiaVision — Verified 4-Model Results & Benchmark Report

**Dataset:** C-NMC 2019 (ISBI 2019 ALL Challenge, Hugging Face `dwb2023/cnmc-leukemia-2019`)  
**Validation Strategy:** Subject-disjoint split (`0` overlapping patients between dev and locked test)  
**Source of Truth:** `models/production_metadata.json` & `artifacts/colab_eval/results.json`

---

## 1. Colab T4 GPU 4-Model Benchmark (25 Epochs, Subject-Disjoint)

- **Split:** `7,134` train images (`dev` folds 1–4), `1,244` val images (`dev` fold 0), **`1,933` locked test images** (`15` unseen subjects, `0` subject overlap).
- **Training Setup:** `baseline_cnn` trained from scratch; `resnet50`, `efficientnet_b0`, and `cnn_transformer` trained with `3` frozen-backbone warmup epochs (`lr=1e-3` / `5e-4`) + unfrozen full fine-tuning (`lr=1e-4`, cosine LR, `AdamW`, class-weighted `CrossEntropyLoss`, early stopping `patience=7` on `val_AUC`).
- **Model Selection:** Winner chosen strictly on **Validation Fold 0 ROC-AUC** (`cnn_transformer`: `0.9360` > `efficientnet_b0`: `0.9355` > `resnet50`: `0.9323` > `baseline_cnn`: `0.8722`).

### Locked Test Metrics (`threshold = 0.50`, Temperature-Scaled)

| Model | Temp (`T`) | Accuracy | ALL Sensitivity | HEM Specificity | Precision | F1 Score | ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Hybrid CNN–Transformer** (`cnn_transformer`) | `2.679` | `92.50%` | `92.19%` | **`93.02%`** | **`95.73%`** | `93.93%` | **`0.9749`** | `[[666, 50], [95, 1122]]` | **Deployed (`production.onnx`)** |
| **EfficientNet-B0** (`efficientnet_b0`) | `3.198` | **`92.60%`** | `94.49%` | `89.39%` | `93.80%` | **`94.15%`** | `0.9704` | `[[640, 76], [67, 1150]]` | Saved checkpoint |
| **ResNet-50** (`resnet50`) | `2.864` | `88.72%` | **`97.12%`** | `74.44%` | `86.59%` | `91.56%` | `0.9541` | `[[533, 183], [35, 1182]]` | Saved checkpoint |
| **Baseline CNN** (`baseline_cnn`) | `3.073` | `63.58%` | `100.00%` | `1.68%` | `63.35%` | `77.57%` | `0.9117` | `[[12, 704], [0, 1217]]` | Saved checkpoint |

---

## 2. Deployment & Clinical Notice

- **Deployed ONNX Model:** `models/production.onnx` + `models/production.onnx.data` (`cnn_transformer` dual-head, temperature scaling active `T = 2.679`).
- **Clinical Notice:** Binary `ALL` vs `HEM` research screening prototype only; not a medical diagnosis and does not classify FAB `L1/L2/L3` subtypes.
