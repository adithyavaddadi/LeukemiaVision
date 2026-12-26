"""
Colab T4 GPU Training & Evaluation Script for C-NMC 2019 (ALL vs HEM).

Trains BOTH:
  1. ResNet-50 (25 epochs: 3 frozen-backbone warmup + 22 unfrozen fine-tuning)
  2. EfficientNet-B0 (25 epochs: 3 frozen-backbone warmup + 22 unfrozen fine-tuning)

Zero Subject Leakage (verified from data/splits.csv):
  - Train: dev folds {1, 2, 3, 4} (6,936 images)
  - Val:   dev fold  {0}          (1,056 images) -> early stopping, model selection, temperature T
  - Test:  split == "test"        (2,090 images, 15 unseen subjects) -> evaluated ONCE at the end

Outputs:
  - checkpoints/resnet50_fold0_best.pt
  - checkpoints/efficientnet_b0_fold0_best.pt
  - models/production.onnx (winning model on Val Fold 0, dual-head)
  - models/classifier_weights.npy, models/classifier_bias.npy
  - models/production_metadata.json (activates temperature scaling in backend)
  - artifacts/colab_eval/results.json & train.log
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from training.dataset import CNMCDataset  # noqa: E402
from training.models import build_model  # noqa: E402

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def expected_calibration_error(y_true, y_prob, n_bins=10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob > lo) & (y_prob <= hi)
        if np.any(mask):
            ece += np.abs(np.mean(y_true[mask]) - np.mean(y_prob[mask])) * np.mean(mask)
    return float(ece)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    def nll(T: float) -> float:
        scaled = val_logits / T
        z = scaled - np.max(scaled, axis=1, keepdims=True)
        log_p = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(log_p[np.arange(len(val_labels)), val_labels]))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def compute_metrics(y_true, y_prob, threshold=0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "all_sensitivity": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "hem_specificity": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": float(expected_calibration_error(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),
        "counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    logits_all, labels_all = [], []
    for imgs, targets, _, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        logits_all.append(logits.cpu().numpy())
        labels_all.append(targets.numpy())
    return np.concatenate(logits_all, axis=0), np.concatenate(labels_all, axis=0)


def train_one_model(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    epochs: int = 25,
    warmup_epochs: int = 3,
    patience: int = 7,
    log_fn=print,
):
    is_scratch = model_name == "baseline_cnn"
    use_warmup = (not is_scratch) and (warmup_epochs > 0)
    log_fn(
        f"\n=== Training {model_name} ({epochs} epochs: "
        f"{f'{warmup_epochs} warmup + fine-tuning' if use_warmup else 'full training'}) ==="
    )
    torch.manual_seed(SEED)
    model = build_model(model_name, num_classes=2, pretrained=(not is_scratch), dropout=0.3).to(device)

    if use_warmup:
        if hasattr(model, "freeze_backbone"):
            model.freeze_backbone()
        elif hasattr(model, "cnn_backbone"):
            for p in model.cnn_backbone.parameters():
                p.requires_grad = False
        init_lr = 5e-4 if model_name == "cnn_transformer" else 1e-3
    else:
        init_lr = 1e-3

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=init_lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        if use_warmup and ep == warmup_epochs + 1:
            log_fn(f"  [Epoch {ep}] Unfreezing full backbone (lr=1e-4)")
            if hasattr(model, "unfreeze_all"):
                model.unfreeze_all()
            else:
                for p in model.parameters():
                    p.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - warmup_epochs)
            )

        model.train()
        tot_loss, seen = 0.0, 0
        for imgs, targets, _, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tot_loss += loss.item() * len(targets)
            seen += len(targets)
        scheduler.step()

        va_logits, va_y = predict_loader(model, val_loader, device)
        va_probs = softmax_np(va_logits)[:, 1]
        va_m = compute_metrics(va_y, va_probs, threshold=0.5)
        ep_s = round(time.time() - t0, 1)
        history.append({
            "epoch": ep,
            "train_loss": round(tot_loss / max(1, seen), 4),
            "val_acc": round(va_m["accuracy"], 4),
            "val_sens": round(va_m["all_sensitivity"], 4),
            "val_spec": round(va_m["hem_specificity"], 4),
            "val_auc": round(va_m["roc_auc"], 4),
            "seconds": ep_s,
        })
        log_fn(
            f"  Ep {ep:02d}/{epochs:02d} [{ep_s:5.1f}s] | tr_loss={tot_loss/max(1,seen):.4f} "
            f"| val_acc={va_m['accuracy']:.4f} | val_sens={va_m['all_sensitivity']:.4f} "
            f"| val_spec={va_m['hem_specificity']:.4f} | val_AUC={va_m['roc_auc']:.4f}"
        )

        if va_m["roc_auc"] > best_auc:
            best_auc = va_m["roc_auc"]
            best_epoch = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if ep > warmup_epochs and no_improve >= patience:
                log_fn(f"  Early stopping at epoch {ep} (best epoch={best_epoch}, val_AUC={best_auc:.4f})")
                break

    model.load_state_dict(best_state)
    ckpt_path = os.path.join(REPO_ROOT, "checkpoints", f"{model_name}_fold0_best.pt")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save({
        "model_name": model_name,
        "model_state_dict": best_state,
        "best_epoch": best_epoch,
        "best_val_auc": best_auc,
        "history": history,
    }, ckpt_path)
    log_fn(f"Saved best checkpoint: {ckpt_path} (best_epoch={best_epoch}, val_AUC={best_auc:.4f})")
    return model.cpu(), history, best_auc


def export_dual_head_onnx(model, model_name: str, out_path: str):
    class Wrapper(nn.Module):
        def __init__(self, m, name):
            super().__init__()
            self.m = m
            self.name = name

        def forward(self, x):
            if self.name == "efficientnet_b0":
                feat = self.m.features(x)
                pooled = self.m.avgpool(feat)
                logits = self.m.classifier(torch.flatten(pooled, 1))
                return logits, feat
            elif self.name == "resnet50":
                x = self.m.relu(self.m.bn1(self.m.conv1(x)))
                x = self.m.maxpool(x)
                feat = self.m.layer4(self.m.layer3(self.m.layer2(self.m.layer1(x))))
                pooled = self.m.avgpool(feat)
                logits = self.m.fc(torch.flatten(pooled, 1))
                return logits, feat
            elif self.name == "baseline_cnn":
                feat = self.m.features(x)
                pooled = self.m.gap(feat)
                logits = self.m.classifier(torch.flatten(pooled, 1))
                return logits, feat
            elif self.name == "cnn_transformer":
                return self.m(x, return_feature_maps=True)
            raise ValueError(f"Unsupported model: {self.name}")

    for stale in (out_path, out_path + ".data"):
        if os.path.exists(stale):
            os.remove(stale)

    model = model.cpu().eval()
    w = Wrapper(model, model_name).cpu().eval()
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    batch_dim = torch.export.Dim("batch_size", min=1, max=64)
    torch.onnx.export(
        w,
        (dummy,),
        out_path,
        export_params=True,
        opset_version=18,
        input_names=["input"],
        output_names=["logits", "feature_map"],
        dynamic_shapes={"x": {0: batch_dim}},
        dynamo=True,
    )
    onnx.checker.check_model(onnx.load(out_path))

    # Save classifier head weights & bias for pure-NumPy Grad-CAM (GAP models)
    if model_name in ("efficientnet_b0", "baseline_cnn"):
        head = model.classifier
    elif model_name == "resnet50":
        head = model.fc
    else:
        head = None
    if head is not None:
        np.save(os.path.join(REPO_ROOT, "models", "classifier_weights.npy"), head.weight.detach().cpu().numpy())
        np.save(os.path.join(REPO_ROOT, "models", "classifier_bias.npy"), head.bias.detach().cpu().numpy())

    # Verify numerical parity (probabilities & logits)
    with torch.no_grad():
        pt_logits, _ = w(dummy)
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    ort_logits, _ = sess.run(None, {sess.get_inputs()[0].name: dummy.numpy()})
    logits_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
    probs_diff = float(np.max(np.abs(softmax_np(pt_logits.numpy()) - softmax_np(ort_logits))))
    print(f"[ONNX Parity] logits_max_diff={logits_diff:.2e} | probs_max_diff={probs_diff:.2e}")
    assert probs_diff < 0.02 and logits_diff < 0.1, f"ONNX parity failure: logits={logits_diff}, probs={probs_diff}"
    return round(os.path.getsize(out_path) / (1024 * 1024), 2), logits_diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-checkpoints", action="store_true", help="Reuse saved fold0 checkpoints when present")
    parser.add_argument(
        "--models",
        type=str,
        default="baseline_cnn,resnet50,efficientnet_b0,cnn_transformer",
        help="Comma-separated list of models to train/evaluate",
    )
    args = parser.parse_args()
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]

    out_dir = os.path.join(REPO_ROOT, "artifacts", "colab_eval")
    os.makedirs(out_dir, exist_ok=True)
    log_lines = []

    def log(msg: str):
        print(msg, flush=True)
        log_lines.append(msg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    splits_df = pd.read_csv(os.path.join(REPO_ROOT, "data", "splits.csv"))
    splits_df["image_path"] = splits_df["image_path"].apply(
        lambda p: p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)
    )

    # Filter out any corrupted/unreadable BMP files (e.g., subject_49/subject_67)
    def _is_valid_image(path: str) -> bool:
        try:
            with Image.open(path) as im:
                im.verify()
            return True
        except Exception:
            return False

    valid_mask = splits_df["image_path"].apply(_is_valid_image)
    n_bad = int((~valid_mask).sum())
    if n_bad > 0:
        log(f"Filtered out {n_bad} corrupted/unreadable images. Remaining valid: {int(valid_mask.sum())}")
        splits_df = splits_df[valid_mask].reset_index(drop=True)

    train_df = splits_df[(splits_df["split"] == "dev") & (splits_df["fold"] != 0)].reset_index(drop=True)
    val_df = splits_df[(splits_df["split"] == "dev") & (splits_df["fold"] == 0)].reset_index(drop=True)
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)

    assert set(train_df["subject_id"]).isdisjoint(set(test_df["subject_id"]))
    assert set(val_df["subject_id"]).isdisjoint(set(test_df["subject_id"]))
    log(f"Train: {len(train_df)} | Val Fold 0: {len(val_df)} | Locked Test: {len(test_df)} (0 subject overlap)")

    aug_cfg = {
        "horizontal_flip_prob": 0.5,
        "vertical_flip_prob": 0.5,
        "rotation_90_prob": 0.5,
        "affine_rotation_limit": 15,
        "brightness_contrast_prob": 0.3,
    }
    train_ds = CNMCDataset(train_df, img_size=224, is_train=True, augment_cfg=aug_cfg)
    val_ds = CNMCDataset(val_df, img_size=224, is_train=False)
    test_ds = CNMCDataset(test_df, img_size=224, is_train=False)

    num_workers = 2 if device.type == "cuda" else 0
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    y_tr = train_df["numeric_label"].values
    n0, n1 = max(1, int((y_tr == 0).sum())), max(1, int((y_tr == 1).sum()))
    class_weights = torch.tensor([len(y_tr) / (2.0 * n0), len(y_tr) / (2.0 * n1)], dtype=torch.float32)

    candidates = {}
    for m_name in model_list:
        ckpt_path = os.path.join(REPO_ROOT, "checkpoints", f"{m_name}_fold0_best.pt")
        if args.from_checkpoints and os.path.exists(ckpt_path):
            log(f"\n=== Loading saved checkpoint: {ckpt_path} ===")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = build_model(m_name, num_classes=2, pretrained=False, dropout=0.3)
            model.load_state_dict(ckpt["model_state_dict"])
            hist = ckpt.get("history", [])
        else:
            model, hist, _ = train_one_model(
                m_name, train_loader, val_loader, class_weights, device, epochs=25, warmup_epochs=3, patience=7, log_fn=log
            )
        va_logits, va_y = predict_loader(model.to(device), val_loader, device)
        T = fit_temperature(va_logits, va_y)
        va_probs_cal = softmax_np(va_logits / T)[:, 1]
        va_metrics = compute_metrics(va_y, va_probs_cal, threshold=0.5)
        candidates[m_name] = {
            "model": model.cpu(),
            "history": hist,
            "temperature": round(T, 4),
            "val_metrics": va_metrics,
        }
        log(f"[{m_name}] Val Fold 0 (T={T:.3f}): acc={va_metrics['accuracy']:.4f}, sens={va_metrics['all_sensitivity']:.4f}, auc={va_metrics['roc_auc']:.4f}")

    # Select winner strictly on Validation Fold 0 ROC-AUC
    winner_key = max(candidates.keys(), key=lambda k: candidates[k]["val_metrics"]["roc_auc"])
    winner = candidates[winner_key]
    log(f"\n=== Winner on Validation Fold 0: {winner_key} (AUC={winner['val_metrics']['roc_auc']:.4f}) ===")

    # Evaluate ALL models ONCE on locked test set for comparison, and export winner
    test_summary = {}
    for m_name, c in candidates.items():
        te_logits, te_y = predict_loader(c["model"].to(device), test_loader, device)
        te_probs = softmax_np(te_logits / c["temperature"])[:, 1]
        te_m = compute_metrics(te_y, te_probs, threshold=0.5)
        test_summary[m_name] = {
            "temperature": c["temperature"],
            "val_metrics_t050": c["val_metrics"],
            "test_metrics_t050": te_m,
        }
        log(
            f"[LOCKED TEST] {m_name}: acc={te_m['accuracy']:.4f}, sens={te_m['all_sensitivity']:.4f}, "
            f"spec={te_m['hem_specificity']:.4f}, prec={te_m['precision']:.4f}, "
            f"f1={te_m['f1_score']:.4f}, auc={te_m['roc_auc']:.4f}, cm={te_m['confusion_matrix']}"
        )

    prod_onnx = os.path.join(REPO_ROOT, "models", "production.onnx")
    size_mb, parity_diff = export_dual_head_onnx(winner["model"], winner_key, prod_onnx)
    log(f"Exported {winner_key} to {prod_onnx} ({size_mb} MB, parity_diff={parity_diff:.2e})")

    metadata = {
        "model_name": f"{winner_key} Dual-Head (ONNX)",
        "model_key": winner_key,
        "model_version": "4.0.0",
        "dataset": "C-NMC 2019",
        "train_images": len(train_df),
        "val_images": len(val_df),
        "test_images": len(test_df),
        "temperature": winner["temperature"],
        "default_threshold": 0.5,
        "uncertainty_band": [0.35, 0.65],
        "onnx_info": {"onnx_size_mb": size_mb, "logits_max_diff": parity_diff},
        "val_metrics_t050": test_summary[winner_key]["val_metrics_t050"],
        "test_metrics_t050": test_summary[winner_key]["test_metrics_t050"],
        "all_models_summary": test_summary,
    }
    with open(os.path.join(REPO_ROOT, "models", "production_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2)
    with open(os.path.join(out_dir, "train.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    log("Done! All artifacts saved.")


if __name__ == "__main__":
    main()
