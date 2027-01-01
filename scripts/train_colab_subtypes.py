"""
Colab T4 GPU Training Script for 4-Class B-ALL Subtypes:
  Classes: Benign, Early Pre-B ALL, Pre-B ALL, Pro-B ALL
  Dataset: Kaggle `mehradaria/leukemia` (Taleqani Hospital, ~3,256 PBS images)

Outputs:
  - checkpoints/subtypes_best.pt
  - models/subtypes.onnx (+ models/subtypes.onnx.data if external)
  - models/subtypes_metadata.json
"""

import json
import os
import sys
import time
import glob

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
import torchvision.transforms as T

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from training.models import build_model  # noqa: E402
from training.preprocess import aspect_safe_pad_to_square  # noqa: E402

SEED = 42
CLASS_NAMES = ["Benign", "Early Pre-B", "Pre-B", "Pro-B"]


class SubtypeDataset(Dataset):
    def __init__(self, paths, labels, img_size=224, is_train=False):
        self.paths = paths
        self.labels = labels
        self.img_size = img_size
        self.is_train = is_train
        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = aspect_safe_pad_to_square(img)
        if self.is_train:
            if np.random.rand() < 0.5:
                img = TF.hflip(img)
            if np.random.rand() < 0.5:
                img = TF.vflip(img)
            if np.random.rand() < 0.5:
                img = TF.rotate(img, float(np.random.choice([90, 180, 270])))
        img = img.resize((self.img_size, self.img_size), Image.Resampling.BICUBIC)
        t = self.norm(TF.to_tensor(img))
        return t, torch.tensor(self.labels[idx], dtype=torch.long)


def find_images(root_dir: str):
    paths, labels = [], []
    for folder in glob.glob(os.path.join(root_dir, "**", "*"), recursive=True):
        if not os.path.isdir(folder):
            continue
        name = os.path.basename(folder).lower()
        cls_idx = None
        if "benign" in name:
            cls_idx = 0
        elif "early" in name:
            cls_idx = 1
        elif "pre" in name:
            cls_idx = 2
        elif "pro" in name:
            cls_idx = 3
        if cls_idx is None:
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            for p in glob.glob(os.path.join(folder, ext)):
                paths.append(p)
                labels.append(cls_idx)
    return np.array(paths), np.array(labels, dtype=np.int64)


def main():
    import kagglehub

    data_root = kagglehub.dataset_download("mehradaria/leukemia")
    print("Downloaded dataset to:", data_root)
    paths, labels = find_images(data_root)
    assert len(paths) > 0, f"No subtype images found under {data_root}"
    print("Found images:", len(paths), "Counts:", {CLASS_NAMES[i]: int((labels == i).sum()) for i in range(4)})

    # 70 / 15 / 15 stratified split
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr_idx, tmp_idx = next(sss1.split(paths, labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    va_rel, te_rel = next(sss2.split(paths[tmp_idx], labels[tmp_idx]))
    va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]

    train_loader = DataLoader(SubtypeDataset(paths[tr_idx], labels[tr_idx], is_train=True), batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(SubtypeDataset(paths[va_idx], labels[va_idx], is_train=False), batch_size=64, shuffle=False, num_workers=2)
    test_loader = DataLoader(SubtypeDataset(paths[te_idx], labels[te_idx], is_train=False), batch_size=64, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("cnn_transformer", num_classes=4, pretrained=True, dropout=0.3).to(device)
    for p in model.cnn_backbone.parameters():
        p.requires_grad = False

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

    best_acc, best_state = -1.0, None
    for ep in range(1, 21):
        if ep == 4:
            for p in model.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=17)

        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        vp, vy = [], []
        with torch.no_grad():
            for x, y in val_loader:
                vp.extend(torch.argmax(model(x.to(device)), dim=1).cpu().numpy())
                vy.extend(y.numpy())
        va_acc = accuracy_score(vy, vp)
        print(f"Ep {ep:02d}/20 | val_acc={va_acc:.4f}")
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    tp, ty = [], []
    with torch.no_grad():
        for x, y in test_loader:
            tp.extend(torch.argmax(model(x.to(device)), dim=1).cpu().numpy())
            ty.extend(y.numpy())

    test_acc = float(accuracy_score(ty, tp))
    test_f1 = float(f1_score(ty, tp, average="macro"))
    print(f"\n[TEST] Accuracy={test_acc:.4f} | Macro-F1={test_f1:.4f}")
    print(classification_report(ty, tp, target_names=CLASS_NAMES))

    os.makedirs(os.path.join(REPO_ROOT, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(REPO_ROOT, "models"), exist_ok=True)
    torch.save({"model_state_dict": best_state, "class_names": CLASS_NAMES}, os.path.join(REPO_ROOT, "checkpoints", "subtypes_best.pt"))

    # Export dual-head ONNX (logits + feature_map for Grad-CAM)
    class SubtypeWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x):
            return self.m(x, return_feature_maps=True)

    model = model.cpu().eval()
    wrapped = SubtypeWrapper(model).eval()
    dummy = torch.randn(1, 3, 224, 224)
    out_onnx = os.path.join(REPO_ROOT, "models", "subtypes.onnx")
    torch.onnx.export(wrapped, (dummy,), out_onnx, export_params=True, opset_version=18, input_names=["input"], output_names=["logits", "feature_map"], dynamo=True)
    onnx.checker.check_model(onnx.load(out_onnx))

    meta = {
        "model_key": "cnn_transformer_4class",
        "dataset": "Kaggle mehradaria/leukemia (Taleqani Hospital)",
        "class_names": CLASS_NAMES,
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "confusion_matrix": confusion_matrix(ty, tp).tolist(),
        "note": "Image-level split (patient IDs not provided in dataset).",
    }
    with open(os.path.join(REPO_ROOT, "models", "subtypes_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Saved models/subtypes.onnx & models/subtypes_metadata.json")


if __name__ == "__main__":
    main()
