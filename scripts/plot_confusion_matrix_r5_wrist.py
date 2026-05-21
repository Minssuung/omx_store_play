"""R5 wrist confusion matrix — train/val 분리.

R5는 wrist 250장 중 200장 train + 50장 val. 학습 데이터 평가는 낙관적이지만
시각화로 어디서 모델/사용자 의견이 다른지 확인 가능.
"""

from pathlib import Path
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
LABELS = CLASSES + ["background"]

WEIGHTS = "/home/kyle/omx_store_play/models/yolov8n_storeplay_r5/weights/best.pt"
IMAGES_DIR = Path("/home/kyle/omx_store_play/datasets/labeling/yolo_wrist_v1/images")
USER_LABELS_DIR = Path("/home/kyle/omx_store_play/datasets/labeling/yolo_wrist_v1/labels")
SPLIT_VAL_TXT = Path("/home/kyle/omx_store_play/datasets/labeling/yolo_combined_r5/val.txt")
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/r5_wrist_confusion")


def read_yolo(p, W, H):
    out = []
    if not p.exists():
        return out
    for ln in p.read_text().splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = parts
        cx, cy, w, h = float(cx)*W, float(cy)*H, float(w)*W, float(h)*H
        out.append((int(cls), cx-w/2, cy-h/2, cx+w/2, cy+h/2))
    return out


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    aa = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    return inter/(aa+bb-inter) if (aa+bb-inter) > 0 else 0


def add_to_matrix(mat, user_boxes, model_boxes):
    pairs = []
    for ui, ub in enumerate(user_boxes):
        for mi, (mc, mb) in enumerate(model_boxes):
            iou_val = iou(ub[1:], mb)
            if iou_val >= 0.5:
                pairs.append((iou_val, ui, mi))
    pairs.sort(reverse=True)
    matched_u, matched_m = set(), set()
    for iou_val, ui, mi in pairs:
        if ui in matched_u or mi in matched_m:
            continue
        matched_u.add(ui); matched_m.add(mi)
        uc = user_boxes[ui][0]; mc = model_boxes[mi][0]
        mat[uc][mc] += 1
    for ui in range(len(user_boxes)):
        if ui not in matched_u:
            mat[user_boxes[ui][0]][-1] += 1
    for mi in range(len(model_boxes)):
        if mi not in matched_m:
            mat[-1][model_boxes[mi][0]] += 1


def plot_matrix(mat, title, out_path):
    N = len(LABELS)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(N), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(N), LABELS)
    ax.set_xlabel("Model predicted class", fontsize=11)
    ax.set_ylabel("User GT class", fontsize=11)
    ax.set_title(title, fontsize=11)
    vmax = mat.max()
    for i in range(N):
        for j in range(N):
            v = mat[i][j]
            if v == 0:
                continue
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > vmax*0.5 else "black", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def print_mat(mat, header):
    print(f"\n{header}")
    print(f"{'':>12} " + " ".join(f"{c[:8]:>8}" for c in LABELS))
    for i, uc in enumerate(LABELS):
        print(f"{uc[:11]:>11}  " + " ".join(f"{mat[i][j]:>8}" for j in range(len(LABELS))))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    val_imgs = set()
    if SPLIT_VAL_TXT.exists():
        for ln in SPLIT_VAL_TXT.read_text().splitlines():
            p = Path(ln.strip())
            if "yolo_wrist_v1" in str(p):
                val_imgs.add(p.name)
    print(f"[init] {len(val_imgs)} wrist val images (from {SPLIT_VAL_TXT.name})")

    print(f"[init] loading R5 model")
    model = YOLO(WEIGHTS)
    img_paths = sorted(IMAGES_DIR.glob("*.jpg"))
    print(f"[init] {len(img_paths)} wrist images")

    N = len(LABELS)
    mat_all = np.zeros((N, N), dtype=int)
    mat_train = np.zeros((N, N), dtype=int)
    mat_val = np.zeros((N, N), dtype=int)

    for img_path in img_paths:
        with Image.open(img_path) as im:
            W, H = im.size
        user_boxes = read_yolo(USER_LABELS_DIR / f"{img_path.stem}.txt", W, H)
        r = model.predict(str(img_path), conf=0.30, iou=0.5, verbose=False)[0]
        if r.boxes is not None and len(r.boxes):
            mb_xyxy = r.boxes.xyxy.cpu().numpy().tolist()
            mb_cls = r.boxes.cls.cpu().numpy().astype(int).tolist()
            model_boxes = list(zip(mb_cls, mb_xyxy))
        else:
            model_boxes = []

        add_to_matrix(mat_all, user_boxes, model_boxes)
        if img_path.name in val_imgs:
            add_to_matrix(mat_val, user_boxes, model_boxes)
        else:
            add_to_matrix(mat_train, user_boxes, model_boxes)

    print_mat(mat_all, "=== ALL 250 (train 200 + val 50) ===")
    print_mat(mat_train, "=== TRAIN-only 200 (낙관적 — 모델이 본 데이터) ===")
    print_mat(mat_val,   "=== VAL-only 50 (실제 generalization) ===")

    plot_matrix(mat_all,
                "R5 wrist Confusion — ALL 250 (train+val)\ndiagonal=TP, last col/row=unmatched",
                OUT_DIR / "confusion_all.png")
    plot_matrix(mat_train,
                "R5 wrist Confusion — TRAIN-only 200 (학습 데이터 평가)\ndiagonal=TP, last col/row=unmatched",
                OUT_DIR / "confusion_train.png")
    plot_matrix(mat_val,
                "R5 wrist Confusion — VAL-only 50 (generalization)\ndiagonal=TP, last col/row=unmatched",
                OUT_DIR / "confusion_val.png")

    # 종합 P/R
    print("\n=== summary ===")
    for name, mat in [("ALL 250", mat_all), ("TRAIN 200", mat_train), ("VAL 50", mat_val)]:
        tp = sum(mat[i][i] for i in range(len(CLASSES)))
        fn = sum(mat[i][-1] for i in range(len(CLASSES)))  # user → background
        fp = sum(mat[-1][j] for j in range(len(CLASSES)))  # background → model
        # class mismatch: user_class != model_class (off-diagonal in CLASSES×CLASSES)
        mismatch = sum(mat[i][j] for i in range(len(CLASSES)) for j in range(len(CLASSES)) if i != j)
        p = tp / (tp + fp + mismatch) if (tp + fp + mismatch) > 0 else 0
        r = tp / (tp + fn + mismatch) if (tp + fn + mismatch) > 0 else 0
        print(f"  {name:<10}  TP={tp:>4}  FP={fp:>3}  FN={fn:>3}  mismatch={mismatch:>2}  P={p:.3f}  R={r:.3f}")

    print(f"\n[done] PNG → {OUT_DIR}")


if __name__ == "__main__":
    main()
