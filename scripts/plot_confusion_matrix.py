"""사용자 GT vs 모델 예측 confusion matrix 시각화.

행: user GT class (+ background = 사용자 GT 없는데 모델만 예측)
열: model predicted class (+ background = 사용자 GT인데 모델 매칭 없음)
"""

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
LABELS = CLASSES + ["background"]

WEIGHTS = "/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt"
IMAGES_DIR = Path("/home/kyle/omx_store_play/datasets/labeling/yolo_v1/images")
USER_LABELS_DIR = Path("/home/kyle/omx_store_play/datasets/labeling/yolo_v1/labels_round3_backup_user_gt")
OUT_PATH = Path("/home/kyle/omx_store_play/docs/figures/round4_confusion_matrix.png")


def read_yolo(p, W, H):
    out = []
    if not p.exists(): return out
    for ln in p.read_text().splitlines():
        parts = ln.strip().split()
        if len(parts) != 5: continue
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
    return inter/(aa+bb-inter) if (aa+bb-inter)>0 else 0


print(f"[init] loading model")
model = YOLO(WEIGHTS)
img_paths = sorted(IMAGES_DIR.glob("*.jpg"))

# matrix[user_class][model_class]
N = len(LABELS)
mat = np.zeros((N, N), dtype=int)

for img_path in img_paths:
    with Image.open(img_path) as im: W, H = im.size
    user_boxes = read_yolo(USER_LABELS_DIR / f"{img_path.stem}.txt", W, H)
    r = model.predict(str(img_path), conf=0.30, iou=0.5, verbose=False)[0]
    if r.boxes is not None and len(r.boxes):
        mb_xyxy = r.boxes.xyxy.cpu().numpy().tolist()
        mb_cls = r.boxes.cls.cpu().numpy().astype(int).tolist()
        model_boxes = list(zip(mb_cls, mb_xyxy))
    else:
        model_boxes = []

    pairs = []
    for ui, ub in enumerate(user_boxes):
        for mi, (mc, mb) in enumerate(model_boxes):
            iou_val = iou(ub[1:], mb)
            if iou_val >= 0.5:
                pairs.append((iou_val, ui, mi))
    pairs.sort(reverse=True)
    matched_u, matched_m = set(), set()
    for iou_val, ui, mi in pairs:
        if ui in matched_u or mi in matched_m: continue
        matched_u.add(ui); matched_m.add(mi)
        uc = user_boxes[ui][0]; mc = model_boxes[mi][0]
        mat[uc][mc] += 1
    for ui in range(len(user_boxes)):
        if ui not in matched_u:
            mat[user_boxes[ui][0]][-1] += 1  # FN → background column
    for mi in range(len(model_boxes)):
        if mi not in matched_m:
            mat[-1][model_boxes[mi][0]] += 1  # FP → background row

print("Confusion matrix (user_class × model_class):")
print(f"{'':>12} " + " ".join(f"{c[:8]:>8}" for c in LABELS))
for i, uc in enumerate(LABELS):
    print(f"{uc[:11]:>11}  " + " ".join(f"{mat[i][j]:>8}" for j in range(N)))

# 시각화
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(mat, cmap="Blues")
ax.set_xticks(range(N), LABELS, rotation=45, ha="right")
ax.set_yticks(range(N), LABELS)
ax.set_xlabel("Model predicted class", fontsize=11)
ax.set_ylabel("User GT class", fontsize=11)
ax.set_title("Confusion Matrix — R4 model vs user labels (250 images)\n"
             "diagonal = TP, last col/row = unmatched (FN/FP)", fontsize=11)
for i in range(N):
    for j in range(N):
        v = mat[i][j]
        if v == 0: continue
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > 80 else "black", fontsize=10)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(OUT_PATH, dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"\n[done] saved: {OUT_PATH}")
