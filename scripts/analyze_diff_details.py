"""4장 차이 이미지의 정확한 diff 분석 + 큰 PNG 재생성.

각 이미지에서 사용자 GT 박스와 모델 박스의 차이를 텍스트로 출력 +
큰 PNG (dpi 200) 재생성.
"""

import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
CLASS_COLORS = {
    "strawberry": "#e63946", "broccoli": "#2a9d8f", "grape": "#7209b7",
    "kiwi": "#90be6d", "pineapple": "#f9c74f",
}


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
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    aa = max(0, ax2-ax1)*max(0, ay2-ay1)
    bb = max(0, bx2-bx1)*max(0, by2-by1)
    return inter/(aa+bb-inter) if (aa+bb-inter)>0 else 0


DIFF_IMAGES = [
    "strawberry_ep032_f00364",
    "strawberry_ep030_f00208",
    "strawberry_ep019_f00209",
    "grape_ep109_f00619",
]

WEIGHTS = "/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt"
IMAGES_DIR = Path("/home/kyle/omx_store_play/datasets/labeling/yolo_v1/images")
USER_LABELS_DIR = Path("/home/kyle/omx_store_play/datasets/labeling/yolo_v1/labels_round3_backup_user_gt")
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/round4_diff_detail")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"[init] loading model")
model = YOLO(WEIGHTS)

for stem in DIFF_IMAGES:
    img_path = IMAGES_DIR / f"{stem}.jpg"
    with Image.open(img_path) as im: W, H = im.size

    user_boxes = read_yolo(USER_LABELS_DIR / f"{stem}.txt", W, H)
    r = model.predict(str(img_path), conf=0.30, iou=0.5, verbose=False)[0]
    if r.boxes is not None and len(r.boxes):
        mb_xyxy = r.boxes.xyxy.cpu().numpy().tolist()
        mb_cls = r.boxes.cls.cpu().numpy().astype(int).tolist()
        mb_conf = r.boxes.conf.cpu().numpy().tolist()
        model_boxes = list(zip(mb_cls, mb_xyxy, mb_conf))
    else:
        model_boxes = []

    print(f"\n========== {stem} ==========")
    print(f"이미지 크기: {W}x{H}")
    print(f"\nUser GT 박스 ({len(user_boxes)}):")
    for i, (c, x1, y1, x2, y2) in enumerate(user_boxes):
        print(f"  {i}: {CLASSES[c]:<10} bbox=[{x1:>5.0f},{y1:>5.0f},{x2:>5.0f},{y2:>5.0f}] "
              f"size={x2-x1:.0f}x{y2-y1:.0f}")

    print(f"\nModel 예측 박스 ({len(model_boxes)}):")
    for i, (c, b, conf) in enumerate(model_boxes):
        x1, y1, x2, y2 = b
        print(f"  {i}: {CLASSES[c]:<10} bbox=[{x1:>5.0f},{y1:>5.0f},{x2:>5.0f},{y2:>5.0f}] "
              f"conf={conf:.2f}")

    # 매칭 분석
    print(f"\n차이 분석 (IoU>=0.5):")
    matched_u, matched_m = set(), set()
    pairs = []
    for ui, ub in enumerate(user_boxes):
        for mi, (mc, mb, _) in enumerate(model_boxes):
            iou_val = iou(ub[1:], mb)
            if iou_val >= 0.5:
                pairs.append((iou_val, ui, mi))
    pairs.sort(reverse=True)
    for iou_val, ui, mi in pairs:
        if ui in matched_u or mi in matched_m: continue
        matched_u.add(ui); matched_m.add(mi)
        uc = user_boxes[ui][0]; mc = model_boxes[mi][0]
        tag = "✓" if uc == mc else "✗ CLASS MISMATCH"
        print(f"  matched user[{ui}]={CLASSES[uc]} ↔ model[{mi}]={CLASSES[mc]} "
              f"(IoU={iou_val:.2f}) {tag}")
    for ui in range(len(user_boxes)):
        if ui not in matched_u:
            print(f"  ⚠ FN — user[{ui}]={CLASSES[user_boxes[ui][0]]} "
                  f"매칭 없음 (모델이 못 잡음)")
    for mi in range(len(model_boxes)):
        if mi not in matched_m:
            c, b, conf = model_boxes[mi]
            print(f"  ⚠ FP — model[{mi}]={CLASSES[c]} conf={conf:.2f} "
                  f"매칭 없음 (사용자 GT에 없음)")

    # 큰 PNG
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.imshow(Image.open(img_path))
    for ui, b in enumerate(user_boxes):
        cls, x1, y1, x2, y2 = b
        color = CLASS_COLORS[CLASSES[cls]]
        is_unmatched = ui not in matched_u
        ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                       linewidth=4 if is_unmatched else 2,
                                       edgecolor=color, facecolor="none",
                                       linestyle=":"))
        tag = " FN" if is_unmatched else ""
        ax.text(x1, max(y1-6, 0), f"GT:{CLASSES[cls]}{tag}",
                color="white", fontsize=14,
                bbox=dict(facecolor=color, alpha=0.9, pad=2))
    for mi, (c, b, conf) in enumerate(model_boxes):
        x1, y1, x2, y2 = b
        color = CLASS_COLORS[CLASSES[c]]
        is_unmatched = mi not in matched_m
        ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                       linewidth=4 if is_unmatched else 2,
                                       edgecolor=color, facecolor="none",
                                       linestyle="-"))
        tag = " FP" if is_unmatched else ""
        ax.text(x2-90, max(y1-6, 0), f"M:{CLASSES[c]}:{conf:.2f}{tag}",
                color="white", fontsize=14,
                bbox=dict(facecolor=color, alpha=0.9, pad=2))
    ax.set_title(f"{stem}.jpg\nDotted=user GT  Solid=model  Thick=mismatch (FN/FP)",
                 fontsize=14)
    ax.axis("off")
    fig.tight_layout()
    out_path = OUT_DIR / f"{stem}_large.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  PNG: {out_path}")
