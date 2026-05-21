"""SAM3 same-image grape 보강.

전제: 사용자가 grape_*.jpg 50장에 grape 박스 1개씩 그림 (labelImg에서).

흐름:
  각 grape 이미지마다:
    1. 사용자가 그린 grape 박스 1개를 exemplar로 SAM3에 줌
    2. SAM3가 같은 이미지에서 추가 grape 후보 detect
    3. 사용자 박스와 겹치지 않는 (IoU<0.5) 후보만 새 grape 박스로 추가
    4. labels/*.txt 업데이트

출력:
  docs/figures/sam3_grape_boost/<img>.png  (사용자박스 흰점선 + SAM3 추가 보라색)
  datasets/labeling/yolo_v1/labels/<img>.txt  (--apply-to-labels 시)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics.models.sam import SAM3SemanticPredictor

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
GRAPE_ID = 2


def read_yolo(p: Path, W: int, H: int):
    out = []
    if not p.exists():
        return out
    for ln in p.read_text().splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = parts
        cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        out.append((int(cls), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def write_yolo(p: Path, boxes, W: int, H: int):
    lines = []
    for cls, x1, y1, x2, y2 in boxes:
        cx = (x1 + x2) / 2 / W
        cy = (y1 + y2) / 2 / H
        w = (x2 - x1) / W
        h = (y2 - y1) / H
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    p.write_text("\n".join(lines))


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    aa = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    bb = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/kyle/omx_store_play/SAM3/sam3/sam3.pt")
    ap.add_argument("--images-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1/images")
    ap.add_argument("--labels-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1/labels")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/docs/figures/sam3_grape_boost")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou-suppress", type=float, default=0.5,
                    help="이 이상 IoU면 사용자 박스와 중복으로 보고 제외")
    ap.add_argument("--apply-to-labels", action="store_true")
    args = ap.parse_args()

    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[init] loading SAM3 from {args.weights}")
    overrides = dict(conf=args.conf, task="segment", mode="predict",
                     model=args.weights, half=True, save=False, verbose=False)
    predictor = SAM3SemanticPredictor(overrides=overrides)

    grape_imgs = sorted(images_dir.glob("grape_*.jpg"))
    n_processed = 0
    n_user_only = 0
    n_added = 0
    n_skipped = 0

    for img_path in grape_imgs:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            W, H = im.size
        existing = read_yolo(lbl_path, W, H)
        user_grape = [b[1:] for b in existing if b[0] == GRAPE_ID]
        if not user_grape:
            n_skipped += 1
            continue

        # SAM3 exemplar — 사용자 grape 박스
        predictor.set_image(str(img_path))
        try:
            results = predictor(bboxes=[list(b) for b in user_grape])
        except Exception as e:
            print(f"  {img_path.name}: ERROR {e}")
            continue
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            n_user_only += 1
            new_boxes_for_label = list(existing)
        else:
            sam3_boxes = r.boxes.xyxy.cpu().numpy().tolist()
            sam3_scores = r.boxes.conf.cpu().numpy().tolist()
            # 사용자 박스랑 IoU 큰 건 제외
            kept_new = []
            for box, sc in zip(sam3_boxes, sam3_scores):
                if any(iou(box, ub) >= args.iou_suppress for ub in user_grape):
                    continue
                # 너무 작거나 큰 박스 제외
                bw, bh = box[2] - box[0], box[3] - box[1]
                if bw < 10 or bh < 10:
                    continue
                if bw * bh > 0.5 * W * H:
                    continue
                kept_new.append((box, sc))
            # 시각화
            fig, ax = plt.subplots(1, 1, figsize=(8, 6))
            ax.imshow(Image.open(img_path))
            for ub in user_grape:
                x1, y1, x2, y2 = ub
                ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                               linewidth=2, edgecolor="white",
                                               facecolor="none", linestyle=":"))
            for box, sc in kept_new:
                x1, y1, x2, y2 = box
                ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                               linewidth=2, edgecolor="#7209b7",
                                               facecolor="none"))
                ax.text(x1, max(y1-4, 0), f"grape:{sc:.2f}",
                        color="white", fontsize=8,
                        bbox=dict(facecolor="#7209b7", alpha=0.85, pad=1, edgecolor="none"))
            ax.set_title(f"{img_path.name}  user={len(user_grape)} + SAM3-added={len(kept_new)}",
                         fontsize=10)
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / f"{img_path.stem}.png", dpi=110, bbox_inches="tight")
            plt.close(fig)

            # labels 업데이트 데이터 준비
            new_boxes_for_label = list(existing)
            for box, _ in kept_new:
                new_boxes_for_label.append((GRAPE_ID, *box))
            n_added += len(kept_new)

        if args.apply_to_labels:
            write_yolo(lbl_path, new_boxes_for_label, W, H)

        n_processed += 1
        if n_processed % 10 == 0:
            print(f"  [{n_processed}] {img_path.name}: user={len(user_grape)} + added"
                  f"={len(kept_new) if r.boxes is not None and len(r.boxes) else 0}")

    print(f"\n[done] processed: {n_processed}")
    print(f"  skipped (no user grape box): {n_skipped}")
    print(f"  total new grape boxes added by SAM3: {n_added}")
    if args.apply_to_labels:
        print(f"  labels updated in {labels_dir}")
    else:
        print(f"  DRY RUN — pass --apply-to-labels to update labels")


if __name__ == "__main__":
    main()
