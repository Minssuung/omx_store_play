"""SAM2 자동 mask → YOLO bbox 시드 생성.

각 sampled 이미지에 SAM2 자동 모드를 돌리고, 적절한 크기의 mask들을 골라
YOLO 포맷 .txt 시드 파일을 만든다. 클래스는 임시로 0 (사용자가 labelImg에서 지정).

필터:
  - min_area: 너무 작은 mask (노이즈) 제거
  - max_area_ratio: 너무 큰 mask (트레이/배경) 제거
  - max_boxes_per_image: 한 이미지 최대 시드 박스 수

출력:
  <out-dir>/labels/{img_stem}.txt  (YOLO 포맷: class_id cx cy w h, normalized)
  <out-dir>/classes.txt
  <out-dir>/seed_summary.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import SAM

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]


def boxes_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    a_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    b_area = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = a_area + b_area - inter
    return inter / union if union > 0 else 0.0


def nms_boxes(boxes, iou_thr=0.7):
    """간단한 NMS — 큰 박스 우선."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    kept = []
    for b in boxes:
        if all(boxes_iou(b, k) < iou_thr for k in kept):
            kept.append(b)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1/images")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1")
    ap.add_argument("--model", default="sam2_b.pt")
    ap.add_argument("--min-area", type=int, default=500, help="min mask area (px)")
    ap.add_argument("--max-area-ratio", type=float, default=0.35,
                    help="max mask area / image area (배경/트레이 제거)")
    ap.add_argument("--max-boxes", type=int, default=10, help="이미지당 최대 시드 박스 수")
    ap.add_argument("--iou-thr", type=float, default=0.7, help="NMS IoU threshold")
    args = ap.parse_args()

    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    labels_dir = out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    # classes.txt
    (out_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    print(f"[init] classes: {CLASSES}")

    print(f"[init] loading SAM2 model: {args.model}")
    sam = SAM(args.model)

    image_paths = sorted(images_dir.glob("*.jpg"))
    print(f"[init] {len(image_paths)} images to process")

    summary_rows = []

    for i, img_path in enumerate(image_paths, 1):
        with Image.open(img_path) as im:
            W, H = im.size
        img_area = W * H

        results = sam(str(img_path), verbose=False)
        r = results[0]
        if r.masks is None or len(r.masks.data) == 0:
            print(f"  [{i}/{len(image_paths)}] {img_path.name}: 0 masks")
            (labels_dir / f"{img_path.stem}.txt").write_text("")
            summary_rows.append({"image": img_path.name, "raw_masks": 0, "kept": 0})
            continue

        masks = r.masks.data.cpu().numpy()  # (N, H, W)
        candidate_boxes = []
        for mask in masks:
            area = int(mask.sum())
            if area < args.min_area:
                continue
            if area > args.max_area_ratio * img_area:
                continue
            ys, xs = np.where(mask)
            if ys.size == 0:
                continue
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            # 최소 크기 (작은 점 같은 박스 제거)
            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue
            candidate_boxes.append((x1, y1, x2, y2))

        kept_boxes = nms_boxes(candidate_boxes, iou_thr=args.iou_thr)
        kept_boxes = kept_boxes[: args.max_boxes]

        # YOLO 포맷 .txt 작성
        lines = []
        for x1, y1, x2, y2 in kept_boxes:
            cx = (x1 + x2) / 2 / W
            cy = (y1 + y2) / 2 / H
            w = (x2 - x1) / W
            h = (y2 - y1) / H
            lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (labels_dir / f"{img_path.stem}.txt").write_text("\n".join(lines))

        summary_rows.append({
            "image": img_path.name,
            "raw_masks": len(masks),
            "kept": len(kept_boxes),
        })

        if i % 25 == 0 or i == len(image_paths):
            print(f"  [{i}/{len(image_paths)}] {img_path.name}: "
                  f"{len(masks)} raw → {len(kept_boxes)} kept")

    summary_path = out_dir / "seed_summary.csv"
    with summary_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "raw_masks", "kept"])
        w.writeheader()
        w.writerows(summary_rows)

    total_kept = sum(r["kept"] for r in summary_rows)
    avg = total_kept / max(1, len(summary_rows))
    print(f"[done] {len(summary_rows)} images, {total_kept} total seed boxes "
          f"(avg {avg:.1f}/image). labels: {labels_dir}")


if __name__ == "__main__":
    main()
