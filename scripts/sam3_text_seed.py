"""SAM3 텍스트 prompt → YOLO bbox+class 시드 생성.

SAM3SemanticPredictor에 5클래스 텍스트 prompt를 주고 모든 instance를
한 번에 detect → YOLO 포맷 .txt (class_id 포함) 저장.

NMS / area 필터 / max-boxes로 노이즈 제어.
같은 박스 multi-label은 max conf 클래스만 유지.

출력:
  <out-dir>/labels/{stem}.txt
  <out-dir>/sam3_seed_summary.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image
from ultralytics.models.sam import SAM3SemanticPredictor

DEFAULT_CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
CLASSES = DEFAULT_CLASSES  # main()에서 --classes 인자로 override 가능


def class_to_sam3_text(cname: str) -> str:
    """클래스 식별자(underscore) → SAM3 자연어 prompt. 예: 'bell_button' → 'bell button'."""
    return cname.replace("_", " ")


def boxes_iou(a, b):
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


def nms_per_image(items, iou_thr=0.6):
    """items: list of (box, score, cls_id). 같은 위치 multi-label은 max conf만."""
    items = sorted(items, key=lambda x: -x[1])
    kept = []
    for it in items:
        if all(boxes_iou(it[0], k[0]) < iou_thr for k in kept):
            kept.append(it)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/kyle/omx_store_play/SAM3/sam3/sam3.pt")
    ap.add_argument("--images-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1/images")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou-thr", type=float, default=0.6)
    ap.add_argument("--min-area", type=int, default=400)
    ap.add_argument("--max-area-ratio", type=float, default=0.40)
    ap.add_argument("--max-boxes", type=int, default=12)
    ap.add_argument(
        "--classes",
        nargs="+",
        default=DEFAULT_CLASSES,
        help="라벨링 클래스 (순서가 class_id). 예: --classes strawberry broccoli grape kiwi pineapple bell_button",
    )
    ap.add_argument("--device", default="cuda", help="cuda 또는 cpu. ACT 학습 중이면 cpu")
    ap.add_argument("--start-class-id", type=int, default=0,
                    help="--classes의 첫 클래스가 매핑될 class_id. plate만 시드할 때 6 같이 사용")
    ap.add_argument("--skip-existing", action="store_true",
                    help="labels/<stem>.txt 이미 존재(비어있어도)하면 skip — 사용자 수동 라벨 보존")
    args = ap.parse_args()

    # CLI에서 받은 클래스 리스트 적용
    global CLASSES
    CLASSES = list(args.classes)

    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    labels_dir = out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n")

    print(f"[init] loading SAM3 from {args.weights}  device={args.device}")
    overrides = dict(
        conf=args.conf, task="segment", mode="predict",
        model=args.weights, half=(args.device != "cpu"), device=args.device,
        save=False, verbose=False,
    )
    predictor = SAM3SemanticPredictor(overrides=overrides)

    img_paths = sorted(images_dir.glob("*.jpg"))
    print(f"[init] {len(img_paths)} images")

    summary_rows = []
    skipped = 0
    for i, img_path in enumerate(img_paths, 1):
        out_txt = labels_dir / f"{img_path.stem}.txt"
        if args.skip_existing and out_txt.exists():
            skipped += 1
            continue
        with Image.open(img_path) as im:
            W, H = im.size
        img_area = W * H

        predictor.set_image(str(img_path))
        # underscore가 들어간 클래스 이름은 자연어로 변환 후 SAM3에 전달
        sam3_text = [class_to_sam3_text(c) for c in CLASSES]
        results = predictor(text=sam3_text)
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            (labels_dir / f"{img_path.stem}.txt").write_text("")
            summary_rows.append({"image": img_path.name, "raw": 0, "kept": 0,
                                 **{f"{c}_kept": 0 for c in CLASSES}})
            continue

        boxes_xyxy = r.boxes.xyxy.cpu().numpy().tolist()
        cls_ids = r.boxes.cls.cpu().numpy().astype(int).tolist()
        scores = r.boxes.conf.cpu().numpy().tolist()

        raw_items = []
        for box, cid, sc in zip(boxes_xyxy, cls_ids, scores):
            x1, y1, x2, y2 = box
            area = max(0, (x2 - x1)) * max(0, (y2 - y1))
            if area < args.min_area:
                continue
            if area > args.max_area_ratio * img_area:
                continue
            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue
            if cid >= len(CLASSES):
                continue
            raw_items.append((box, float(sc), int(cid)))

        # NMS — 같은 위치 multi-label은 max conf만
        kept = nms_per_image(raw_items, iou_thr=args.iou_thr)
        kept = kept[: args.max_boxes]

        lines = []
        per_class = {c: 0 for c in CLASSES}
        for box, sc, cid in kept:
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2 / W
            cy = (y1 + y2) / 2 / H
            w = (x2 - x1) / W
            h = (y2 - y1) / H
            lines.append(f"{cid + args.start_class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            per_class[CLASSES[cid]] += 1
        (labels_dir / f"{img_path.stem}.txt").write_text("\n".join(lines))

        summary_rows.append({
            "image": img_path.name,
            "raw": len(boxes_xyxy),
            "kept": len(kept),
            **{f"{c}_kept": per_class[c] for c in CLASSES},
        })

        if i % 25 == 0 or i == len(img_paths):
            print(f"  [{i}/{len(img_paths)}] {img_path.name}: "
                  f"raw {len(boxes_xyxy)} → kept {len(kept)}  "
                  f"per_class={per_class}")

    summary_path = out_dir / "sam3_seed_summary.csv"
    fieldnames = ["image", "raw", "kept"] + [f"{c}_kept" for c in CLASSES]
    with summary_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)

    total_kept = sum(r["kept"] for r in summary_rows)
    total_per = {c: sum(r[f"{c}_kept"] for r in summary_rows) for c in CLASSES}
    print(f"[done] {len(summary_rows)} images, total kept {total_kept} "
          f"(avg {total_kept/max(1,len(summary_rows)):.1f}/img)")
    print(f"[done] per-class totals: {total_per}")


if __name__ == "__main__":
    main()
