"""학습된 YOLOv8n으로 250장 자동 재라벨링.

Active Learning round 1 결과 적용:
  - 학습된 best.pt로 모든 이미지 inference
  - 결과를 YOLO .txt로 저장 (labels/ 덮어쓰기 또는 별도 디렉토리)
  - PNG preview 생성 (검수용)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
CLASS_COLORS = {
    "strawberry": "#e63946",
    "broccoli": "#2a9d8f",
    "grape": "#7209b7",
    "kiwi": "#90be6d",
    "pineapple": "#f9c74f",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/kyle/omx_store_play/models/yolov8n_storeplay/weights/best.pt")
    ap.add_argument("--images-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1/images")
    ap.add_argument("--labels-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1/labels")
    ap.add_argument("--preview-dir", default="/home/kyle/omx_store_play/docs/figures/yolo_round1_preview")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--apply", action="store_true",
                    help="labels/*.txt에 덮어쓰기 (없으면 미리보기만)")
    ap.add_argument("--preview-every", type=int, default=10,
                    help="N장당 1장 preview PNG")
    args = ap.parse_args()

    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    preview_dir = Path(args.preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)

    print(f"[init] loading model: {args.weights}")
    model = YOLO(args.weights)
    img_paths = sorted(images_dir.glob("*.jpg"))
    print(f"[init] {len(img_paths)} images, apply={args.apply}, conf={args.conf}")

    per_class = {c: 0 for c in CLASSES}
    n_empty = 0

    for i, img_path in enumerate(img_paths):
        results = model.predict(str(img_path), conf=args.conf, iou=args.iou, verbose=False)
        r = results[0]

        with Image.open(img_path) as im:
            W, H = im.size

        boxes_xyxy = r.boxes.xyxy.cpu().numpy().tolist() if r.boxes is not None else []
        cls_ids = r.boxes.cls.cpu().numpy().astype(int).tolist() if r.boxes is not None else []
        scores = r.boxes.conf.cpu().numpy().tolist() if r.boxes is not None else []

        if not boxes_xyxy:
            n_empty += 1

        if args.apply:
            lines = []
            for box, cid in zip(boxes_xyxy, cls_ids):
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2 / W
                cy = (y1 + y2) / 2 / H
                w = (x2 - x1) / W
                h = (y2 - y1) / H
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                if 0 <= cid < len(CLASSES):
                    per_class[CLASSES[cid]] += 1
            (labels_dir / f"{img_path.stem}.txt").write_text("\n".join(lines))
        else:
            for cid in cls_ids:
                if 0 <= cid < len(CLASSES):
                    per_class[CLASSES[cid]] += 1

        # preview
        if i % args.preview_every == 0:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.imshow(Image.open(img_path))
            for box, cid, sc in zip(boxes_xyxy, cls_ids, scores):
                x1, y1, x2, y2 = box
                cname = CLASSES[cid] if 0 <= cid < len(CLASSES) else str(cid)
                color = CLASS_COLORS.get(cname, "yellow")
                ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                               linewidth=2, edgecolor=color, facecolor="none"))
                ax.text(x1, max(y1-4, 0), f"{cname}:{sc:.2f}",
                        color="white", fontsize=8,
                        bbox=dict(facecolor=color, alpha=0.85, pad=1, edgecolor="none"))
            ax.set_title(f"{img_path.name}  ({len(boxes_xyxy)} dets)", fontsize=10)
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(preview_dir / f"{img_path.stem}.png", dpi=110, bbox_inches="tight")
            plt.close(fig)

    total = sum(per_class.values())
    print(f"\n[done] processed {len(img_paths)} images")
    print(f"  empty (0 detections): {n_empty}")
    print(f"  total boxes: {total}")
    print(f"  per class: {per_class}")
    if args.apply:
        print(f"  labels written to {labels_dir}")
    else:
        print("  DRY RUN — pass --apply to write labels/")
    print(f"  preview PNGs: {preview_dir}")


if __name__ == "__main__":
    main()
