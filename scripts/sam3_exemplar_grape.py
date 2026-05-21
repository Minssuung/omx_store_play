"""SAM3 visual exemplar → grape 자동 라벨링 (cross-image).

전제: 사용자가 grape_*.jpg 이미지 1-3장에 grape 박스 (class_id=2) 라벨링 완료.

흐름:
  1. labels/ 에서 grape 클래스 박스가 있는 라벨 파일 모음
  2. 각 박스를 SAM3에 exemplar로 줘서 같은 이미지 내 동작 검증
  3. cross-image: 같은 박스 좌표를 다른 grape 이미지에 적용 시도
  4. SAM3가 cross-image exemplar 지원하면 → 자동 라벨 채움
  5. 결과 시각화 + 기존 labels에 추가 (grape만 update)

출력:
  docs/figures/sam3_exemplar_grape/<img_stem>.png (overlay)
  datasets/labeling/yolo_v1/labels/<img_stem>.txt 업데이트 (grape 추가)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics.models.sam import SAM3SemanticPredictor

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
GRAPE_ID = 2


def read_yolo(p: Path, W: int, H: int):
    """returns list of (class_id, x1,y1,x2,y2)"""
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


def collect_user_grape_examples(images_dir: Path, labels_dir: Path):
    """라벨에 grape (class=2)가 있는 이미지를 찾음."""
    examples = []
    for img_path in sorted(images_dir.glob("grape_*.jpg")):
        lbl = labels_dir / f"{img_path.stem}.txt"
        if not lbl.exists():
            continue
        with Image.open(img_path) as im:
            W, H = im.size
        boxes = read_yolo(lbl, W, H)
        grape_boxes = [(x1, y1, x2, y2) for cid, x1, y1, x2, y2 in boxes if cid == GRAPE_ID]
        if grape_boxes:
            examples.append({"image": img_path, "boxes": grape_boxes, "W": W, "H": H})
    return examples


def draw(pil, boxes_with_score, title, out_path, src_boxes=None):
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.imshow(pil)
    if src_boxes:
        for (x1, y1, x2, y2) in src_boxes:
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                     linewidth=2, edgecolor="white",
                                     facecolor="none", linestyle=":")
            ax.add_patch(rect)
            ax.text(x1, y1 - 4, "exemplar", color="white", fontsize=7,
                    bbox=dict(facecolor="black", alpha=0.7, pad=1))
    for (box, score) in boxes_with_score:
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor="#7209b7", facecolor="none")
        ax.add_patch(rect)
        ax.text(x1, max(y1 - 4, 0), f"grape:{score:.2f}",
                color="white", fontsize=8,
                bbox=dict(facecolor="#7209b7", alpha=0.85, pad=1, edgecolor="none"))
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/kyle/omx_store_play/SAM3/sam3/sam3.pt")
    ap.add_argument("--images-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1/images")
    ap.add_argument("--labels-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1/labels")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/docs/figures/sam3_exemplar_grape")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--apply-to-labels", action="store_true",
                    help="결과를 labels/*.txt에도 추가 (검증만 하려면 끄기)")
    ap.add_argument("--max-examples", type=int, default=None,
                    help="exemplar로 사용할 최대 이미지 수 (앞에서부터)")
    args = ap.parse_args()

    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    examples = collect_user_grape_examples(images_dir, labels_dir)
    print(f"[init] user-labeled grape examples found: {len(examples)}")
    if not examples:
        print("[abort] no grape labels found. Label 1-3 grape images first.")
        return
    if args.max_examples is not None:
        examples = examples[: args.max_examples]
        print(f"[init] capped to first {len(examples)} examples")
    for ex in examples:
        print(f"  - {ex['image'].name}: {len(ex['boxes'])} grape box(es)")

    print(f"[init] loading SAM3 from {args.weights}")
    overrides = dict(conf=args.conf, task="segment", mode="predict",
                     model=args.weights, half=True, save=False, verbose=False)
    predictor = SAM3SemanticPredictor(overrides=overrides)

    # Step 1: 같은 이미지 내 exemplar 검증 (user-labeled image에 적용)
    print("\n[Step 1] same-image exemplar 검증 (sanity check)")
    for ex in examples:
        predictor.set_image(str(ex["image"]))
        # exemplar = user 박스 그대로 사용
        bbox_list = [list(b) for b in ex["boxes"]]
        results = predictor(bboxes=bbox_list)
        r = results[0]
        if r.boxes is not None and len(r.boxes):
            boxes = r.boxes.xyxy.cpu().numpy().tolist()
            scores = r.boxes.conf.cpu().numpy().tolist()
        else:
            boxes, scores = [], []
        print(f"  {ex['image'].name}: input {len(bbox_list)} → output {len(boxes)} (conf {[f'{s:.2f}' for s in scores]})")
        draw(Image.open(ex["image"]),
             list(zip(boxes, scores)),
             f"[same-image] {ex['image'].name}  input {len(bbox_list)} exemplars",
             out_dir / f"step1_{ex['image'].stem}.png",
             src_boxes=ex["boxes"])

    # Step 2: cross-image — 모든 grape_*.jpg에 적용
    print("\n[Step 2] cross-image exemplar 적용 (모든 grape_*.jpg)")
    all_grape_imgs = sorted(images_dir.glob("grape_*.jpg"))
    # 첫 exemplar 이미지의 박스를 시드로 (또는 모든 exemplar 합치기)
    seed_bboxes = [list(b) for ex in examples for b in ex["boxes"]]
    print(f"[init] using {len(seed_bboxes)} exemplar boxes total")

    n_updated, n_zero = 0, 0
    for img_path in all_grape_imgs:
        # exemplar 이미지 자체는 이미 라벨 있음 — 스킵
        if any(img_path.samefile(ex["image"]) for ex in examples):
            continue
        with Image.open(img_path) as im:
            W, H = im.size
        predictor.set_image(str(img_path))
        # 박스 좌표는 다른 이미지의 것 — ultralytics가 cross-image exemplar로 해석하는지 검증
        try:
            results = predictor(bboxes=seed_bboxes)
        except Exception as e:
            print(f"  {img_path.name}: ERROR {e}")
            continue
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            n_zero += 1
            draw(Image.open(img_path), [],
                 f"[cross-image] {img_path.name}  (no detections)",
                 out_dir / f"step2_{img_path.stem}.png")
            continue
        boxes = r.boxes.xyxy.cpu().numpy().tolist()
        scores = r.boxes.conf.cpu().numpy().tolist()

        draw(Image.open(img_path), list(zip(boxes, scores)),
             f"[cross-image] {img_path.name}  ({len(boxes)} dets)",
             out_dir / f"step2_{img_path.stem}.png")

        if args.apply_to_labels:
            # 기존 라벨 읽고 grape만 교체
            existing = read_yolo(labels_dir / f"{img_path.stem}.txt", W, H)
            kept = [b for b in existing if b[0] != GRAPE_ID]
            for box, sc in zip(boxes, scores):
                kept.append((GRAPE_ID, *box))
            write_yolo(labels_dir / f"{img_path.stem}.txt", kept, W, H)
            n_updated += 1

    print(f"\n[done] grape_*.jpg processed: {len(all_grape_imgs)}")
    print(f"  zero detections: {n_zero}")
    print(f"  labels updated: {n_updated}")
    print(f"  preview PNGs: {out_dir}")


if __name__ == "__main__":
    main()
