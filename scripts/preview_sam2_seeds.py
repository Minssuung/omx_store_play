"""시드 박스 시각화 — 라벨링 시작 전 품질 검토.

각 task에서 N장씩 골라 박스 overlay PNG 생성.
클래스 라벨도 같이 표시 (SAM3 시드는 클래스 포함).
"""

import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
CLASS_COLORS = {
    "strawberry": "#e63946",
    "broccoli": "#2a9d8f",
    "grape": "#7209b7",
    "kiwi": "#90be6d",
    "pineapple": "#f9c74f",
}


def read_yolo_txt(p: Path, W: int, H: int):
    boxes = []
    if not p.exists():
        return boxes
    for ln in p.read_text().splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = parts
        cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        x1, y1 = cx - w / 2, cy - h / 2
        x2, y2 = cx + w / 2, cy + h / 2
        boxes.append((int(cls), x1, y1, x2, y2))
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1")
    ap.add_argument("--out", default="/home/kyle/omx_store_play/docs/figures/sam2_seed_preview.png")
    ap.add_argument("--per-task", type=int, default=2)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"

    # task별 첫 N장 골라서 panel grid
    picks = []
    for cls in CLASSES:
        imgs = sorted(images_dir.glob(f"{cls}_*.jpg"))[: args.per_task]
        for p in imgs:
            picks.append((cls, p))

    rows = len(CLASSES)
    cols = args.per_task
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 4.5))
    if rows == 1:
        axes = [axes]
    if cols == 1:
        axes = [[a] for a in axes]

    for row, cls in enumerate(CLASSES):
        for col in range(cols):
            idx = row * cols + col
            ax = axes[row][col] if cols > 1 else axes[row][0]
            if idx >= len(picks):
                ax.axis("off")
                continue
            _, img_path = picks[idx]
            pil = Image.open(img_path)
            W, H = pil.size
            ax.imshow(pil)
            boxes = read_yolo_txt(labels_dir / f"{img_path.stem}.txt", W, H)
            for cid, x1, y1, x2, y2 in boxes:
                name = CLASSES[cid] if 0 <= cid < len(CLASSES) else str(cid)
                color = CLASS_COLORS.get(name, "lime")
                rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                         linewidth=2, edgecolor=color, facecolor="none")
                ax.add_patch(rect)
                ax.text(x1, max(y1 - 3, 0), name, color="white", fontsize=8,
                        bbox=dict(facecolor=color, alpha=0.85, pad=1, edgecolor="none"))
            ax.set_title(f"{cls}\n{img_path.name}  ({len(boxes)} seeds)", fontsize=9)
            ax.axis("off")

    fig.suptitle("SAM2 자동 시드 박스 (라벨링 전 검토)", fontsize=13, y=0.995)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
