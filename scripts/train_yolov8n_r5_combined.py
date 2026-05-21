"""R5 YOLO 학습 — top 250 + wrist_right 250 = 500장 통합.

기존 train_yolov8n_for_grounding.py와 다른 점:
  - 두 데이터셋 디렉토리에서 image 수집
  - train.txt에 절대 경로 list (디렉토리 분리 유지)
  - file name 충돌 OK (path 다름 → ultralytics가 .../images/X.jpg → .../labels/X.txt 자동 매칭)
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml
from ultralytics import YOLO

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]


def collect(images_dir: Path, labels_dir: Path) -> list[Path]:
    """라벨이 비어있지 않은 image만 수집."""
    out = []
    for p in sorted(images_dir.glob("*.jpg")):
        lbl = labels_dir / f"{p.stem}.txt"
        if lbl.exists() and lbl.read_text().strip():
            out.append(p)
    return out


def task_from_name(p: Path) -> str:
    for c in CLASSES:
        if p.name.startswith(c + "_"):
            return c
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1")
    ap.add_argument("--wrist-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_wrist_v1")
    ap.add_argument("--out-data-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_combined_r5",
                    help="train.txt/val.txt/data.yaml 출력 위치 (image/label 실제 파일은 원본 디렉토리)")
    ap.add_argument("--project", default="/home/kyle/omx_store_play/models")
    ap.add_argument("--run-name", default="yolov8n_storeplay_r5")
    ap.add_argument("--base-model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    top_dir = Path(args.top_dir)
    wrist_dir = Path(args.wrist_dir)
    out_dir = Path(args.out_data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 수집
    top_imgs = collect(top_dir / "images", top_dir / "labels")
    wrist_imgs = collect(wrist_dir / "images", wrist_dir / "labels")
    print(f"[collect] top: {len(top_imgs)} (with labels) from {top_dir}")
    print(f"[collect] wrist: {len(wrist_imgs)} (with labels) from {wrist_dir}")
    print(f"[collect] total: {len(top_imgs) + len(wrist_imgs)}")

    # task별 균등 split (top과 wrist 다 task별로 분포되어 있음 — 각각 split)
    rng = random.Random(args.seed)
    train, val = [], []

    def split_by_task(imgs, src_name):
        by_task = {c: [] for c in CLASSES}
        for p in imgs:
            t = task_from_name(p)
            if t in by_task:
                by_task[t].append(p)
        for t, ps in by_task.items():
            rng.shuffle(ps)
            n_val = max(1, int(len(ps) * args.val_frac))
            val.extend(ps[:n_val])
            train.extend(ps[n_val:])
            print(f"  [{src_name}:{t}] {len(ps)} → train {len(ps)-n_val}, val {n_val}")

    split_by_task(top_imgs, "top")
    split_by_task(wrist_imgs, "wrist")

    rng.shuffle(train)
    rng.shuffle(val)
    print(f"\n[split] total train {len(train)}, val {len(val)}")

    # train.txt / val.txt (절대 경로)
    train_txt = out_dir / "train.txt"
    val_txt = out_dir / "val.txt"
    train_txt.write_text("\n".join(str(p.resolve()) for p in train) + "\n")
    val_txt.write_text("\n".join(str(p.resolve()) for p in val) + "\n")

    # data.yaml — path 인자 없이 train/val에 절대 경로 적용
    data_yaml = out_dir / "data.yaml"
    yaml.safe_dump({
        "path": str(out_dir.resolve()),
        "train": "train.txt",
        "val": "val.txt",
        "names": {i: c for i, c in enumerate(CLASSES)},
    }, data_yaml.open("w"))
    print(f"[data] wrote {data_yaml}")

    print(f"\n[train] base={args.base_model}, epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}")
    model = YOLO(args.base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.run_name,
        exist_ok=False,
        patience=20,
    )
    print(f"[done] results at {results.save_dir}")
    print(f"[done] best weights: {Path(results.save_dir) / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
