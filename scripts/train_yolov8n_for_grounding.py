"""YOLOv8n fine-tune — 5 클래스 (strawberry/broccoli/grape/kiwi/pineapple).

전제: datasets/labeling/yolo_v1/images/, labels/, classes.txt 가 있고
labelImg에서 라벨링이 끝난 상태.

흐름:
  1. train/val split 80/20 (task별 균등) → train.txt / val.txt
  2. data.yaml 작성
  3. YOLOv8n 학습 (epochs 기본 100)
  4. 결과: models/yolov8n_storeplay/<run>/weights/best.pt
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml
from ultralytics import YOLO

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]


def collect_task_images(images_dir: Path) -> dict[str, list[Path]]:
    """파일명 prefix로 task 분류."""
    out: dict[str, list[Path]] = {c: [] for c in CLASSES}
    for p in sorted(images_dir.glob("*.jpg")):
        for c in CLASSES:
            if p.name.startswith(c + "_"):
                out[c].append(p)
                break
    # grape episodes 파일명 prefix는 "grape_" (sampling 스크립트가 그렇게 명명)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1")
    ap.add_argument("--project", default="/home/kyle/omx_store_play/models")
    ap.add_argument("--run-name", default="yolov8n_storeplay")
    ap.add_argument("--base-model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"
    assert images_dir.exists(), f"missing {images_dir}"
    assert labels_dir.exists(), f"missing {labels_dir}"

    # 라벨 비어있는 이미지 제외 (라벨링 안 한 / 객체 없는 경우)
    by_task = collect_task_images(images_dir)
    train_paths, val_paths = [], []
    rng = random.Random(args.seed)

    for task, imgs in by_task.items():
        # 라벨 있는 이미지만 (비어있는 .txt 제외)
        valid = []
        for img in imgs:
            lbl = labels_dir / f"{img.stem}.txt"
            if lbl.exists() and lbl.read_text().strip():
                valid.append(img)
        rng.shuffle(valid)
        n_val = max(1, int(len(valid) * args.val_frac))
        val_paths.extend(valid[:n_val])
        train_paths.extend(valid[n_val:])
        print(f"[{task}] total {len(imgs)}, with labels {len(valid)}, "
              f"train {len(valid)-n_val}, val {n_val}")

    rng.shuffle(train_paths)
    rng.shuffle(val_paths)

    train_txt = data_dir / "train.txt"
    val_txt = data_dir / "val.txt"
    train_txt.write_text("\n".join(str(p.resolve()) for p in train_paths) + "\n")
    val_txt.write_text("\n".join(str(p.resolve()) for p in val_paths) + "\n")
    print(f"[split] train {len(train_paths)}, val {len(val_paths)}")

    data_yaml = data_dir / "data.yaml"
    yaml.safe_dump({
        "path": str(data_dir.resolve()),
        "train": "train.txt",
        "val": "val.txt",
        "names": {i: c for i, c in enumerate(CLASSES)},
    }, data_yaml.open("w"))
    print(f"[data] wrote {data_yaml}")

    print(f"[train] base={args.base_model}, epochs={args.epochs}, "
          f"imgsz={args.imgsz}, batch={args.batch}, device={args.device}")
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
