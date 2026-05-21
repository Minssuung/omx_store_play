"""R6 YOLO 학습 — R5 데이터 (top 250 + wrist_right 250) + bell_v2 17장 = 517장.

R5 차이점:
  - 6 클래스 (bell_button 추가)
  - bell_v2 디렉토리 추가 (wrist_right, frame 0.70~0.95, bell_button + 옆 객체 라벨)
  - R5 best.pt에서 fine-tune (backbone 유지, head 6 클래스로 재초기화)
  - epochs 30 (R5는 100. R6는 head만 fine-tune이라 짧음)

라벨 규칙 (memory `v1_en_no_bell_button.md`):
  - yolo_v1 / yolo_wrist_v1: 5종만 라벨 (v1_en은 종 없음)
  - yolo_wrist_r6_bell_v2: 6종 모두 가능
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml
from ultralytics import YOLO

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple", "bell_button"]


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
    ap.add_argument("--bell-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_wrist_r6_bell_v2",
                    help="bell_button few-shot 라벨 디렉토리 (사용자가 직접 라벨)")
    ap.add_argument("--extra-dirs", nargs="*", default=[],
                    help="추가 학습 디렉토리들. R7에서 v1/v2 검토 결과 추가 시 사용")
    ap.add_argument("--out-data-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_combined_r6",
                    help="train.txt/val.txt/data.yaml 출력 위치 (image/label 실제 파일은 원본 디렉토리)")
    ap.add_argument("--project", default="/home/kyle/omx_store_play/models")
    ap.add_argument("--run-name", default="yolov8n_storeplay_r6")
    ap.add_argument("--base-model",
                    default="/home/kyle/omx_store_play/models/yolov8n_storeplay_r5/weights/best.pt",
                    help="fine-tune base. R5 best.pt 권장 (backbone features 재사용)")
    ap.add_argument("--epochs", type=int, default=30,
                    help="fine-tune이라 짧게. R5는 100, R6는 head만 새로 학습")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--bell-val-frac", type=float, default=0.15,
                    help="bell_v2는 데이터 적어 val 비율 낮게 (17장 × 0.15 ≈ 2장)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    top_dir = Path(args.top_dir)
    wrist_dir = Path(args.wrist_dir)
    bell_dir = Path(args.bell_dir)
    out_dir = Path(args.out_data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 수집
    top_imgs = collect(top_dir / "images", top_dir / "labels")
    wrist_imgs = collect(wrist_dir / "images", wrist_dir / "labels")
    bell_imgs = collect(bell_dir / "images", bell_dir / "labels")
    print(f"[collect] top:   {len(top_imgs):4d} (with labels) from {top_dir}")
    print(f"[collect] wrist: {len(wrist_imgs):4d} (with labels) from {wrist_dir}")
    print(f"[collect] bell:  {len(bell_imgs):4d} (with labels) from {bell_dir}")
    print(f"[collect] total: {len(top_imgs) + len(wrist_imgs) + len(bell_imgs)}")

    if len(bell_imgs) == 0:
        raise SystemExit(f"bell-dir에 라벨된 이미지 없음: {bell_dir}/labels")

    rng = random.Random(args.seed)
    train, val = [], []

    def split_by_task(imgs, src_name, val_frac):
        by_task = {c: [] for c in CLASSES}
        for p in imgs:
            t = task_from_name(p)
            if t in by_task:
                by_task[t].append(p)
        for t, ps in by_task.items():
            if not ps:
                continue
            rng.shuffle(ps)
            n_val = max(1, int(len(ps) * val_frac)) if len(ps) >= 5 else 0
            val.extend(ps[:n_val])
            train.extend(ps[n_val:])
            print(f"  [{src_name}:{t}] {len(ps)} → train {len(ps)-n_val}, val {n_val}")

    split_by_task(top_imgs, "top", args.val_frac)
    split_by_task(wrist_imgs, "wrist", args.val_frac)
    split_by_task(bell_imgs, "bell", args.bell_val_frac)

    # 추가 디렉토리 (R7: yolo_wrist_r6_v1, yolo_wrist_r6_v2 등)
    for extra in args.extra_dirs:
        extra_path = Path(extra)
        extra_imgs = collect(extra_path / "images", extra_path / "labels")
        print(f"[collect] extra: {len(extra_imgs):4d} from {extra_path}")
        split_by_task(extra_imgs, f"extra:{extra_path.name}", args.bell_val_frac)

    rng.shuffle(train)
    rng.shuffle(val)
    print(f"\n[split] total train {len(train)}, val {len(val)}")

    train_txt = out_dir / "train.txt"
    val_txt = out_dir / "val.txt"
    train_txt.write_text("\n".join(str(p.resolve()) for p in train) + "\n")
    val_txt.write_text("\n".join(str(p.resolve()) for p in val) + "\n")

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
        patience=10,
    )
    print(f"[done] results at {results.save_dir}")
    print(f"[done] best weights: {Path(results.save_dir) / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
