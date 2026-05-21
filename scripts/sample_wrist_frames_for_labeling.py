"""wrist_right view 라벨링용 frame sampling.

전략:
  - R4 top YOLO를 검색 도구로 사용
  - 각 episode의 frame 0.05~0.30 사이 5 candidate
  - top view에서 5종 모두 detect되는 frame을 우선 선택
  - 그 frame의 wrist_right view를 라벨링용으로 저장
  - task당 20장 × 5 task = 100장

객체가 다 보이는 frame을 우선 골라서 사용자 라벨링이 의미 있는 데이터가 되게.
일부 episode에서 5종 다 detect 안 되면 4종 fallback (drop=False).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
TASKS = {
    "strawberry": "give me strawberry",
    "broccoli": "give me broccoli",
    "grape": "give me grapes",
    "kiwi": "give me kiwi",
    "pineapple": "give me pineapple",
}


def chw_float_to_pil(t):
    arr = t.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-yolo", default="/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt")
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v1_en")
    ap.add_argument("--repo-id", default="minssuung/store_play_v1_en")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_wrist_v1")
    ap.add_argument("--wrist-cam", default="observation.images.wrist_right")
    ap.add_argument("--top-cam", default="observation.images.top")
    ap.add_argument("--per-task", type=int, default=50)
    ap.add_argument("--frame-fracs", type=float, nargs="+",
                    default=[0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
    ap.add_argument("--top-conf", type=float, default=0.35)
    ap.add_argument("--wrist-conf", type=float, default=0.20,
                    help="wrist에서 객체 detect 확인용 conf (낮게)")
    ap.add_argument("--min-classes", type=int, default=4,
                    help="top에서 이 수 이상 클래스 detect된 frame")
    ap.add_argument("--require-wrist-detection", action="store_true", default=True,
                    help="wrist에서도 1+ 객체 detect되는 frame만 선택")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--only",
        nargs="+",
        default=None,
        choices=CLASSES,
        help="이 클래스만 sample (예: --only grape). 미지정 시 5종 전체",
    )
    ap.add_argument(
        "--task-override",
        nargs="+",
        default=None,
        help="TASKS dict override (예: --task-override grape='give me grape' kiwi='I want kiwi'). "
             "데이터셋 task 분포에 맞춰 task 문자열을 갈아끼울 때 사용",
    )
    args = ap.parse_args()

    if args.task_override:
        for kv in args.task_override:
            if "=" not in kv:
                raise SystemExit(f"--task-override 형식 오류: {kv!r}. 'class=task string' 이어야 함")
            k, v = kv.split("=", 1)
            if k not in TASKS:
                raise SystemExit(f"--task-override 클래스 {k!r} 미지원. {CLASSES} 중 하나여야 함")
            TASKS[k] = v
            print(f"[override] TASKS[{k!r}] = {v!r}")

    out_dir = Path(args.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    (out_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    (out_dir / "labels" / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    print(f"[init] out_dir={out_dir}")

    yolo = YOLO(args.top_yolo)
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root)
    ep_pd = ds.meta.episodes.to_pandas()
    rng = np.random.default_rng(args.seed)

    manifest = []
    fallback_count = 0

    for short, task_str in TASKS.items():
        if args.only is not None and short not in args.only:
            continue
        task_eps = ep_pd[ep_pd["tasks"].apply(lambda x: task_str in list(x))]
        eps_shuffled = task_eps.sample(frac=1, random_state=args.seed).reset_index(drop=True)
        print(f"\n[{short}] task={task_str!r}, episodes={len(task_eps)}")

        n_collected = 0
        for _, ep_row in eps_shuffled.iterrows():
            if n_collected >= args.per_task:
                break
            ep_idx = int(ep_row["episode_index"])
            ep_len = int(ep_row["length"])
            start = int(ep_row["dataset_from_index"])

            # candidate frames: 이 episode에서 best frame 1개 선택
            # 점수 = (top n_classes) + (wrist n_detections)
            best_frame = None
            best_score = -1
            best_n_classes = 0
            best_wrist_dets = 0
            best_wrist = None
            for frac in args.frame_fracs:
                local_f = int(frac * ep_len)
                sample = ds[start + local_f]
                top_pil = chw_float_to_pil(sample[args.top_cam])
                wrist_pil = chw_float_to_pil(sample[args.wrist_cam])

                # top: 5종 다양성
                rt = yolo.predict(top_pil, conf=args.top_conf, iou=0.5, verbose=False)[0]
                top_n_classes = 0
                if rt.boxes is not None and len(rt.boxes):
                    top_n_classes = len(set(int(c) for c in rt.boxes.cls.cpu().numpy().astype(int)))

                # wrist: 1+ detect 확인
                rw = yolo.predict(wrist_pil, conf=args.wrist_conf, iou=0.5, verbose=False)[0]
                wrist_n = len(rw.boxes) if rw.boxes is not None else 0

                # 점수: wrist detection 우선 + top classes
                score = wrist_n * 10 + top_n_classes
                if score > best_score:
                    best_score = score
                    best_n_classes = top_n_classes
                    best_wrist_dets = wrist_n
                    best_frame = local_f
                    best_wrist = wrist_pil

            if best_frame is None:
                continue
            if args.require_wrist_detection and best_wrist_dets == 0:
                # wrist 1+ detect 못 한 frame은 skip
                continue
            if best_n_classes < args.min_classes:
                fallback_count += 1
            fname = f"{short}_ep{ep_idx:03d}_f{best_frame:05d}.jpg"
            img_path = out_dir / "images" / fname
            best_wrist.save(img_path, quality=92)
            manifest.append({
                "task_short": short,
                "episode_index": ep_idx,
                "frame_index": best_frame,
                "top_n_classes_detected": best_n_classes,
                "wrist_n_detections": best_wrist_dets,
                "image_path": str(img_path.relative_to(out_dir)),
            })
            n_collected += 1

        print(f"  [{short}] collected {n_collected}/{args.per_task}")

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task_short", "episode_index", "frame_index",
                                          "top_n_classes_detected", "wrist_n_detections",
                                          "image_path"])
        w.writeheader()
        w.writerows(manifest)

    print(f"\n[done] {len(manifest)} frames")
    print(f"  fallback (5종 미만): {fallback_count}")
    print(f"  manifest: {manifest_path}")
    print(f"\n다음 단계 — labelImg:")
    print(f"  cd {out_dir} && labelImg images classes.txt labels")


if __name__ == "__main__":
    main()
