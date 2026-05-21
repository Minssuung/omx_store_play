"""라벨링용 프레임 sampling — 데이터셋에서 N장 추출.

각 task별로 균등하게 episode 분산, episode 내부에서 균등 간격 frame 추출.
top 카메라만 사용 (wrist는 단일 객체 클로즈업이라 라벨링 의미 작음).

출력:
  <out-dir>/images/{task}_ep{ep}_f{frame}.jpg
  <out-dir>/manifest.csv  (task, episode_index, frame_index, image_path)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

TASKS = {
    "strawberry": "give me strawberry",
    "broccoli": "give me broccoli",
    "grape": "give me grapes",
    "kiwi": "give me kiwi",
    "pineapple": "give me pineapple",
}


def chw_float_to_pil(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v1_en")
    ap.add_argument("--repo-id", default="minssuung/store_play_v1_en")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1")
    ap.add_argument("--per-task", type=int, default=50, help="task당 sample 장수")
    ap.add_argument("--camera", default="observation.images.top")
    ap.add_argument("--episodes-per-task", type=int, default=10,
                    help="task당 사용할 episode 수 (각 episode에서 per_task/this만큼 추출)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    print(f"[init] loading dataset from {args.dataset_root}")
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root)
    ep_pd = ds.meta.episodes.to_pandas()

    rng = np.random.default_rng(args.seed)
    manifest_rows = []
    frames_per_ep = max(1, args.per_task // args.episodes_per_task)

    for short, task_str in TASKS.items():
        task_eps = ep_pd[ep_pd["tasks"].apply(lambda x: task_str in list(x))]
        if len(task_eps) == 0:
            print(f"[warn] no episodes for {task_str}")
            continue
        # episodes 다양화: 무작위 N개
        n_take = min(args.episodes_per_task, len(task_eps))
        sampled = task_eps.sample(n=n_take, random_state=args.seed).reset_index(drop=True)
        print(f"[{short}] task={task_str!r}, picked {n_take} of {len(task_eps)} episodes")

        n_collected = 0
        for _, ep_row in sampled.iterrows():
            ep_idx = int(ep_row["episode_index"])
            ep_len = int(ep_row["length"])
            start = int(ep_row["dataset_from_index"])
            # 첫 5% 와 마지막 5% 제외 (그리퍼 가림 또는 시작 직후 노이즈 회피)
            f_lo, f_hi = int(0.05 * ep_len), int(0.95 * ep_len)
            if f_hi - f_lo < frames_per_ep:
                continue
            picks = sorted(rng.choice(np.arange(f_lo, f_hi), size=frames_per_ep, replace=False))
            for local_f in picks:
                if n_collected >= args.per_task:
                    break
                global_idx = start + int(local_f)
                sample = ds[global_idx]
                pil = chw_float_to_pil(sample[args.camera])
                fname = f"{short}_ep{ep_idx:03d}_f{int(local_f):05d}.jpg"
                img_path = out_dir / "images" / fname
                pil.save(img_path, quality=92)
                manifest_rows.append({
                    "task_short": short,
                    "task_full": task_str,
                    "episode_index": ep_idx,
                    "frame_index": int(local_f),
                    "image_path": str(img_path.relative_to(out_dir)),
                })
                n_collected += 1
            if n_collected >= args.per_task:
                break
        print(f"  [{short}] collected {n_collected} frames")

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task_short", "task_full", "episode_index",
                                          "frame_index", "image_path"])
        w.writeheader()
        w.writerows(manifest_rows)
    print(f"[done] {len(manifest_rows)} frames written. manifest: {manifest_path}")


if __name__ == "__main__":
    main()
