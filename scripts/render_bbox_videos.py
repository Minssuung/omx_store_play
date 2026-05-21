"""bbox overlay 영상 생성 — 사용자 검토용.

입력: auto_annotations_top.parquet + LeRobotDataset의 top view frame
출력: episode별 mp4 (top view + R4 bbox 색별 overlay)

사용자가 vlc 등으로 재생 → bbox 정확도 검토 → OK면 HF Hub push.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import polars as pl
import torch
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
# BGR (OpenCV) — class별 색
COLORS = {
    "strawberry": (70, 60, 230),    # 빨강
    "broccoli":   (143, 157, 42),   # 청록
    "grape":      (183, 9, 114),    # 보라
    "kiwi":       (109, 190, 144),  # 연두
    "pineapple":  (79, 199, 249),   # 노랑
}


def chw_to_bgr(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    rgb = np.transpose(arr, (1, 2, 0))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def draw_bbox_overlay(frame_bgr: np.ndarray, anno_row: dict) -> np.ndarray:
    H, W = frame_bgr.shape[:2]
    out = frame_bgr.copy()
    for cname in CLASSES:
        bbox = anno_row.get(f"bbox_{cname}")
        conf = anno_row.get(f"conf_{cname}")
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        x1 = int(x1 * W); y1 = int(y1 * H)
        x2 = int(x2 * W); y2 = int(y2 * H)
        col = COLORS[cname]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        label = f"{cname} {conf:.2f}" if conf else cname
        # 텍스트 배경
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(y1 - th - 6, 0)),
                      (x1 + tw + 4, max(y1, th + 6)), col, -1)
        cv2.putText(out, label, (x1 + 2, max(y1 - 4, th + 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="minssuung/store_play_v1_en")
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v1_en")
    ap.add_argument("--annos", default="/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/docs/figures/bbox_videos_top")
    ap.add_argument("--episodes", type=int, nargs="*", default=None,
                    help="특정 episode만 (기본: 5 task × 2 = 10개)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--cam", default="observation.images.top",
                    help="camera key (e.g., observation.images.top, observation.images.wrist_right)")
    args = ap.parse_args()
    cam_key = args.cam

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[init] loading annotations: {args.annos}")
    annos = pl.read_parquet(args.annos)
    print(f"  {annos.height} rows")

    print(f"[init] loading dataset: {args.repo_id}")
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root)
    ep_pd = ds.meta.episodes.to_pandas()

    # 기본 selection: 5 task × 첫 2 episode = 10개
    if args.episodes is None:
        TASK_RANGES = {
            "strawberry": (0, 50), "broccoli": (50, 100), "grapes": (100, 150),
            "kiwi": (150, 200), "pineapple": (200, 250),
        }
        episodes = []
        for task, (lo, hi) in TASK_RANGES.items():
            episodes.extend([lo, lo + 1])  # 첫 2개
        print(f"[init] default selection: {episodes}")
    else:
        episodes = args.episodes
        print(f"[init] custom selection: {episodes}")

    t_start = time.time()
    for ep_idx in episodes:
        ep_row = ep_pd[ep_pd["episode_index"] == ep_idx].iloc[0]
        start = int(ep_row["dataset_from_index"])
        end = int(ep_row["dataset_to_index"])  # inclusive 한 frame range 보장 필요
        n_frames = end - start + 1
        task_str = list(ep_row["tasks"])[0] if "tasks" in ep_row else "?"

        # episode의 annotations
        ep_annos = annos.filter(pl.col("episode_index") == ep_idx)
        # global_index → row dict
        anno_by_global = {row["global_index"]: row for row in ep_annos.to_dicts()}

        out_path = out_dir / f"ep{ep_idx:03d}_{task_str.replace(' ', '_').replace('/','_')}.mp4"
        # 첫 frame 가져와서 W,H 확인
        first_sample = ds[start]
        frame0 = chw_to_bgr(first_sample[cam_key])

        H, W = frame0.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, args.fps, (W, H))

        for gi in range(start, end + 1):
            sample = ds[gi]
            frame_bgr = chw_to_bgr(sample[cam_key])
            anno = anno_by_global.get(gi)
            if anno is not None:
                frame_bgr = draw_bbox_overlay(frame_bgr, anno)
            # 상단에 task label
            cv2.putText(frame_bgr, f"ep{ep_idx} task='{task_str}' f{gi-start}/{n_frames}",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame_bgr)
        writer.release()
        print(f"  ep{ep_idx:03d} ({task_str:<20}) → {out_path}  ({n_frames} frames)")

    print(f"\n[done] {(time.time()-t_start)/60:.1f} min total")
    print(f"\n재생:")
    print(f"  vlc {out_dir}/*.mp4")
    print(f"  또는 파일 매니저에서 더블 클릭")


if __name__ == "__main__":
    main()
