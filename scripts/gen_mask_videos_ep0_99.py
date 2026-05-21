"""ep 0~99의 R7 bbox annotation → mask video 생성.

기존 v2_en video file 구조 (chunk-000/file-NNN.mp4, av1, 640x480 @30fps)와 동일하게 생성:
  videos/observation.images.mask_top/chunk-000/file-NNN.mp4
  videos/observation.images.mask_wrist_right/chunk-000/file-NNN.mp4

각 frame:
  - 빈 BGR 640x480 → 해당 frame의 bbox 영역 (255, 255, 255) 채움
  - 외부 0 (검정)
  - target class 무관 (binary mask, "어떤 객체든 있는 위치")

→ ablation 통제군 학습 시 camera4=mask_top, camera5=mask_wrist_right로 입력.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple", "bell_button"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v2_en")
    ap.add_argument("--top-parquet", default="auto_annotations_top_r7_ep0_99.parquet")
    ap.add_argument("--wrist-parquet", default="auto_annotations_wrist_right_r7_ep0_99.parquet")
    ap.add_argument("--episodes-end", type=int, default=99)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--codec", default="libsvtav1", help="av1 (기존 v2_en과 동일)")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    meta = root / "meta"

    # episode meta — file_index 매핑 + ep 길이 + dataset_from_index
    ep_files = sorted((meta / "episodes" / "chunk-000").glob("file-*.parquet"))
    ep_df = pd.concat([pd.read_parquet(f) for f in ep_files], ignore_index=True)
    ep_df = ep_df[ep_df["episode_index"] <= args.episodes_end]
    n_eps = len(ep_df)
    print(f"[init] target episodes: 0~{args.episodes_end} ({n_eps} ep)")

    # 두 parquet 로드 → (ep_idx, frame_idx) 기반 dict
    top_df = pl.read_parquet(meta / args.top_parquet)
    wrist_df = pl.read_parquet(meta / args.wrist_parquet)
    print(f"[init] top annotation rows: {top_df.height}")
    print(f"[init] wrist_right annotation rows: {wrist_df.height}")

    def row_dict(df):
        return {(int(r["episode_index"]), int(r["frame_index"])): r for r in df.iter_rows(named=True)}

    top_lookup = row_dict(top_df)
    wrist_lookup = row_dict(wrist_df)

    def make_mask(row, W=args.width, H=args.height):
        """row → BGR 640x480 mask (255 inside any class bbox, 0 outside)."""
        m = np.zeros((H, W, 3), dtype=np.uint8)
        if row is None:
            return m
        for c in CLASSES:
            bbox = row[f"bbox_{c}"]
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            x1 = int(np.clip(x1 * W, 0, W))
            y1 = int(np.clip(y1 * H, 0, H))
            x2 = int(np.clip(x2 * W, 0, W))
            y2 = int(np.clip(y2 * H, 0, H))
            m[y1:y2, x1:x2, :] = 255
        return m

    def open_ffmpeg(out_path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{args.width}x{args.height}",
            "-r", str(args.fps),
            "-i", "-",
            "-c:v", args.codec,
            "-pix_fmt", "yuv420p",
            "-preset", "8",  # libsvtav1 default
            "-crf", "35",
            str(out_path),
        ]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # 두 카메라 (top, wrist_right) × file 단위 그룹화
    for cam_key, lookup in [
        ("mask_top", top_lookup),
        ("mask_wrist_right", wrist_lookup),
    ]:
        # 어떤 chunk_index/file_index에 ep 0~99가 들어가는지 (top 기준 — wrist_right도 동일 구조)
        chunk_col = "videos/observation.images.top/chunk_index"
        file_col = "videos/observation.images.top/file_index"
        groups = ep_df.groupby([chunk_col, file_col], sort=True)
        print(f"\n=== {cam_key} ===  ({len(groups)} video files)")

        for (ch, fi), g in groups:
            out_path = root / "videos" / f"observation.images.{cam_key}" / f"chunk-{int(ch):03d}" / f"file-{int(fi):03d}.mp4"
            ff = open_ffmpeg(out_path)
            file_frames = 0
            for _, ep_row in g.iterrows():
                ep_idx = int(ep_row["episode_index"])
                length = int(ep_row["length"])
                for fr_idx in range(length):
                    row = lookup.get((ep_idx, fr_idx))
                    m = make_mask(row)
                    ff.stdin.write(m.tobytes())
                    file_frames += 1
            ff.stdin.close()
            ff.wait()
            size_mb = out_path.stat().st_size / 1e6
            print(f"  chunk{int(ch):03d} file{int(fi):03d}: {file_frames} frames → {out_path.name} ({size_mb:.1f} MB)")

    print("\n[done]")


if __name__ == "__main__":
    main()
