#!/usr/bin/env python3
"""ROI 효과 시각 데모 — 5종 객체에 대해 원본 vs ROI frame을 grid로.

각 객체별로:
  - 원본 top, ROI top
  - 원본 wrist_right, ROI wrist_right
  - wrist_left (참고, 변경 없음)

frame은 ep의 중간 timestamp에서 추출 (보통 arm이 target에 접근 중인 단계).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd


CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]


def extract_frame_at_timestamp(video_path: Path, timestamp_s: float, out_path: Path):
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{timestamp_s:.3f}",
        "-i", str(video_path),
        "-frames:v", "1", "-update", "1",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/kyle/omx_store_play/datasets/store_play_v2_en")
    ap.add_argument("--out", default="/home/kyle/omx_store_play/.run_logs/roi_verify/roi_demo.png")
    ap.add_argument("--include_wrist_left", action="store_true",
                    help="wrist_left도 표시 (참고, 변경 없음)")
    args = ap.parse_args()

    root = Path(args.root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. episodes parquet에서 각 객체별 첫 ep 추출
    ep_files = sorted((root/'meta/episodes/chunk-000').glob('file-*.parquet'))
    ep_df = pd.concat([pd.read_parquet(f) for f in ep_files], ignore_index=True)
    ep_df['task'] = ep_df['tasks'].apply(lambda x: x[0] if len(x) else None)

    selected_eps = {}
    for cls in CLASSES:
        match = ep_df[ep_df['task'] == f"give me {cls}"]
        if len(match) == 0:
            print(f"⚠️ no ep for {cls}")
            continue
        # 첫 ep (또는 mid)
        ep_row = match.iloc[len(match) // 2]  # 가운데 ep
        selected_eps[cls] = ep_row
        print(f"  {cls}: ep {int(ep_row['episode_index'])}")

    # 2. 각 ep의 cam별 timestamp + 비디오 file 위치 추출
    tmp_dir = Path(tempfile.mkdtemp(prefix="roi_demo_"))
    cams_show = ["top", "wrist_right"] + (["wrist_left"] if args.include_wrist_left else [])
    n_cols = 1 + 2 * len(["top", "wrist_right"]) + (1 if args.include_wrist_left else 0)
    # column order: [객체 label, top original, top ROI, wrist_right original, wrist_right ROI, (wrist_left)]
    col_labels = ["object", "top (original)", "top (ROI)", "wrist_right (original)", "wrist_right (ROI)"]
    if args.include_wrist_left:
        col_labels.append("wrist_left (unchanged)")

    fig, axes = plt.subplots(len(selected_eps), len(col_labels) - 1, figsize=(4 * (len(col_labels)-1), 3 * len(selected_eps)))
    if len(selected_eps) == 1:
        axes = axes.reshape(1, -1)

    for row_i, (cls, ep_row) in enumerate(selected_eps.items()):
        # 각 cam의 timestamp + file path 추출
        for col_i, (cam, kind) in enumerate([
            ("top", "original"), ("top", "roi"),
            ("wrist_right", "original"), ("wrist_right", "roi"),
        ] + ([("wrist_left", "unchanged")] if args.include_wrist_left else [])):
            file_idx = int(ep_row[f"videos/observation.images.{cam}/file_index"])
            ts_from = float(ep_row[f"videos/observation.images.{cam}/from_timestamp"])
            ts_to = float(ep_row[f"videos/observation.images.{cam}/to_timestamp"])
            ts_mid = (ts_from + ts_to) / 2

            if kind == "original":
                cam_dir = root / "videos" / f"observation.images.{cam}_original_backup" / "chunk-000"
            else:
                cam_dir = root / "videos" / f"observation.images.{cam}" / "chunk-000"

            video_path = cam_dir / f"file-{file_idx:03d}.mp4"
            tmp_png = tmp_dir / f"{cls}_{cam}_{kind}.png"
            if not video_path.exists():
                # ROI 아직 처리 안 됨 — 검정 placeholder
                axes[row_i, col_i].imshow(np.zeros((480, 640, 3), dtype=np.uint8))
                axes[row_i, col_i].set_title(f"{cls} {cam} {kind}\n(미처리)", fontsize=8)
                axes[row_i, col_i].axis("off")
                continue
            try:
                extract_frame_at_timestamp(video_path, ts_mid, tmp_png)
                img = cv2.imread(str(tmp_png))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[row_i, col_i].imshow(img)
                axes[row_i, col_i].set_title(f"{cls}\n{cam} {kind}\n(ep {int(ep_row['episode_index'])}, t={ts_mid:.1f}s)", fontsize=8)
                axes[row_i, col_i].axis("off")
            except Exception as e:
                axes[row_i, col_i].text(0.5, 0.5, f"err: {e}", ha="center", va="center")
                axes[row_i, col_i].axis("off")

    fig.suptitle("ROI demo — 5종 객체 × (원본 vs ROI)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"\n저장: {out_path}")


if __name__ == "__main__":
    main()
