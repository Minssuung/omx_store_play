#!/usr/bin/env python3
"""ROI demo clip 생성 — 5종 객체 각자 wrist_right + top ROI 비디오를 h264 mp4로 transcode.

신규 ep(>=345) 우선 선택 (없으면 기존 ep). ep의 from_timestamp부터 15초.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
ROOT = Path("/home/kyle/omx_store_play/datasets/store_play_v2_en")
OUT_DIR = Path("/home/kyle/omx_store_play/.run_logs/roi_verify/playable")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    ep_files = sorted((ROOT/'meta/episodes/chunk-000').glob('file-*.parquet'))
    ep_df = pd.concat([pd.read_parquet(f) for f in ep_files], ignore_index=True)
    ep_df['task'] = ep_df['tasks'].apply(lambda x: x[0] if len(x) else None)

    for cls in CLASSES:
        # ep 395+ (2차 신규) → 345+ (1차 신규) → 모든 ep 순으로 fallback
        match = ep_df[(ep_df['task'] == f"give me {cls}") & (ep_df['episode_index'] >= 395)]
        if len(match) == 0:
            match = ep_df[(ep_df['task'] == f"give me {cls}") & (ep_df['episode_index'] >= 345)]
        if len(match) == 0:
            match = ep_df[ep_df['task'] == f"give me {cls}"]
        if len(match) == 0:
            print(f"  ⚠️ no ep for {cls}")
            continue
        ep_row = match.iloc[0]
        ep_idx = int(ep_row['episode_index'])

        for cam in ['top', 'wrist_right']:
            file_idx = int(ep_row[f"videos/observation.images.{cam}/file_index"])
            ts_from = float(ep_row[f"videos/observation.images.{cam}/from_timestamp"])
            ts_to = float(ep_row[f"videos/observation.images.{cam}/to_timestamp"])
            duration = min(ts_to - ts_from, 15.0)

            src = ROOT / "videos" / f"observation.images.{cam}" / "chunk-000" / f"file-{file_idx:03d}.mp4"
            dst = OUT_DIR / f"{cls}_{cam}_roi_ep{ep_idx:03d}.mp4"
            if not src.exists():
                print(f"  ⚠️ missing source: {src}")
                continue

            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{ts_from:.3f}", "-i", str(src),
                "-t", f"{duration:.3f}",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-pix_fmt", "yuv420p",
                str(dst)
            ], check=True)
            print(f"  {cls} {cam} ep{ep_idx}: {dst.name} ({dst.stat().st_size/1e6:.1f}MB)")

    print("\n=== 결과 위치 ===")
    print(f"  {OUT_DIR}")
    for p in sorted(OUT_DIR.glob('*_roi_*.mp4')):
        print(f"    {p.name}")


if __name__ == "__main__":
    main()
