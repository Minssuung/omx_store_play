#!/usr/bin/env python3
"""ROI-masked RGB 비디오 생성 (F4 phase4).

각 ep의 task → target class → 그 class bbox 외부를 검정으로 마스킹한 RGB 비디오 생성.
- top, wrist_right: ROI-masked
- wrist_left: 미처리 (일반 RGB 유지)

원본 RGB 비디오는 `*_original_backup/` 폴더에 복사돼 있음. 거기서 frame 읽음.
출력은 `videos/observation.images.{top,wrist_right}/` 에 in-place 덮어쓰기.

학습 mask 분포와의 일관성:
- 학습 시 bbox annotation (R7 YOLO) 사용
- 추론 시도 같은 R7 YOLO 사용 → 분포 일치

사용 예:
    python scripts/gen_roi_masked_videos.py
    python scripts/gen_roi_masked_videos.py --cams top  # top만
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import polars as pl

YOLO_CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple", "bell_button"]


def prompt_to_target(prompt: str) -> str | None:
    p = prompt.lower().strip()
    for c in sorted(YOLO_CLASSES, key=len, reverse=True):
        if c.replace("_", " ") in p or c in p:
            return c
    return None


def apply_roi_mask(rgb_bgr: np.ndarray, bboxes: list, pad: int, W: int, H: int) -> np.ndarray:
    """bbox 외부를 검정으로 마스킹. bboxes 비어있으면 전체 검정.
    각 bbox는 (x1,y1,x2,y2) normalized 0~1. 여러 bbox의 합집합 영역 keep.
    """
    out = np.zeros_like(rgb_bgr)
    for bbox in bboxes:
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        x1 = max(0, int(x1 * W) - pad)
        y1 = max(0, int(y1 * H) - pad)
        x2 = min(W, int(x2 * W) + pad)
        y2 = min(H, int(y2 * H) + pad)
        if x2 <= x1 or y2 <= y1:
            continue
        out[y1:y2, x1:x2] = rgb_bgr[y1:y2, x1:x2]
    return out


def process_one_cam(
    cam: str,
    bbox_parquet: Path,
    ep_df: pd.DataFrame,
    backup_dir: Path,
    out_dir: Path,
    W: int,
    H: int,
    fps: int,
    pad: int,
    codec: str,
):
    """한 cam(top 또는 wrist_right)에 대해 모든 video file 처리."""
    print(f"\n=== {cam} ===")
    print(f"  backup: {backup_dir}")
    print(f"  output: {out_dir}")
    bbox_paths_list = bbox_parquet if isinstance(bbox_parquet, list) else [bbox_parquet]
    print(f"  bbox parquets: {[Path(p).name for p in bbox_paths_list]}")

    # 여러 annotation parquet (예: ep0_344 + ep345_394) 합쳐 로드
    bbox_paths = bbox_parquet if isinstance(bbox_parquet, list) else [bbox_parquet]
    bbox_dfs = [pl.read_parquet(p) for p in bbox_paths if Path(p).exists()]
    if not bbox_dfs:
        sys.exit(f"ERROR: bbox annotation parquet 없음: {bbox_paths}")
    bbox_df = pl.concat(bbox_dfs)
    print(f"  bbox annotation parquets loaded: {len(bbox_dfs)}")
    bbox_lookup: dict[tuple[int, int], dict] = {
        (int(r["episode_index"]), int(r["frame_index"])): r
        for r in bbox_df.iter_rows(named=True)
    }
    print(f"  bbox lookup rows: {len(bbox_lookup)}")

    # wrist_right cam은 target + bell_button 둘 다 keep. top은 target만.
    extra_keep_classes = ["bell_button"] if cam == "wrist_right" else []

    chunk_col = f"videos/observation.images.{cam}/chunk_index"
    file_col = f"videos/observation.images.{cam}/file_index"
    if chunk_col not in ep_df.columns:
        sys.exit(f"ERROR: episodes parquet에 {chunk_col} 컬럼 없음")
    groups = ep_df.groupby([chunk_col, file_col], sort=True)
    print(f"  total video files: {len(groups)}")

    t_cam_start = time.time()
    total_frames = 0
    for (ch, fi), g in groups:
        in_path = backup_dir / f"chunk-{int(ch):03d}" / f"file-{int(fi):03d}.mp4"
        out_path = out_dir / f"chunk-{int(ch):03d}" / f"file-{int(fi):03d}.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if not in_path.exists():
            print(f"  ⚠️ 백업 누락: {in_path}")
            continue

        # 입력 디코더 (av1 → bgr24 raw to stdin pipe)
        in_proc = subprocess.Popen(
            [
                "ffmpeg", "-v", "error", "-i", str(in_path),
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
            ],
            stdout=subprocess.PIPE,
        )
        # 출력 인코더 (bgr24 stdin → av1 mp4)
        out_proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                "-fps_mode", "passthrough",
                "-c:v", codec, "-pix_fmt", "yuv420p",
                "-preset", "8", "-crf", "35", "-g", "30",
                str(out_path),
            ],
            stdin=subprocess.PIPE,
        )

        frame_size = W * H * 3
        zero_frame_bytes = np.zeros((H, W, 3), dtype=np.uint8).tobytes()
        file_frames = 0
        for _, ep_row in g.iterrows():
            ep_idx = int(ep_row["episode_index"])
            length = int(ep_row["length"])
            # 이 ep의 target class — episodes의 'tasks' 컬럼은 list, 첫 원소
            task = ep_row["tasks"][0] if len(ep_row["tasks"]) else ""
            target = prompt_to_target(task)
            keep_cols = ([f"bbox_{target}"] if target else []) + [
                f"bbox_{c}" for c in extra_keep_classes
            ]

            for fr_idx in range(length):
                raw = in_proc.stdout.read(frame_size)
                if len(raw) != frame_size:
                    print(f"  ⚠️ ep {ep_idx} frame {fr_idx}: 디코드 부족 ({len(raw)}/{frame_size})")
                    break
                frame_bgr = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3).copy()

                bboxes = []
                row = bbox_lookup.get((ep_idx, fr_idx))
                if row is not None:
                    for col in keep_cols:
                        b = row.get(col)
                        if b is not None:
                            bboxes.append(tuple(b))
                roi = apply_roi_mask(frame_bgr, bboxes, pad, W, H)
                out_proc.stdin.write(roi.tobytes())
                file_frames += 1

        # 남은 garbage padding frame은 zero로 그대로 통과
        # (lerobot-record가 ep 끝에 인코더 잔류 frame 남김. 백업과 frame count 일치 위해 필수.
        #  메모리: rgb_video_ep_end_garbage_padding 참고)
        padding_frames = 0
        while True:
            raw = in_proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break
            out_proc.stdin.write(zero_frame_bytes)
            padding_frames += 1
        if padding_frames > 0:
            print(f"    + zero padding frames: {padding_frames}")

        in_proc.stdout.close()
        in_proc.wait()
        out_proc.stdin.close()
        out_proc.wait()

        total_frames += file_frames
        size_mb = out_path.stat().st_size / 1e6
        elapsed = time.time() - t_cam_start
        print(f"  chunk{int(ch):03d} file{int(fi):03d}: {file_frames} frames → {out_path.name} "
              f"({size_mb:.1f} MB)  [cam total {total_frames} frames, {elapsed:.0f}s]")

    print(f"  ✅ {cam} done: {total_frames} frames, {time.time()-t_cam_start:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v2_en")
    ap.add_argument("--cams", nargs="+", default=["top", "wrist_right"],
                    help="처리할 cam (top, wrist_right 둘 다 기본)")
    ap.add_argument("--pad", type=int, default=20,
                    help="bbox padding (픽셀). grasp 안전 마진. 학습 mask는 12였지만 ROI는 잘리면 망해서 더 크게")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--codec", default="libsvtav1")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    meta = root / "meta"

    # episodes parquet — ep → task + 비디오 file_index 매핑
    ep_files = sorted((meta / "episodes" / "chunk-000").glob("file-*.parquet"))
    ep_df = pd.concat([pd.read_parquet(f) for f in ep_files], ignore_index=True)
    print(f"[init] episodes: {len(ep_df)}")
    print(f"[init] task distribution:")
    task_counts = ep_df["tasks"].apply(lambda x: x[0]).value_counts().sort_index()
    for t, c in task_counts.items():
        print(f"  {c:3d}  {t}")

    # 여러 ep range로 분할된 annotation parquet를 list로 받음
    CAM_TO_BBOX_PARQUETS = {
        "top": [
            "auto_annotations_top_r7_ep0_344.parquet",
            "auto_annotations_top_r7_ep345_394.parquet",
            "auto_annotations_top_r7_ep395_424.parquet",
        ],
        "wrist_right": [
            "auto_annotations_wrist_right_r7_ep0_344.parquet",
            "auto_annotations_wrist_right_r7_ep345_394.parquet",
            "auto_annotations_wrist_right_r7_ep395_424.parquet",
        ],
    }

    for cam in args.cams:
        if cam not in CAM_TO_BBOX_PARQUETS:
            print(f"⚠️ unknown cam: {cam}, skip")
            continue
        bbox_parquets = [meta / p for p in CAM_TO_BBOX_PARQUETS[cam]]
        backup_dir = root / "videos" / f"observation.images.{cam}_original_backup"
        out_dir = root / "videos" / f"observation.images.{cam}"
        if not backup_dir.exists():
            sys.exit(f"ERROR: 백업 디렉토리 없음 — {backup_dir}. 백업 먼저 진행하세요.")
        process_one_cam(
            cam=cam,
            bbox_parquet=bbox_parquets,
            ep_df=ep_df,
            backup_dir=backup_dir,
            out_dir=out_dir,
            W=args.width, H=args.height, fps=args.fps,
            pad=args.pad, codec=args.codec,
        )

    print("\n[done] ROI-masked RGB videos generated.")


if __name__ == "__main__":
    main()
