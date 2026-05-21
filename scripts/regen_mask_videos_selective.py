"""특정 file index의 mask 비디오만 재생성 (libsvtav1 frame drop fix).

gen_mask_videos_ep0_99.py가 file-000/-014/-020에서 frame을 drop함 (libsvtav1
마지막 GOP flush 누락). 이 스크립트는 지정한 file index만 다시 만들고
ffprobe로 frame count 검증.

수정사항:
  - `-fps_mode passthrough` 추가 → 입력 timestamp 그대로 통과
  - 인코딩 후 frame count == expected 검증 (다르면 RuntimeError)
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
    ap.add_argument("--top-parquet", default="auto_annotations_top_r7_ep0_344.parquet")
    ap.add_argument("--wrist-parquet", default="auto_annotations_wrist_right_r7_ep0_344.parquet")
    ap.add_argument("--file-indices", type=int, nargs="+", required=True,
                    help="재생성할 file index (예: 0 14 20 또는 21 22 ... 71)")
    ap.add_argument("--max-episode", type=int, default=344,
                    help="처리할 max episode_index (기본: v2_en 전체 344)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--codec", default="libsvtav1")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    meta = root / "meta"

    ep_files = sorted((meta / "episodes" / "chunk-000").glob("file-*.parquet"))
    ep_df = pd.concat([pd.read_parquet(f) for f in ep_files], ignore_index=True)
    ep_df = ep_df[ep_df["episode_index"] <= args.max_episode]

    top_df = pl.read_parquet(meta / args.top_parquet)
    wrist_df = pl.read_parquet(meta / args.wrist_parquet)

    def row_dict(df):
        return {(int(r["episode_index"]), int(r["frame_index"])): r for r in df.iter_rows(named=True)}

    top_lookup = row_dict(top_df)
    wrist_lookup = row_dict(wrist_df)

    def make_mask(row, W=args.width, H=args.height):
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
            "-fps_mode", "passthrough",
            "-c:v", args.codec,
            "-pix_fmt", "yuv420p",
            "-preset", "8",
            "-crf", "35",
            "-g", "30",
            str(out_path),
        ]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def verify_frame_count(path, expected):
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames",
             "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True
        )
        got = int(out.stdout.strip())
        return got, expected, got == expected

    for cam_key, lookup in [
        ("mask_top", top_lookup),
        ("mask_wrist_right", wrist_lookup),
    ]:
        chunk_col = "videos/observation.images.top/chunk_index"
        file_col = "videos/observation.images.top/file_index"
        groups = ep_df.groupby([chunk_col, file_col], sort=True)

        for (ch, fi), g in groups:
            if int(fi) not in args.file_indices:
                continue
            out_path = root / "videos" / f"observation.images.{cam_key}" / f"chunk-{int(ch):03d}" / f"file-{int(fi):03d}.mp4"
            print(f"\n=== regen {cam_key} chunk{int(ch):03d}/file-{int(fi):03d} ===")

            ff = open_ffmpeg(out_path)
            expected_frames = 0
            zero_frame = np.zeros((args.height, args.width, 3), dtype=np.uint8).tobytes()
            for _, ep_row in g.iterrows():
                ep_idx = int(ep_row["episode_index"])
                length = int(ep_row["length"])
                ts_from = float(ep_row["videos/observation.images.top/from_timestamp"])
                ts_to = float(ep_row["videos/observation.images.top/to_timestamp"])
                # RGB가 ep 끝에 추가로 갖고 있는 garbage frame 수 → mask에 padding
                pad = round((ts_to - ts_from) * args.fps - length)
                for fr_idx in range(length):
                    row = lookup.get((ep_idx, fr_idx))
                    m = make_mask(row)
                    ff.stdin.write(m.tobytes())
                    expected_frames += 1
                for _ in range(max(0, pad)):
                    ff.stdin.write(zero_frame)
                    expected_frames += 1
                if pad > 0:
                    print(f"  ep {ep_idx}: +{pad} zero padding")
            ff.stdin.close()
            ff.wait()

            got, exp, ok = verify_frame_count(out_path, expected_frames)
            size_mb = out_path.stat().st_size / 1e6
            status = "✅" if ok else "❌"
            print(f"  {status} expected={exp}, got={got}, size={size_mb:.1f}MB → {out_path.name}")
            if not ok:
                raise RuntimeError(f"frame count mismatch: {out_path}")

    print("\n[done] all regenerated files verified.")


if __name__ == "__main__":
    main()
