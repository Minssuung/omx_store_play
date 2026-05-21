"""ablation phase3 dataset의 data parquet에 bbox target 컬럼 추가.

추가되는 컬럼 (frame당):
  bbox.camera1       : list[float] shape (6, 4) flatten → (24,) for parquet (재로딩 시 reshape)
                      각 클래스 [x1, y1, x2, y2] normalized 0~1. 미검출 클래스는 [0,0,0,0].
  bbox.camera1_mask  : list[int] shape (6,)  1 if class detected else 0
  bbox.camera3       : 동일 (wrist_right)
  bbox.camera3_mask  : 동일

키 prefix 'bbox.' 는 OBS_STR("observation") 회피라 LeRobot 자동 STATE 분류 + 정규화에 안 걸림.

또 info.json features에 등록 (LeRobotDataset 로딩 시 컬럼 yield 위해).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple", "bell_button"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="/home/kyle/omx_store_play/datasets/store_play_v2_en_phase3")
    ap.add_argument("--src", default="/home/kyle/omx_store_play/datasets/store_play_v2_en")
    ap.add_argument("--top-parquet", default="auto_annotations_top_r7_ep0_344.parquet")
    ap.add_argument("--wrist-parquet", default="auto_annotations_wrist_right_r7_ep0_344.parquet")
    args = ap.parse_args()
    # 짧은 키 이름 매핑 (modeling의 img_short = camera1/camera3과 일치)
    CAM_MAP = {
        "camera1": args.top_parquet,          # top
        "camera3": args.wrist_parquet,        # wrist_right
    }

    dst = Path(args.dst)
    src = Path(args.src)

    # bbox parquet들 로드 후 {(ep_idx, frame_idx): {class: bbox}} 인덱싱
    print("[1/3] bbox parquet 로딩")
    lookups = {}
    for cam_short, parquet_name in CAM_MAP.items():
        df = pl.read_parquet(src / "meta" / parquet_name)
        d = {}
        for r in df.iter_rows(named=True):
            key = (int(r["episode_index"]), int(r["frame_index"]))
            bbox_flat = np.zeros(len(CLASSES) * 4, dtype=np.float32)
            mask = np.zeros(len(CLASSES), dtype=np.int64)
            for ci, c in enumerate(CLASSES):
                bb = r[f"bbox_{c}"]
                if bb is not None:
                    bbox_flat[ci*4:(ci+1)*4] = bb
                    mask[ci] = 1
            d[key] = (bbox_flat.tolist(), mask.tolist())
        lookups[cam_short] = d
        print(f"  {cam_short}: {len(d)} frames")

    # 모든 data parquet 재작성 — bbox 컬럼 추가
    # ablation phase3는 symlink라 직접 write하면 원본 손상 위험.
    # → symlink 제거 후 원본 file copy → bbox 컬럼 추가 후 다시 write
    print("\n[2/3] data parquet 재작성 (symlink → real file + bbox columns)")
    data_dir = dst / "data" / "chunk-000"
    n_total = 0
    for parquet_path in sorted(data_dir.glob("file-*.parquet")):
        if parquet_path.is_symlink():
            real_src = parquet_path.resolve()
            parquet_path.unlink()
            shutil.copy(real_src, parquet_path)
        df = pd.read_parquet(parquet_path)
        # 각 frame마다 bbox 컬럼 채우기
        for cam_short in CAM_MAP.keys():
            lookup = lookups[cam_short]
            bbox_col = []
            mask_col = []
            for _, row in df.iterrows():
                key = (int(row["episode_index"]), int(row["frame_index"]))
                bb, mk = lookup.get(key, ([0.0]*24, [0]*6))
                bbox_col.append(bb)
                mask_col.append(mk)
            df[f"bbox.{cam_short}"] = bbox_col
            df[f"bbox.{cam_short}_mask"] = mask_col
        df.to_parquet(parquet_path, index=False)
        n_total += len(df)
        print(f"  {parquet_path.name}: {len(df)} rows + 4 new cols")
    print(f"  총 {n_total} rows 갱신")

    # info.json features에 bbox 컬럼 등록
    print("\n[3/3] info.json features 갱신")
    info_path = dst / "meta" / "info.json"
    info = json.load(open(info_path))
    for cam_short in CAM_MAP.keys():
        info["features"][f"bbox.{cam_short}"] = {
            "dtype": "float32",
            "shape": [len(CLASSES) * 4],  # flatten (6,4) → (24,). 학습 시 modeling에서 reshape
            "names": None,
        }
        info["features"][f"bbox.{cam_short}_mask"] = {
            "dtype": "int64",
            "shape": [len(CLASSES)],
            "names": None,
        }
    json.dump(info, open(info_path, "w"), indent=4)
    print(f"  features 갱신: {[f'bbox.{c}' for c in CAM_MAP]}")
    print(f"\n[done] ablation dataset에 bbox target 통합 완료")


if __name__ == "__main__":
    main()
