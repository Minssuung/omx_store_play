"""ablation 데이터셋 빌드 — v2_en ep 0~99 + mask_top + mask_wrist_right.

전략: symlink (디스크 절약, 원본 v2_en 보존)
  - data/chunk-000/file-000~020.parquet → v2_en 원본 symlink
  - videos/observation.images.{top,wrist_left,wrist_right}/... → v2_en 원본 symlink
  - videos/observation.images.{mask_top,mask_wrist_right}/... → v2_en 원본 symlink (방금 생성됨)
  - meta/info.json → 새로 생성 (features 확장, total=100ep)
  - meta/tasks.parquet → ep 0~99 unique task만
  - meta/episodes/chunk-000/file-000.parquet → ep 0~99만 + mask video file 컬럼 추가
  - meta/stats.json → v2_en symlink (간단화, 필요 시 재계산)

원본 v2_en이 ep 0~99 + file-000~020 1:1 대응 검증 완료.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/kyle/omx_store_play/datasets/store_play_v2_en")
    ap.add_argument("--dst", default="/home/kyle/omx_store_play/datasets/store_play_v2_en_ablation_phase3")
    ap.add_argument("--episodes-end", type=int, default=99)
    ap.add_argument("--mask-cams", nargs="+", default=["mask_top", "mask_wrist_right"])
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    last_ep = args.episodes_end
    last_file_idx = (last_ep // 5)  # ep 0~4 = file 0, ep 5~9 = file 1, ... ep 95~99 = file 19
    # 실제로는 ep 51 삭제 후 재인덱싱이라 file_index 정확히 계산 필요
    # → episode meta에서 last_ep의 file_index 읽어 계산
    src_ep_files = sorted((src / "meta" / "episodes" / "chunk-000").glob("file-*.parquet"))
    ep_df_all = pd.concat([pd.read_parquet(f) for f in src_ep_files], ignore_index=True)
    last_data_file = int(ep_df_all[ep_df_all["episode_index"] == last_ep].iloc[0]["data/file_index"])
    print(f"[init] ep 0~{last_ep} (n={last_ep+1}), data file 0~{last_data_file}")

    if dst.exists():
        print(f"[warn] dst already exists: {dst}")
        ans = input("overwrite? (y/N): ").strip().lower()
        if ans != "y":
            return
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    print(f"[init] dst: {dst}")

    def symlink_to_src(rel: str):
        """src/<rel> → dst/<rel> symlink"""
        src_p = src / rel
        dst_p = dst / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        if src_p.is_dir():
            dst_p.symlink_to(src_p)
        else:
            dst_p.symlink_to(src_p)

    # 1) data/chunk-000/file-000~last_data_file.parquet
    for i in range(last_data_file + 1):
        symlink_to_src(f"data/chunk-000/file-{i:03d}.parquet")
    print(f"[data] symlinked {last_data_file+1} parquet files")

    # 2) videos — RGB 3 카메라 (top, wrist_left, wrist_right)
    rgb_cams = ["observation.images.top", "observation.images.wrist_left", "observation.images.wrist_right"]
    for cam in rgb_cams:
        for i in range(last_data_file + 1):
            symlink_to_src(f"videos/{cam}/chunk-000/file-{i:03d}.mp4")
    print(f"[videos rgb] symlinked {len(rgb_cams) * (last_data_file+1)} files")

    # 3) videos — mask 2 카메라
    for cam_short in args.mask_cams:
        cam = f"observation.images.{cam_short}"
        for i in range(last_data_file + 1):
            symlink_to_src(f"videos/{cam}/chunk-000/file-{i:03d}.mp4")
    print(f"[videos mask] symlinked {len(args.mask_cams) * (last_data_file+1)} files")

    # 4) meta — info.json 새로 생성 (features 확장)
    info = json.load(open(src / "meta" / "info.json"))
    # 새 mask feature 추가 (top 형식 그대로 카피)
    top_feat = info["features"]["observation.images.top"]
    for cam_short in args.mask_cams:
        info["features"][f"observation.images.{cam_short}"] = {
            "dtype": "video",
            "shape": top_feat["shape"],
            "names": top_feat["names"],
            "info": dict(top_feat["info"]),  # av1, 640x480, 30fps 동일
        }
    # ep 0~99 frame 수 계산
    sub_ep = ep_df_all[ep_df_all["episode_index"] <= last_ep]
    total_frames = int(sub_ep["length"].sum())
    info["total_episodes"] = last_ep + 1
    info["total_frames"] = total_frames
    info["splits"] = {"train": f"0:{last_ep+1}"}
    # tasks 수 재계산 (ep 0~99에 등장하는 unique task)
    sub_tasks = set()
    for ts in sub_ep["tasks"]:
        sub_tasks.update(ts)
    info["total_tasks"] = len(sub_tasks)
    (dst / "meta").mkdir(exist_ok=True)
    json.dump(info, open(dst / "meta" / "info.json", "w"), indent=4)
    print(f"[meta info] total_episodes={info['total_episodes']}, total_frames={info['total_frames']}, total_tasks={info['total_tasks']}")

    # 5) meta/tasks.parquet — ep 0~99의 unique task만
    src_tasks = pd.read_parquet(src / "meta" / "tasks.parquet")
    sub_task_df = src_tasks[src_tasks.index.isin(list(sub_tasks))]
    if sub_task_df.empty:
        # 가능성: task가 index column이 아닐 수도. column 확인
        src_tasks_reset = src_tasks.reset_index()
        if "task" in src_tasks_reset.columns:
            sub_task_df = src_tasks_reset[src_tasks_reset["task"].isin(list(sub_tasks))].set_index("task")
    sub_task_df.to_parquet(dst / "meta" / "tasks.parquet")
    print(f"[meta tasks] {len(sub_task_df)} tasks")

    # 6) meta/episodes/chunk-000/file-000.parquet — ep 0~99 + mask video 컬럼 추가
    sub_ep = sub_ep.copy().reset_index(drop=True)
    # mask video file 컬럼 추가 (top과 동일 chunk_index/file_index/from_timestamp/to_timestamp)
    for cam_short in args.mask_cams:
        new_cam = f"videos/observation.images.{cam_short}"
        # top 컬럼들 카피
        sub_ep[f"{new_cam}/chunk_index"] = sub_ep["videos/observation.images.top/chunk_index"]
        sub_ep[f"{new_cam}/file_index"] = sub_ep["videos/observation.images.top/file_index"]
        sub_ep[f"{new_cam}/from_timestamp"] = sub_ep["videos/observation.images.top/from_timestamp"]
        sub_ep[f"{new_cam}/to_timestamp"] = sub_ep["videos/observation.images.top/to_timestamp"]
    out_ep_path = dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    out_ep_path.parent.mkdir(parents=True, exist_ok=True)
    sub_ep.to_parquet(out_ep_path)
    print(f"[meta episodes] {len(sub_ep)} rows, +{2*4} mask columns")

    # 7) stats.json — v2_en 그대로 symlink (간단화)
    symlink_to_src("meta/stats.json")
    print(f"[meta stats] symlink to src")

    print(f"\n[done] {dst}")
    print(f"  size: {sum(f.stat().st_size for f in dst.rglob('*') if f.is_file()) / 1e6:.2f} MB (meta only — videos/data는 symlink)")


if __name__ == "__main__":
    main()
