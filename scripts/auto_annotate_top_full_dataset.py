"""B1 데이터 준비 — top view 전체 frame에 R4 YOLOv8n으로 자동 annotate.

학습 머신이 SmolVLA + bbox aux loss로 재학습할 때 사용할 supervision 데이터.

출력: parquet (episode_index, frame_index, global_index, bbox per class).

스키마:
  - episode_index: int
  - frame_index: int (episode 내 frame)
  - global_index: int (dataset 전체)
  - bbox_strawberry: list[float, 4] (x1,y1,x2,y2 normalized 0-1) or None
  - bbox_broccoli: same
  - bbox_grape: same
  - bbox_kiwi: same
  - bbox_pineapple: same
  - conf_strawberry / conf_broccoli / ... : float or None
  - n_detections: int (디버그용)

같은 클래스 박스가 여러 개면 highest confidence 하나만 저장 (대부분 상황 OK,
한 frame에 grape 송이 2개 같은 경우 손실 가능 — 학습 머신 측 schema 확인 후 조정).

배치 inference로 속도 향상.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from PIL import Image
from ultralytics import YOLO

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple", "bell_button"]


def chw_to_pil(t: torch.Tensor) -> Image.Image:
    arr = t.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="minssuung/store_play_v1_en")
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v1_en")
    ap.add_argument("--yolo-weights", default="/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt")
    ap.add_argument("--out-path", default="/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet")
    ap.add_argument("--cam", default="observation.images.top",
                    help="LeRobotDataset camera key (e.g., observation.images.top, observation.images.wrist_right)")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--episodes-start", type=int, default=0,
                    help="이 episode_index (포함)부터 처리. 기존 parquet과 concat 위해 분할 사용")
    ap.add_argument("--episodes-end", type=int, default=None,
                    help="이 episode_index (포함)까지만 처리. ablation 통제군 sub-set에 사용")
    ap.add_argument("--save-every", type=int, default=5000,
                    help="N frame마다 중간 parquet 저장 (작업 손실 방지)")
    args = ap.parse_args()
    cam_key = args.cam

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[init] loading YOLO: {args.yolo_weights}")
    yolo = YOLO(args.yolo_weights)

    print(f"[init] loading dataset: {args.repo_id}")
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root)
    n_frames = ds.num_frames
    print(f"[init] {n_frames} frames, {ds.num_episodes} episodes")

    ep_pd = ds.meta.episodes.to_pandas()
    # global_index → (episode_index, frame_index)
    print("[init] building global→ep/frame mapping")
    ep_from = {}
    for _, r in ep_pd.iterrows():
        ep_from[int(r["episode_index"])] = (int(r["dataset_from_index"]),
                                             int(r["dataset_to_index"]))

    # 결과 누적
    rows = []
    t_start = time.time()
    last_log = t_start

    batch_pils = []
    batch_meta = []  # [(global_idx, ep_idx, frame_idx), ...]

    def flush():
        if not batch_pils:
            return
        results = yolo.predict(batch_pils, conf=args.conf, iou=0.5,
                               verbose=False, device=args.device)
        for r, meta in zip(results, batch_meta):
            global_idx, ep_idx, frame_idx = meta
            row = {
                "episode_index": ep_idx,
                "frame_index": frame_idx,
                "global_index": global_idx,
                "n_detections": 0,
            }
            for c in CLASSES:
                row[f"bbox_{c}"] = None
                row[f"conf_{c}"] = None

            if r.boxes is not None and len(r.boxes):
                boxes = r.boxes.xyxy.cpu().numpy()  # px
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)
                scores = r.boxes.conf.cpu().numpy()
                W, H = batch_pils[0].size  # 모든 이미지 동일 크기 가정
                # 각 클래스의 highest conf 박스만 유지
                best_per_class: dict[int, tuple[np.ndarray, float]] = {}
                for box, cid, sc in zip(boxes, cls_ids, scores):
                    cid = int(cid)
                    if cid not in best_per_class or sc > best_per_class[cid][1]:
                        best_per_class[cid] = (box, float(sc))
                for cid, (box, sc) in best_per_class.items():
                    if cid >= len(CLASSES):
                        continue
                    cname = CLASSES[cid]
                    x1, y1, x2, y2 = box
                    row[f"bbox_{cname}"] = [
                        float(x1) / W, float(y1) / H,
                        float(x2) / W, float(y2) / H,
                    ]
                    row[f"conf_{cname}"] = float(sc)
                row["n_detections"] = len(boxes)
            rows.append(row)

    # ep 범위 제한
    target_n_frames = n_frames
    start_idx = 0
    if args.episodes_start > 0:
        ep_row_s = ep_pd[ep_pd["episode_index"] == args.episodes_start]
        if not ep_row_s.empty:
            start_idx = int(ep_row_s.iloc[0]["dataset_from_index"])
            print(f"[limit] ep {args.episodes_start}~ → frame {start_idx}부터 시작")
    if args.episodes_end is not None:
        ep_row = ep_pd[ep_pd["episode_index"] == args.episodes_end]
        if not ep_row.empty:
            target_n_frames = int(ep_row.iloc[0]["dataset_to_index"])
            print(f"[limit] ~ep {args.episodes_end} → frame {target_n_frames}까지 처리")

    # bbox 컬럼 explicit schema (None vs list[f64] 충돌 방지)
    schema = {
        "episode_index": pl.Int64,
        "frame_index": pl.Int64,
        "global_index": pl.Int64,
        "n_detections": pl.Int64,
    }
    for c in CLASSES:
        schema[f"bbox_{c}"] = pl.List(pl.Float64)
        schema[f"conf_{c}"] = pl.Float64

    def save_checkpoint():
        if not rows:
            return
        df_tmp = pl.DataFrame(rows, schema=schema)
        df_tmp.write_parquet(out_path)
        print(f"  [chkpt] {len(rows)} rows → {out_path.name}")

    for i in range(start_idx, target_n_frames):
        sample = ds[i]
        # global_idx → (ep_idx, frame_idx)
        global_idx = i
        ep_idx = int(sample["episode_index"].item())
        frame_idx = int(sample["frame_index"].item())
        pil = chw_to_pil(sample[cam_key])
        batch_pils.append(pil)
        batch_meta.append((global_idx, ep_idx, frame_idx))

        if len(batch_pils) >= args.batch:
            flush()
            batch_pils.clear()
            batch_meta.clear()

        if time.time() - last_log >= 10.0:
            elapsed = time.time() - t_start
            done = len(rows)
            rate = done / elapsed if elapsed > 0 else 0
            total = target_n_frames - start_idx
            eta = (total - done) / rate if rate > 0 else 0
            print(f"  [{done}/{total}] {rate:.1f} fps, eta {eta/60:.1f} min")
            last_log = time.time()

        # 주기적 중간 저장
        if len(rows) > 0 and len(rows) % args.save_every == 0:
            save_checkpoint()

    flush()
    batch_pils.clear()
    batch_meta.clear()

    print(f"\n[done] {len(rows)} annotations in {(time.time()-t_start)/60:.1f} min")

    # 최종 parquet 저장 (explicit schema)
    df = pl.DataFrame(rows, schema=schema)
    df.write_parquet(out_path)
    print(f"[done] saved {out_path} ({out_path.stat().st_size/1e6:.1f} MB)")

    # 통계
    print("\n=== detection 통계 ===")
    for c in CLASSES:
        n_present = df.filter(pl.col(f"bbox_{c}").is_not_null()).height
        print(f"  {c:<12}  {n_present}/{target_n_frames}  ({n_present/target_n_frames*100:.1f}%)")
    n_with_any = df.filter(pl.col("n_detections") > 0).height
    print(f"  any detection: {n_with_any}/{target_n_frames}  ({n_with_any/target_n_frames*100:.1f}%)")


if __name__ == "__main__":
    main()
