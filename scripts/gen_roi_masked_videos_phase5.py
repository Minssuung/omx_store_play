#!/usr/bin/env python3
"""phase5 ROI-masked RGB 비디오 생성 — R8 YOLOv8n + cam별 정책.

phase4 → phase5 변경:
- YOLO: R7 (6-class) → R8 (7-class, plate 추가)
- 3 cam 모두 ROI 처리 (wrist_left 새로 추가)
- cam별 keep 정책:
    top:         target fruit (prompt 의존) + plate (항상)
    wrist_left:  plate only (항상)
    wrist_right: target fruit (prompt 의존) + bell_button (항상)
- annotation parquet 별도 안 만들고 onthefly R8 inference

입력 video는 *_original_backup 에서 읽고, 결과는 observation.images.{cam}/ 에 in-place 덮어쓰기.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

YOLO_CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple", "bell_button", "plate"]
FRUITS = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]

# cam별 keep 정책
CAM_POLICY = {
    "top":         {"keep_target_fruit": True,  "always_keep": ["plate"]},
    "wrist_left":  {"keep_target_fruit": False, "always_keep": ["plate"]},
    "wrist_right": {"keep_target_fruit": True,  "always_keep": ["bell_button"]},
}


def prompt_to_target(prompt: str) -> str | None:
    p = prompt.lower().strip()
    for c in sorted(FRUITS, key=len, reverse=True):
        if c in p:
            return c
    return None


def apply_roi_mask(rgb_bgr: np.ndarray, bboxes_pixel: list, pad: int, W: int, H: int) -> np.ndarray:
    """bbox 외부를 검정. bboxes_pixel는 (x1,y1,x2,y2) absolute pixel."""
    out = np.zeros_like(rgb_bgr)
    for bbox in bboxes_pixel:
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        x1 = max(0, int(x1) - pad)
        y1 = max(0, int(y1) - pad)
        x2 = min(W, int(x2) + pad)
        y2 = min(H, int(y2) + pad)
        if x2 <= x1 or y2 <= y1:
            continue
        out[y1:y2, x1:x2] = rgb_bgr[y1:y2, x1:x2]
    return out


def _iou(a, b):
    """xyxy bbox IoU."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    a_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    b_area = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = a_area + b_area - inter
    return inter / union if union > 0 else 0.0


class PlateTracker:
    """Plate-only bbox tracker (motion-tolerant).
    - 첫 frame plate detect는 모두 keep
    - 이후 frame: 이전 N frame bbox를 `expand_px`만큼 확장한 영역과 IoU > iou_thr 매칭 시 keep
    - 정상 이동 (사람이 plate 옮김)은 expand 허용 범위 내에서 따라감
    - false positive (random 위치)는 history와 매칭 안 됨 → 거부
    """
    def __init__(self, history_len: int = 10, iou_thr: float = 0.1, expand_px: int = 100):
        from collections import deque
        self.history = deque(maxlen=history_len)
        self.iou_thr = iou_thr
        self.expand_px = expand_px

    def reset(self):
        self.history.clear()

    def _expand(self, b):
        return (b[0] - self.expand_px, b[1] - self.expand_px,
                b[2] + self.expand_px, b[3] + self.expand_px)

    def update(self, current_plate_bboxes: list) -> list:
        if not self.history:
            self.history.append(list(current_plate_bboxes))
            return list(current_plate_bboxes)
        past_expanded = [self._expand(b) for fr in self.history for b in fr]
        confirmed = [b for b in current_plate_bboxes
                     if any(_iou(b, e) > self.iou_thr for e in past_expanded)]
        self.history.append(confirmed)
        return confirmed


def select_bboxes(results, always_keep: list[str], target_fruit: str | None,
                  plate_tracker: "PlateTracker | None" = None) -> list:
    """장면 가정에 맞춰 class별 instance 수 제한:
    - plate: 최대 2개 (top-2 confidence) — 매트 옆 + 사람 손에 든 plate 동시 가능
    - 나머지 (fruit, bell_button): best 1개씩 (single-object scene)
    """
    r = results
    bboxes: list[tuple] = []
    if r.boxes is None or len(r.boxes) == 0:
        return bboxes
    boxes = r.boxes.xyxy.cpu().numpy()
    cls_ids = r.boxes.cls.cpu().numpy().astype(int)
    confs = r.boxes.conf.cpu().numpy()

    def box_tuple(i):
        x1, y1, x2, y2 = boxes[i]
        return (float(x1), float(y1), float(x2), float(y2))

    # plate: dual conf threshold (1번째 0.25, 2번째 0.55) + optional tracker
    PLATE_CONF_2ND = 0.55
    if "plate" in always_keep:
        plate_id = YOLO_CLASSES.index("plate")
        plate_idxs = [i for i, c in enumerate(cls_ids) if int(c) == plate_id]
        plate_idxs.sort(key=lambda i: -confs[i])
        candidate_plates = []
        if plate_idxs:
            candidate_plates.append(box_tuple(plate_idxs[0]))
        if len(plate_idxs) >= 2 and confs[plate_idxs[1]] >= PLATE_CONF_2ND:
            candidate_plates.append(box_tuple(plate_idxs[1]))
        # tracker로 false positive 거부 (ep 시작 시 reset 필요)
        if plate_tracker is not None:
            candidate_plates = plate_tracker.update(candidate_plates)
        bboxes.extend(candidate_plates)
    # bell_button (및 plate 아닌 always_keep): best 1
    for cls in always_keep:
        if cls == "plate":
            continue
        cid_target = YOLO_CLASSES.index(cls)
        best_conf, best_i = -1.0, None
        for i, cid in enumerate(cls_ids):
            if int(cid) == cid_target and confs[i] > best_conf:
                best_conf = confs[i]
                best_i = i
        if best_i is not None:
            bboxes.append(box_tuple(best_i))
    # target fruit: best 1
    if target_fruit is not None:
        target_id = YOLO_CLASSES.index(target_fruit)
        best_conf, best_i = -1.0, None
        for i, cid in enumerate(cls_ids):
            if int(cid) == target_id and confs[i] > best_conf:
                best_conf = confs[i]
                best_i = i
        if best_i is not None:
            bboxes.append(box_tuple(best_i))
    return bboxes


def process_one_cam(
    cam: str,
    yolo: YOLO,
    ep_df: pd.DataFrame,
    backup_dir: Path,
    out_dir: Path,
    W: int, H: int, fps: int, pad: int, codec: str, conf: float,
):
    policy = CAM_POLICY[cam]
    print(f"\n=== {cam} ===")
    print(f"  policy: target_fruit={policy['keep_target_fruit']}, always_keep={policy['always_keep']}")
    print(f"  backup: {backup_dir}")
    print(f"  output: {out_dir}")

    chunk_col = f"videos/observation.images.{cam}/chunk_index"
    file_col = f"videos/observation.images.{cam}/file_index"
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

        # decoder (av1 → bgr24 raw)
        in_proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(in_path),
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
            stdout=subprocess.PIPE,
        )
        # encoder (bgr24 → av1 mp4)
        out_proc = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
             "-r", str(fps), "-i", "-",
             "-fps_mode", "passthrough",
             "-c:v", codec, "-pix_fmt", "yuv420p",
             "-preset", "8", "-crf", "35", "-g", "30",
             str(out_path)],
            stdin=subprocess.PIPE,
        )

        frame_size = W * H * 3
        zero_frame_bytes = np.zeros((H, W, 3), dtype=np.uint8).tobytes()
        file_frames = 0
        for _, ep_row in g.iterrows():
            ep_idx = int(ep_row["episode_index"])
            length = int(ep_row["length"])
            task = ep_row["tasks"][0] if len(ep_row["tasks"]) else ""
            target = prompt_to_target(task)

            # ep 단위로 plate tracker reset (false positive 거부, occlusion 자연 처리)
            plate_tracker = PlateTracker(history_len=10, iou_thr=0.3) \
                if "plate" in policy["always_keep"] else None

            # 각 frame YOLO inference + plate tracking
            for fr_idx in range(length):
                raw = in_proc.stdout.read(frame_size)
                if len(raw) != frame_size:
                    print(f"  ⚠️ ep {ep_idx} frame {fr_idx}: 디코드 부족 ({len(raw)}/{frame_size})")
                    break
                frame_bgr = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3).copy()

                # YOLO inference (single frame)
                results = yolo.predict(frame_bgr, conf=conf, iou=0.5, verbose=False)
                r = results[0]
                target_fruit = target if policy["keep_target_fruit"] else None
                # tracker 비활성 (None) — R11 detect 그대로, dual threshold만
                bboxes = select_bboxes(r, policy["always_keep"], target_fruit, None)

                roi = apply_roi_mask(frame_bgr, bboxes, pad, W, H)
                out_proc.stdin.write(roi.tobytes())
                file_frames += 1

        # padding frame (lerobot-record garbage 잔류 frame)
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
              f"({size_mb:.1f} MB)  [cam total {total_frames}, {elapsed:.0f}s]")

    print(f"  ✅ {cam} done: {total_frames} frames, {time.time()-t_cam_start:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v2_en")
    ap.add_argument("--cams", nargs="+", default=["top", "wrist_left", "wrist_right"])
    ap.add_argument("--yolo-weights",
                    default="/home/kyle/omx_store_play/models/yolov8n_storeplay_r8/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--pad", type=int, default=20)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--codec", default="libsvtav1")
    ap.add_argument("--ep-start", type=int, default=0, help="이 ep_idx부터 처리 (이미 처리된 ep는 skip)")
    ap.add_argument("--ep-end", type=int, default=None, help="이 ep_idx까지 (inclusive). None=끝까지")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    meta = root / "meta"
    ep_files = sorted((meta / "episodes" / "chunk-000").glob("file-*.parquet"))
    ep_df = pd.concat([pd.read_parquet(f) for f in ep_files], ignore_index=True)
    # ep filter
    if args.ep_start > 0:
        ep_df = ep_df[ep_df.episode_index >= args.ep_start]
    if args.ep_end is not None:
        ep_df = ep_df[ep_df.episode_index <= args.ep_end]
    print(f"[init] processing episodes: {len(ep_df)} (ep_idx {ep_df.episode_index.min()}~{ep_df.episode_index.max()})")
    print(f"[init] YOLO R8: {args.yolo_weights}")
    yolo = YOLO(args.yolo_weights)

    for cam in args.cams:
        if cam not in CAM_POLICY:
            print(f"⚠️ unknown cam: {cam}, skip")
            continue
        backup_dir = root / "videos" / f"observation.images.{cam}_original_backup"
        out_dir = root / "videos" / f"observation.images.{cam}"
        if not backup_dir.exists():
            sys.exit(f"ERROR: 백업 없음 — {backup_dir}")
        process_one_cam(
            cam=cam, yolo=yolo, ep_df=ep_df,
            backup_dir=backup_dir, out_dir=out_dir,
            W=args.width, H=args.height, fps=args.fps,
            pad=args.pad, codec=args.codec, conf=args.conf,
        )

    print("\n[done] phase5 ROI videos 생성 완료.")


if __name__ == "__main__":
    main()
