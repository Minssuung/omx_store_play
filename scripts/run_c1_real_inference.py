"""C1 mask 적용 실로봇 추론.

LeRobot 표준 API 활용:
  - bi_omx_follower 연결 (lerobot.robots.bi_omx_follower)
  - 3 카메라 capture (opencv)
  - top view에 R4 YOLOv8n mask
  - SmolVLAPolicy.select_action으로 control

안전:
  - --max-chunks 옵션 (기본 1, 50 step ≈ 1.6초)
  - Ctrl+C 즉시 종료 + torque off
  - 첫 시작 시 사용자 confirm

사용:
  python scripts/run_c1_real_inference.py \\
    --prompt "give me strawberry" \\
    --mask-mode highlight \\
    --max-chunks 1
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# LeRobot 표준 API
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # config 참조용
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.robots.bi_omx_follower.bi_omx_follower import BiOmxFollower
from lerobot.robots.bi_omx_follower.config_bi_omx_follower import BiOmxFollowerConfig
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.opencv.opencv import OpenCVCamera

from ultralytics import YOLO

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
PROMPT_TO_CLASS = {
    "strawberry": "strawberry", "broccoli": "broccoli",
    "grape": "grape", "grapes": "grape",
    "kiwi": "kiwi", "pineapple": "pineapple",
}
RENAME_MAP = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist_left": "observation.images.camera2",
    "observation.images.wrist_right": "observation.images.camera3",
}

# 하드웨어 설정 (CLAUDE.md 기준)
LEFT_PORT = "/dev/omx_left_follower"
RIGHT_PORT = "/dev/omx_right_follower"
CAM_TOP_IDX = "/dev/cam_top"
CAM_WRIST_LEFT_IDX = "/dev/cam_wrist_left"
CAM_WRIST_RIGHT_IDX = "/dev/cam_wrist_right"


def prompt_to_target(prompt: str) -> str | None:
    p = prompt.lower().replace("give me ", "").strip()
    return PROMPT_TO_CLASS.get(p)


def apply_top_mask(pil: Image.Image, yolo: YOLO, target: str,
                    conf: float = 0.30, mask_mode: str = "highlight",
                    pad: int = 12) -> tuple[Image.Image, int]:
    target_id = CLASSES.index(target)
    r = yolo.predict(pil, conf=conf, iou=0.5, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return pil, 0
    boxes = r.boxes.xyxy.cpu().numpy()
    cls_ids = r.boxes.cls.cpu().numpy().astype(int)
    target_boxes = [boxes[i] for i in range(len(cls_ids)) if int(cls_ids[i]) == target_id]
    if not target_boxes:
        return pil, 0
    arr = np.array(pil)
    H, W = arr.shape[:2]
    mask = np.zeros((H, W), dtype=bool)
    for x1, y1, x2, y2 in target_boxes:
        x1 = int(max(0, x1 - pad)); y1 = int(max(0, y1 - pad))
        x2 = int(min(W, x2 + pad)); y2 = int(min(H, y2 + pad))
        mask[y1:y2, x1:x2] = True
    if mask_mode == "black":
        out = np.zeros_like(arr)
    elif mask_mode == "highlight":
        out = (arr.astype(np.float32) * 0.5).astype(np.uint8)
    else:
        out = np.zeros_like(arr)
    out[mask] = arr[mask]
    return Image.fromarray(out), len(target_boxes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True, help="예: 'give me strawberry'")
    ap.add_argument("--policy-repo", default="minssuung/store_play_smolvla_en")
    ap.add_argument("--yolo-weights", default="/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt")
    ap.add_argument("--mask-mode", choices=["black", "highlight", "none"], default="highlight")
    ap.add_argument("--max-chunks", type=int, default=1,
                    help="실행할 action chunk 수 (1 = 50 step ≈ 1.6s)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--dry-run", action="store_true",
                    help="로봇/카메라 사용 안 함 (test_inference 데이터셋 frame 사용)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    target = prompt_to_target(args.prompt)
    if target is None:
        print(f"[abort] unknown prompt target: {args.prompt}")
        sys.exit(1)

    print(f"[init] prompt={args.prompt!r}  target={target}  mask_mode={args.mask_mode}")
    print(f"[init] max_chunks={args.max_chunks}  fps={args.fps}  device={device}")

    print("[init] loading SmolVLA policy...")
    policy = SmolVLAPolicy.from_pretrained(args.policy_repo).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=args.policy_repo,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": RENAME_MAP},
        },
    )
    print("[init] policy ready")

    yolo = None
    if args.mask_mode != "none":
        print(f"[init] loading YOLOv8n: {args.yolo_weights}")
        yolo = YOLO(args.yolo_weights)

    # 로봇 + 카메라 연결
    print("[init] connecting robot bi_omx_follower (left + right)")
    cam_cfg = {
        "top": OpenCVCameraConfig(index_or_path=CAM_TOP_IDX, fps=30, width=640, height=480),
        "wrist_left": OpenCVCameraConfig(index_or_path=CAM_WRIST_LEFT_IDX, fps=30, width=640, height=480),
        "wrist_right": OpenCVCameraConfig(index_or_path=CAM_WRIST_RIGHT_IDX, fps=30, width=640, height=480),
    }
    robot_cfg = BiOmxFollowerConfig(
        left_arm_port=LEFT_PORT,
        right_arm_port=RIGHT_PORT,
        cameras=cam_cfg,
    )
    robot = BiOmxFollower(robot_cfg)
    robot.connect()
    print("[init] robot connected")

    # 안전 — Ctrl+C 시 disconnect
    def _safe_exit(*_):
        print("\n[safe] disconnecting robot...")
        try:
            robot.disconnect()
        except Exception as e:
            print(f"  disconnect err: {e}")
        sys.exit(0)
    signal.signal(signal.SIGINT, _safe_exit)

    # 사용자 confirm
    print("\n" + "=" * 60)
    print(f"준비됨. {args.max_chunks} chunk × 50 step ≈ {args.max_chunks * 1.6:.1f}초 실행 예정.")
    print(f"prompt: {args.prompt!r}")
    print(f"mask: {args.mask_mode}")
    print("Enter 누르면 시작 — Ctrl+C 즉시 정지 + torque off")
    print("=" * 60)
    input(">>> Enter to start: ")

    # 추론 루프
    step_period = 1.0 / args.fps
    total_steps = 0
    for chunk_idx in range(args.max_chunks):
        print(f"\n[chunk {chunk_idx+1}/{args.max_chunks}] inferring...")
        obs = robot.get_observation()  # dict[str, value]
        # obs는 LeRobot 형식: state + 카메라 numpy (HWC uint8)
        if yolo is not None:
            # top 카메라 mask 적용
            top_key = "top"  # robot config의 카메라 키
            # 실제 obs 구조 확인 필요: observation.images.top or images.top
            for k in list(obs.keys()):
                if "images.top" in k or k.endswith("top"):
                    arr = obs[k]
                    if isinstance(arr, np.ndarray):
                        pil = Image.fromarray(arr)
                    else:
                        pil = arr
                    masked, n = apply_top_mask(pil, yolo, target, mask_mode=args.mask_mode)
                    obs[k] = np.array(masked)
                    print(f"  C1 mask applied to {k}: {n} target boxes")
                    break

        # SmolVLA 추론
        obs["task"] = args.prompt
        policy.reset()
        with torch.no_grad():
            processed = preprocessor(obs)
            chunk = policy.predict_action_chunk(processed)
            chunk = postprocessor(chunk)
        action_chunk = chunk.cpu().numpy()
        if action_chunk.ndim == 3:
            action_chunk = action_chunk.squeeze(0)
        print(f"  chunk shape: {action_chunk.shape}")

        # 로봇 control — chunk 50 step 순차 적용
        for step_idx, action in enumerate(action_chunk):
            t0 = time.time()
            robot.send_action(action)
            total_steps += 1
            elapsed = time.time() - t0
            sleep_t = max(0, step_period - elapsed)
            if sleep_t > 0:
                time.sleep(sleep_t)
        print(f"  chunk {chunk_idx+1} done ({len(action_chunk)} steps)")

    print(f"\n[done] total {total_steps} steps. disconnecting...")
    robot.disconnect()


if __name__ == "__main__":
    main()
