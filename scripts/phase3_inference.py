#!/usr/bin/env python3
"""Phase 3 SmolVLA 실로봇 추론 — mask_top + mask_wrist_right 동시 inject.

Phase 3 모델 입력 (preprocessor의 rename_map 자동 적용):
    observation.images.top              → camera1
    observation.images.wrist_left       → camera2
    observation.images.wrist_right      → camera3
    observation.images.mask_top         → camera4  ← R7 YOLO mask
    observation.images.mask_wrist_right → camera5  ← R7 YOLO mask
    observation.state                   → 12-dim (양팔), preprocessor가 32까지 pad

phase2 대비 변경점:
  - YOLO: R5 (5 classes) → R7 (6 classes, +bell_button)
  - mask: top 단일 → top + wrist_right 두 카메라 동시
  - policy: phase2 → phase3 (bbox aux head 포함하나 추론엔 사용 안함)

LeRobot 표준 API만 사용 — predict_action / SmolVLAPolicy / BiOmxFollower / OpenCVCamera / make_pre_post_processors.

사용법:
    python scripts/phase3_inference.py --prompt "give me strawberry"

종료: Esc 또는 Ctrl-C.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.robots.bi_omx_follower import BiOmxFollower, BiOmxFollowerConfig
from lerobot.utils.control_utils import init_keyboard_listener, predict_action
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

# v1_en features.action.names 순서 그대로 — predict_action 반환 텐서가 이 순서로 풀림
ACTION_KEYS: list[str] = [
    "left_shoulder_pan.pos",
    "left_shoulder_lift.pos",
    "left_elbow_flex.pos",
    "left_wrist_flex.pos",
    "left_wrist_roll.pos",
    "left_gripper.pos",
    "right_shoulder_pan.pos",
    "right_shoulder_lift.pos",
    "right_elbow_flex.pos",
    "right_wrist_flex.pos",
    "right_wrist_roll.pos",
    "right_gripper.pos",
]

# YOLO R7 클래스 — 학습 시 6 classes
YOLO_CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple", "bell_button"]

# 학습 시 이미지 입력 해상도
INPUT_HW = (256, 256)


def prompt_to_target(prompt: str) -> str | None:
    """'give me strawberry' / 'pass me the broccoli' → 'strawberry' / 'broccoli'."""
    p = prompt.lower().strip()
    # 단순 substring 우선 — 더 긴 토큰 먼저 (예: 'bell_button' vs 'bell')
    for c in sorted(YOLO_CLASSES, key=len, reverse=True):
        if c.replace("_", " ") in p or c in p:
            return c
    return None


def yolo_mask_from_image(
    yolo: YOLO,
    img_rgb: np.ndarray,
    conf: float,
    pad_px: int,
) -> np.ndarray:
    """HWC RGB uint8 → 3-channel mask (H,W,3) uint8. 모든 detect 객체 bbox 내부=255, 외부=0.

    학습 측(regen_mask_videos_selective.py:make_mask)이 모든 클래스 bbox를 highlight하므로
    추론도 동일하게 모든 detect 객체를 mask. target 식별은 모델의 language conditioning에 맡김.

    OpenCVCamera 기본 ColorMode.RGB. ultralytics는 ndarray를 BGR로 가정해 내부 [...,::-1]
    하므로 YOLO 호출 직전 RGB→BGR.
    """
    h, w = img_rgb.shape[:2]
    mask = np.zeros((h, w, 3), dtype=np.uint8)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    res = yolo.predict(img_bgr, conf=conf, iou=0.5, verbose=False)
    r = res[0]
    if r.boxes is None or len(r.boxes) == 0:
        return mask
    boxes = r.boxes.xyxy.cpu().numpy()
    for x1, y1, x2, y2 in boxes:
        x1 = int(max(0, x1 - pad_px))
        y1 = int(max(0, y1 - pad_px))
        x2 = int(min(w, x2 + pad_px))
        y2 = int(min(h, y2 + pad_px))
        mask[y1:y2, x1:x2, :] = 255
    return mask


def resize_hwc(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """HWC uint8 → resized HWC uint8 (cv2.resize는 (W,H) 인자)."""
    return cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)


def build_state_vector(obs: dict) -> np.ndarray:
    """raw robot.get_observation()에서 12-dim state numpy."""
    return np.array([obs[k] for k in ACTION_KEYS], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description="Phase 3 실로봇 추론 (mask_top + mask_wrist_right)")
    ap.add_argument("--prompt", required=True, help='예: "give me strawberry"')
    ap.add_argument(
        "--policy_repo",
        default="minssuung/store_play_smolvla_phase3",
        help="SmolVLA Phase 3 체크포인트 (HF repo id 또는 로컬 경로)",
    )
    ap.add_argument(
        "--yolo_weights",
        default="/home/kyle/omx_store_play/models/yolov8n_storeplay_r7/weights/best.pt",
        help="R7 YOLO 가중치 (.pt)",
    )
    ap.add_argument("--yolo_conf", type=float, default=0.25, help="YOLO confidence threshold")
    ap.add_argument("--mask_pad", type=int, default=12, help="mask bbox 여유 픽셀")
    ap.add_argument("--fps", type=int, default=30, help="control loop fps")
    ap.add_argument("--control_time_s", type=int, default=1000, help="최대 실행 시간(초)")
    ap.add_argument(
        "--n_action_steps",
        type=int,
        default=None,
        help="action chunk 중 몇 step 소비 후 재추론할지 (None=모델 기본값 50). "
             "떨림 심하면 5~20 사이로 줄여보기. 너무 작으면 부하 ↑, 너무 크면 stale action으로 jerky",
    )
    ap.add_argument("--device", default="cuda", help="cuda|cpu")
    ap.add_argument(
        "--robot_id",
        default="store_play_bimanual",
        help="BiOmxFollower id (캘리브 파일 식별자)",
    )
    ap.add_argument(
        "--no_display",
        action="store_true",
        help="rerun viewer 끄기 (기본은 켬)",
    )
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("phase3_inference")

    target = prompt_to_target(args.prompt)
    if target is None:
        sys.exit(f"prompt에서 target 클래스를 찾지 못함: {args.prompt!r}. {YOLO_CLASSES} 중 하나 포함 필요.")
    log.info(f"prompt={args.prompt!r}  target={target}")

    # --- 1. Policy + pre/post-processor (LeRobot 표준 API) ---
    log.info("policy 로딩...")
    policy = SmolVLAPolicy.from_pretrained(args.policy_repo)
    policy.to(args.device).eval()
    if args.n_action_steps is not None:
        if args.n_action_steps < 1 or args.n_action_steps > policy.config.chunk_size:
            sys.exit(
                f"--n_action_steps={args.n_action_steps}는 1~{policy.config.chunk_size}(chunk_size) 사이여야 함"
            )
        policy.config.n_action_steps = args.n_action_steps
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=args.policy_repo
    )
    device = get_safe_torch_device(args.device)
    log.info(f"policy device={device}, chunk_size={policy.config.chunk_size}, "
             f"n_action_steps={policy.config.n_action_steps}, "
             f"bbox_aux_enabled={getattr(policy.config, 'bbox_aux_enabled', False)}")

    # --- 2. YOLO R7 (6 classes, top + wrist_right 둘 다 사용) ---
    log.info(f"YOLO 로딩: {args.yolo_weights}")
    yolo = YOLO(args.yolo_weights)

    # --- 3. Robot (bi_omx_follower + 3 카메라) ---
    cam_cfg = {
        "top": OpenCVCameraConfig(
            index_or_path="/dev/cam_top", width=640, height=480, fps=30, fourcc="MJPG", warmup_s=15
        ),
        "wrist_left": OpenCVCameraConfig(
            index_or_path="/dev/cam_wrist_left", width=640, height=480, fps=30, fourcc="MJPG", warmup_s=15
        ),
        "wrist_right": OpenCVCameraConfig(
            index_or_path="/dev/cam_wrist_right", width=640, height=480, fps=30, fourcc="MJPG", warmup_s=15
        ),
    }
    robot_cfg = BiOmxFollowerConfig(
        left_arm_port="/dev/omx_left_follower",
        right_arm_port="/dev/omx_right_follower",
        cameras=cam_cfg,
        id=args.robot_id,
    )
    robot = BiOmxFollower(robot_cfg)
    log.info("robot connect...")
    robot.connect()

    # --- 4. rerun viewer (옵션) ---
    if not args.no_display:
        init_rerun(session_name="phase3_inference")
        log.info("rerun viewer spawned")

    # --- 5. Keyboard listener (Esc로 중단) ---
    listener, events = init_keyboard_listener()

    period = 1.0 / args.fps
    step = 0
    t_start = time.perf_counter()
    try:
        while time.perf_counter() - t_start < args.control_time_s:
            t_loop = time.perf_counter()
            if events.get("stop_recording") or events.get("exit_early"):
                log.info("키 입력으로 중단")
                break

            obs = robot.get_observation()

            # state (12,)
            state = build_state_vector(obs)

            # cameras: HWC RGB uint8 (OpenCVCamera 기본 color_mode=RGB)
            top_rgb_raw = obs["top"]
            wl_rgb_raw = obs["wrist_left"]
            wr_rgb_raw = obs["wrist_right"]

            # mask: top + wrist_right 각각 YOLO (원본 해상도에서 detect → bbox 영역 채움)
            mask_top_raw = yolo_mask_from_image(yolo, top_rgb_raw, args.yolo_conf, args.mask_pad)
            mask_wr_raw = yolo_mask_from_image(yolo, wr_rgb_raw, args.yolo_conf, args.mask_pad)

            top = resize_hwc(top_rgb_raw, INPUT_HW)
            wl = resize_hwc(wl_rgb_raw, INPUT_HW)
            wr = resize_hwc(wr_rgb_raw, INPUT_HW)
            mask_top = resize_hwc(mask_top_raw, INPUT_HW)
            mask_wr = resize_hwc(mask_wr_raw, INPUT_HW)

            # raw 키 형식 — preprocessor의 rename_map이 자동으로 camera1..5로 매핑
            obs_frame = {
                "observation.state": state,
                "observation.images.top": top,
                "observation.images.wrist_left": wl,
                "observation.images.wrist_right": wr,
                "observation.images.mask_top": mask_top,
                "observation.images.mask_wrist_right": mask_wr,
            }

            action_tensor = predict_action(
                observation=obs_frame,
                policy=policy,
                device=device,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                use_amp=False,
                task=args.prompt,
                robot_type="bi_omx_follower",
            )
            action_np = action_tensor.detach().cpu().numpy().astype(np.float32)
            if action_np.ndim == 2:
                action_np = action_np[0]
            action_dict = {k: float(v) for k, v in zip(ACTION_KEYS, action_np)}

            robot.send_action(action_dict)

            if not args.no_display:
                log_rerun_data(
                    observation={
                        "images.top": top_rgb_raw,
                        "images.wrist_left": wl_rgb_raw,
                        "images.wrist_right": wr_rgb_raw,
                        "images.mask_top": mask_top_raw,
                        "images.mask_wrist_right": mask_wr_raw,
                        "state": state,
                    },
                    action=action_dict,
                )

            elapsed = time.perf_counter() - t_loop
            if step % args.fps == 0:
                mt_pix = int((mask_top_raw > 0).any(axis=-1).sum())
                mw_pix = int((mask_wr_raw > 0).any(axis=-1).sum())
                log.info(
                    f"step={step} dt={elapsed*1000:.1f}ms target={target} "
                    f"mask_top_pix={mt_pix} mask_wr_pix={mw_pix}"
                )
            step += 1
            precise_sleep(max(0.0, period - elapsed))
    finally:
        log.info("robot disconnect...")
        try:
            robot.disconnect()
        except Exception as e:
            log.warning(f"disconnect 중 예외: {e}")
        if listener is not None:
            listener.stop()


if __name__ == "__main__":
    main()
