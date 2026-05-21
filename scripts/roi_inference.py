#!/usr/bin/env python3
"""ROI 추론 (F4 phase4) — ACT / SmolVLA 둘 다 지원.

phase3_inference.py 베이스. 변경점:
- mask cam 제거 (input 3 cam: top, wrist_left, wrist_right)
- top + wrist_right RGB를 추론 시 ROI-masked로 변환
  (prompt → target class → YOLO bbox → bbox 외부 검정)
- wrist_left는 그대로
- --policy_type {act,smolvla}로 분기

LeRobot 표준 API만 사용 (predict_action / *Policy.from_pretrained / make_pre_post_processors).

사용 예:
    # ACT
    python scripts/roi_inference.py --policy_type act \\
        --policy_repo minssuung/store_play_act_v2_en --prompt "give me strawberry"

    # SmolVLA continual
    python scripts/roi_inference.py --policy_type smolvla \\
        --policy_repo minssuung/store_play_smolvla_phase4 --prompt "give me strawberry"
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.robots.bi_omx_follower import BiOmxFollower, BiOmxFollowerConfig
from lerobot.utils.control_utils import init_keyboard_listener, predict_action
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

ACTION_KEYS: list[str] = [
    "left_shoulder_pan.pos", "left_shoulder_lift.pos", "left_elbow_flex.pos",
    "left_wrist_flex.pos", "left_wrist_roll.pos", "left_gripper.pos",
    "right_shoulder_pan.pos", "right_shoulder_lift.pos", "right_elbow_flex.pos",
    "right_wrist_flex.pos", "right_wrist_roll.pos", "right_gripper.pos",
]

YOLO_CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple", "bell_button"]

INPUT_HW = (256, 256)
# ROI는 학습 mask 비디오 생성 시와 같은 해상도(640x480)에서 적용 후 256x256 resize
ROI_HW = (480, 640)


def prompt_to_target(prompt: str) -> str | None:
    p = prompt.lower().strip()
    for c in sorted(YOLO_CLASSES, key=len, reverse=True):
        if c.replace("_", " ") in p or c in p:
            return c
    return None


def apply_roi_mask_rgb(rgb: np.ndarray, bboxes: list, pad: int) -> np.ndarray:
    """RGB HWC uint8 → bbox 외부 검정. bboxes 비어있으면 전체 검정.
    각 bbox는 (x1,y1,x2,y2) absolute pixel. 여러 bbox 합집합 keep.
    """
    H, W = rgb.shape[:2]
    out = np.zeros_like(rgb)
    for bbox in bboxes:
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        x1 = max(0, int(x1) - pad)
        y1 = max(0, int(y1) - pad)
        x2 = min(W, int(x2) + pad)
        y2 = min(H, int(y2) + pad)
        if x2 <= x1 or y2 <= y1:
            continue
        out[y1:y2, x1:x2] = rgb[y1:y2, x1:x2]
    return out


def yolo_best_bboxes(yolo: YOLO, img_rgb: np.ndarray, classes: list[str], conf: float) -> dict:
    """YOLO inference → 각 class의 best confidence bbox dict (absolute pixel).
    한 번의 YOLO 호출로 여러 class detect."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    res = yolo.predict(img_bgr, conf=conf, iou=0.5, verbose=False)
    r = res[0]
    result = {c: None for c in classes}
    if r.boxes is None or len(r.boxes) == 0:
        return result
    class_ids = {c: YOLO_CLASSES.index(c) for c in classes}
    boxes = r.boxes.xyxy.cpu().numpy()
    cls_ids = r.boxes.cls.cpu().numpy().astype(int)
    confs = r.boxes.conf.cpu().numpy()
    best_conf = {c: -1.0 for c in classes}
    for (x1, y1, x2, y2), cid, c in zip(boxes, cls_ids, confs):
        for cls_name, cls_id in class_ids.items():
            if int(cid) == cls_id and c > best_conf[cls_name]:
                best_conf[cls_name] = c
                result[cls_name] = (float(x1), float(y1), float(x2), float(y2))
    return result


def resize_hwc(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    return cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)


def build_state_vector(obs: dict) -> np.ndarray:
    return np.array([obs[k] for k in ACTION_KEYS], dtype=np.float32)


def load_policy(policy_type: str, policy_repo: str, device: str):
    """ACT 또는 SmolVLA 정책 로드 — LeRobot 표준 from_pretrained."""
    if policy_type == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        return SmolVLAPolicy.from_pretrained(policy_repo).to(device).eval()
    if policy_type == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy
        return ACTPolicy.from_pretrained(policy_repo).to(device).eval()
    sys.exit(f"unknown policy_type: {policy_type}")


def main():
    ap = argparse.ArgumentParser(description="ROI 추론 (ACT / SmolVLA)")
    ap.add_argument("--policy_type", required=True, choices=["act", "smolvla"],
                    help="모델 종류")
    ap.add_argument("--policy_repo", required=True,
                    help="HF repo id 또는 로컬 경로")
    ap.add_argument("--prompt", required=True,
                    help='예: "give me strawberry"')
    ap.add_argument("--yolo_weights",
                    default="/home/kyle/omx_store_play/models/yolov8n_storeplay_r7/weights/best.pt")
    ap.add_argument("--yolo_conf", type=float, default=0.25)
    ap.add_argument("--roi_pad", type=int, default=20,
                    help="ROI bbox padding (pixel). 학습 시 ROI 생성과 동일해야 분포 일치")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--control_time_s", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--robot_id", default="store_play_bimanual")
    ap.add_argument("--n_action_steps", type=int, default=None,
                    help="action chunk 중 몇 step 소비 후 재추론할지 (None=모델 기본값)")
    ap.add_argument("--temporal_ensemble_coeff", type=float, default=None,
                    help="ACT temporal ensemble. None=비활성. 0.01=강한 smoothing, 0.1=약한 smoothing. "
                         "활성화 시 n_action_steps=1 강제됨")
    ap.add_argument("--no_display", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("roi_inference")

    target = prompt_to_target(args.prompt)
    if target is None:
        sys.exit(f"prompt에서 target 클래스를 찾지 못함: {args.prompt!r}. "
                 f"{YOLO_CLASSES} 중 하나 포함 필요.")
    log.info(f"prompt={args.prompt!r}  target={target}  policy_type={args.policy_type}")

    # 1. Policy
    log.info(f"policy 로딩: {args.policy_repo}")
    policy = load_policy(args.policy_type, args.policy_repo, args.device)
    if args.temporal_ensemble_coeff is not None:
        if args.policy_type != "act":
            sys.exit("--temporal_ensemble_coeff는 ACT 전용")
        from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
        policy.config.temporal_ensemble_coeff = args.temporal_ensemble_coeff
        policy.config.n_action_steps = 1  # temporal ensemble은 매 step 추론 필수
        # 학습 시 None이었으면 temporal_ensembler attribute가 없으므로 수동 생성
        policy.temporal_ensembler = ACTTemporalEnsembler(
            args.temporal_ensemble_coeff, policy.config.chunk_size
        )
        policy.reset()
        log.info(f"temporal_ensemble_coeff={args.temporal_ensemble_coeff}, "
                 f"n_action_steps=1 (강제), chunk_size={policy.config.chunk_size}")
    elif args.n_action_steps is not None:
        if args.n_action_steps < 1:
            sys.exit("--n_action_steps must be >= 1")
        policy.config.n_action_steps = args.n_action_steps
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=args.policy_repo
    )
    device = get_safe_torch_device(args.device)
    chunk_size = getattr(policy.config, "chunk_size", getattr(policy.config, "n_action_steps", "?"))
    log.info(f"policy device={device}, chunk_size={chunk_size}, "
             f"n_action_steps={policy.config.n_action_steps}")

    # 2. YOLO R7
    log.info(f"YOLO 로딩: {args.yolo_weights}")
    yolo = YOLO(args.yolo_weights)

    # 3. Robot — 3 cam (mask cam 제거)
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

    if not args.no_display:
        init_rerun(session_name="roi_inference")
        log.info("rerun viewer spawned")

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
            state = build_state_vector(obs)
            top_rgb_raw = obs["top"]
            wl_rgb_raw = obs["wrist_left"]
            wr_rgb_raw = obs["wrist_right"]

            # YOLO detection — top은 target만, wrist_right는 target + bell_button (학습 ROI와 일치)
            top_result = yolo_best_bboxes(yolo, top_rgb_raw, [target], args.yolo_conf)
            wr_result = yolo_best_bboxes(yolo, wr_rgb_raw, [target, "bell_button"], args.yolo_conf)
            top_bboxes = [top_result[target]]
            wr_bboxes = [wr_result[target], wr_result["bell_button"]]

            # ROI 적용 (학습 ROI 생성과 동일 방식 — 640x480에서 bbox 외부 검정)
            top_roi = apply_roi_mask_rgb(top_rgb_raw, top_bboxes, args.roi_pad)
            wr_roi = apply_roi_mask_rgb(wr_rgb_raw, wr_bboxes, args.roi_pad)

            # 256x256으로 resize
            top = resize_hwc(top_roi, INPUT_HW)
            wl = resize_hwc(wl_rgb_raw, INPUT_HW)
            wr = resize_hwc(wr_roi, INPUT_HW)

            obs_frame = {
                "observation.state": state,
                "observation.images.top": top,
                "observation.images.wrist_left": wl,
                "observation.images.wrist_right": wr,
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
                # 모델 입력과 정확히 같은 3 cam만 표시 (top ROI / wrist_left raw / wrist_right ROI)
                log_rerun_data(
                    observation={
                        "images.top": top_roi,
                        "images.wrist_left": wl_rgb_raw,
                        "images.wrist_right": wr_roi,
                        "state": state,
                    },
                    action=action_dict,
                    compress_images=True,
                )

            step += 1
            elapsed = time.perf_counter() - t_loop
            if step % args.fps == 0:
                log.info(f"step={step}  dt={elapsed*1000:.1f}ms  target={target}  "
                         f"top[{target}]={'O' if top_result[target] else 'X'}  "
                         f"wr[{target}]={'O' if wr_result[target] else 'X'}  "
                         f"wr[bell]={'O' if wr_result['bell_button'] else 'X'}")

            sleep_s = period - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        log.info("robot disconnect...")
        try:
            robot.disconnect()
        except Exception as e:
            log.warning(f"disconnect error: {e}")
        if listener is not None:
            listener.stop()


if __name__ == "__main__":
    main()
