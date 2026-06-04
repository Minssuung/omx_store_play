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

YOLO_CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple", "bell_button", "plate"]

# phase5 cam별 keep 정책 (gen_roi_masked_videos_phase5와 동일)
CAM_POLICY = {
    "top":         {"keep_target_fruit": True,  "always_keep": ["plate"]},
    "wrist_left":  {"keep_target_fruit": False, "always_keep": ["plate"]},
    "wrist_right": {"keep_target_fruit": True,  "always_keep": ["bell_button"]},
}


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    aa = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    bb = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


class PlateTracker:
    """motion-tolerant plate tracker — expand_px만큼 확장 후 IoU 매칭."""
    def __init__(self, history_len: int = 10, iou_thr: float = 0.1, expand_px: int = 100):
        from collections import deque
        self.history = deque(maxlen=history_len)
        self.iou_thr = iou_thr
        self.expand_px = expand_px
    def reset(self):
        self.history.clear()
    def _expand(self, b):
        return (b[0]-self.expand_px, b[1]-self.expand_px,
                b[2]+self.expand_px, b[3]+self.expand_px)
    def update(self, current_plate_bboxes: list) -> list:
        if not self.history:
            self.history.append(list(current_plate_bboxes))
            return list(current_plate_bboxes)
        past_expanded = [self._expand(b) for fr in self.history for b in fr]
        confirmed = [b for b in current_plate_bboxes
                     if any(_iou(b, e) > self.iou_thr for e in past_expanded)]
        self.history.append(confirmed)
        return confirmed


def select_bboxes_phase5(r, cam: str, target_fruit: str | None,
                         plate_tracker: "PlateTracker | None" = None) -> list:
    """phase5 정책: plate max 2 + tracker, fruit/bell best 1."""
    bboxes: list[tuple] = []
    if r.boxes is None or len(r.boxes) == 0:
        # plate 없을 때도 tracker update 호출 (history 갱신)
        if plate_tracker is not None:
            plate_tracker.update([])
        return bboxes
    boxes = r.boxes.xyxy.cpu().numpy()
    cls_ids = r.boxes.cls.cpu().numpy().astype(int)
    confs = r.boxes.conf.cpu().numpy()
    policy = CAM_POLICY[cam]

    def box_tuple(i):
        x1, y1, x2, y2 = boxes[i]
        return (float(x1), float(y1), float(x2), float(y2))

    # plate: dual threshold + optional tracker
    PLATE_CONF_2ND = 0.55
    if "plate" in policy["always_keep"]:
        plate_id = YOLO_CLASSES.index("plate")
        plate_idxs = [i for i, c in enumerate(cls_ids) if int(c) == plate_id]
        plate_idxs.sort(key=lambda i: -confs[i])
        candidate_plates = []
        if plate_idxs:
            candidate_plates.append(box_tuple(plate_idxs[0]))
        if len(plate_idxs) >= 2 and confs[plate_idxs[1]] >= PLATE_CONF_2ND:
            candidate_plates.append(box_tuple(plate_idxs[1]))
        if plate_tracker is not None:
            candidate_plates = plate_tracker.update(candidate_plates)
        bboxes.extend(candidate_plates)
    # bell_button (plate 아닌 always_keep): best 1
    for cls in policy["always_keep"]:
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
    # target fruit: best 1 (정책 켜져있을 때만)
    if policy["keep_target_fruit"] and target_fruit:
        target_id = YOLO_CLASSES.index(target_fruit)
        best_conf, best_i = -1.0, None
        for i, cid in enumerate(cls_ids):
            if int(cid) == target_id and confs[i] > best_conf:
                best_conf = confs[i]
                best_i = i
        if best_i is not None:
            bboxes.append(box_tuple(best_i))
    return bboxes

# 입력 해상도는 policy별로 다름 (config.json input_features 기준):
#   ACT     : [3,480,640] — 학습이 480x640. 256으로 줄이면 ResNet feature map/pos-emb 불일치 + 4:3→1:1 왜곡으로 분포 어긋남.
#   SmolVLA : [3,256,256] (내부 resize_imgs_with_padding=512) — 256x256으로 줘야 학습과 일치.
INPUT_HW_BY_POLICY = {"act": (480, 640), "smolvla": (256, 256)}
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
    ap.add_argument("--n_action_steps", type=int, default=30,
                    help="action chunk 중 몇 step 소비 후 재추론할지. default 30 (1초마다 재추론, 30 fps)")
    ap.add_argument("--temporal_ensemble_coeff", type=float, default=None,
                    help="ACT temporal ensemble. None=비활성. 0.01=강한 smoothing, 0.1=약한 smoothing. "
                         "활성화 시 n_action_steps=1 강제됨")
    ap.add_argument("--no_display", action="store_true")
    ap.add_argument("--no_roi", action="store_true",
                    help="ROI 마스킹 우회 (원본 카메라 그대로 policy에 입력). 학습-추론 분포 불일치 주의")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("roi_inference")

    target = prompt_to_target(args.prompt)
    if target is None:
        sys.exit(f"prompt에서 target 클래스를 찾지 못함: {args.prompt!r}. "
                 f"{YOLO_CLASSES} 중 하나 포함 필요.")
    log.info(f"prompt={args.prompt!r}  target={target}  policy_type={args.policy_type}")
    input_hw = INPUT_HW_BY_POLICY[args.policy_type]
    log.info(f"input_hw={input_hw} (policy={args.policy_type})")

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
            index_or_path="/dev/cam_top", width=640, height=480, fps=30, fourcc="MJPG", warmup_s=3
        ),
        "wrist_left": OpenCVCameraConfig(
            index_or_path="/dev/cam_wrist_left", width=640, height=480, fps=30, fourcc="MJPG", warmup_s=3
        ),
        "wrist_right": OpenCVCameraConfig(
            index_or_path="/dev/cam_wrist_right", width=640, height=480, fps=30, fourcc="MJPG", warmup_s=3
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
    # plate tracker 비활성 — R11 detect 그대로 사용 (R11이 못 잡는 plate frame도 살림)
    plate_trackers = {"top": None, "wrist_left": None, "wrist_right": None}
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

            # phase5 ROI 정책 (YOLO를 BGR로 한 번씩 호출, cam별 select_bboxes_phase5):
            #   top:         target fruit + plate(max 2)
            #   wrist_left:  plate(max 2) only
            #   wrist_right: target fruit + bell_button
            top_bgr = cv2.cvtColor(top_rgb_raw, cv2.COLOR_RGB2BGR)
            wl_bgr  = cv2.cvtColor(wl_rgb_raw, cv2.COLOR_RGB2BGR)
            wr_bgr  = cv2.cvtColor(wr_rgb_raw, cv2.COLOR_RGB2BGR)
            # YOLO batch=3 한 번에 (3번 순차 호출 대비 GPU launch overhead 절감, ~15ms 단축)
            r_top, r_wl, r_wr = yolo.predict([top_bgr, wl_bgr, wr_bgr],
                                              conf=args.yolo_conf, iou=0.5, verbose=False)
            top_bboxes = select_bboxes_phase5(r_top, "top",         target, plate_trackers["top"])
            wl_bboxes  = select_bboxes_phase5(r_wl,  "wrist_left",  target, plate_trackers["wrist_left"])
            wr_bboxes  = select_bboxes_phase5(r_wr,  "wrist_right", target, plate_trackers["wrist_right"])

            # ROI 적용 (학습 ROI 생성과 동일 방식 — 640x480에서 bbox 외부 검정)
            if args.no_roi:
                top_roi, wl_roi, wr_roi = top_rgb_raw, wl_rgb_raw, wr_rgb_raw  # 우회 (원본 그대로)
            else:
                top_roi = apply_roi_mask_rgb(top_rgb_raw, top_bboxes, args.roi_pad)
                wl_roi  = apply_roi_mask_rgb(wl_rgb_raw,  wl_bboxes,  args.roi_pad)
                wr_roi  = apply_roi_mask_rgb(wr_rgb_raw,  wr_bboxes,  args.roi_pad)

            # 256x256으로 resize (wrist_left도 ROI로 변경됨)
            top = resize_hwc(top_roi, input_hw)
            wl  = resize_hwc(wl_roi,  input_hw)
            wr  = resize_hwc(wr_roi,  input_hw)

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
                # 모델 입력 3 cam 모두 ROI (phase5: top/wrist_left/wrist_right 다 ROI)
                log_rerun_data(
                    observation={
                        "images.top": top_roi,
                        "images.wrist_left": wl_roi,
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
                         f"top_bboxes={len(top_bboxes)}  "
                         f"wl_bboxes={len(wl_bboxes)}  "
                         f"wr_bboxes={len(wr_bboxes)}")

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
