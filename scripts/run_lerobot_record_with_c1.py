"""lerobot-record + C1 mask monkey-patch wrapper.

사용자가 익숙한 lerobot-record CLI 그대로 호출하되, 추론 시 top view에
YOLOv8n + C1 mask를 자동 적용.

작동 원리:
  - lerobot.utils.control_utils.predict_action 함수를 patch
  - 모든 inference 호출 직전, observation의 top 카메라 이미지에 mask 적용
  - target 클래스는 task prompt에서 추출
  - YOLO target 못 잡으면 fallback (원본 그대로)

환경 변수로 조정:
  C1_MASK_MODE   = highlight (default) | black | none
  C1_PAD         = 12 (default)
  C1_YOLO_WEIGHTS = R4 best.pt 경로
  C1_TOP_KEY     = camera1 (default) — 사용자 robot.cameras='{camera1: ...top...}'

사용 예:
  C1_MASK_MODE=highlight python scripts/run_lerobot_record_with_c1.py \\
    --robot.type=bi_omx_follower \\
    --robot.left_arm_port=/dev/omx_left_follower \\
    --robot.right_arm_port=/dev/omx_right_follower \\
    --robot.id=store_play_bimanual \\
    --robot.cameras='{camera1: {type: opencv, index_or_path: /dev/cam_top, width: 640, height: 480, fps: 30, fourcc: MJPG, warmup_s: 5}, camera2: {type: opencv, index_or_path: /dev/cam_wrist_left, width: 640, height: 480, fps: 30, fourcc: MJPG, warmup_s: 5}, camera3: {type: opencv, index_or_path: /dev/cam_wrist_right, width: 640, height: 480, fps: 30, fourcc: MJPG, warmup_s: 5}}' \\
    --policy.path=minssuung/store_play_smolvla_en \\
    --dataset.repo_id=minssuung/eval_c1_top_only \\
    --dataset.root=datasets/eval_c1_top_only \\
    --dataset.push_to_hub=false \\
    --dataset.num_episodes=1 \\
    --dataset.episode_time_s=70 \\
    --dataset.single_task="give me strawberry" \\
    --display_data=true
"""

from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

# ============================================================
# C1 설정 (환경 변수)
# ============================================================
CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
PROMPT_TO_CLASS = {
    "strawberry": "strawberry", "broccoli": "broccoli",
    "grape": "grape", "grapes": "grape",
    "kiwi": "kiwi", "pineapple": "pineapple",
}
YOLO_WEIGHTS = os.environ.get(
    "C1_YOLO_WEIGHTS",
    "/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt",
)
MASK_MODE = os.environ.get("C1_MASK_MODE", "highlight")  # highlight | black | none
PAD = int(os.environ.get("C1_PAD", "12"))
TOP_KEY_HINT = os.environ.get("C1_TOP_KEY", "camera1")
CONF_THR = float(os.environ.get("C1_CONF", "0.30"))


# ============================================================
# YOLO lazy load
# ============================================================
_yolo_global = None


def _get_yolo():
    global _yolo_global
    if _yolo_global is None:
        from ultralytics import YOLO
        print(f"[C1] loading YOLO weights: {YOLO_WEIGHTS}")
        _yolo_global = YOLO(YOLO_WEIGHTS)
    return _yolo_global


def _apply_top_mask_to_obs(observation: dict, target_class: str) -> dict:
    """observation의 top 카메라 이미지에 mask 적용. dict 복사 후 수정."""
    if MASK_MODE == "none":
        return observation
    # top 키 찾기 (e.g., "observation.images.camera1" or "images.camera1" etc.)
    top_key = None
    for k in observation:
        if TOP_KEY_HINT in k and ("image" in k.lower() or "img" in k.lower()):
            top_key = k
            break
    if top_key is None:
        return observation  # fallback

    img = observation[top_key]
    if not isinstance(img, np.ndarray) or img.ndim != 3:
        return observation

    # uint8 HWC PIL
    pil = Image.fromarray(img if img.dtype == np.uint8 else np.clip(img * 255, 0, 255).astype(np.uint8))
    try:
        target_id = CLASSES.index(target_class)
    except ValueError:
        return observation

    yolo = _get_yolo()
    r = yolo.predict(pil, conf=CONF_THR, iou=0.5, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return observation
    boxes = r.boxes.xyxy.cpu().numpy()
    cls_ids = r.boxes.cls.cpu().numpy().astype(int)
    target_boxes = [boxes[i] for i in range(len(cls_ids)) if int(cls_ids[i]) == target_id]
    if not target_boxes:
        return observation

    arr = np.array(pil)
    H, W = arr.shape[:2]
    mask = np.zeros((H, W), dtype=bool)
    for x1, y1, x2, y2 in target_boxes:
        x1 = int(max(0, x1 - PAD)); y1 = int(max(0, y1 - PAD))
        x2 = int(min(W, x2 + PAD)); y2 = int(min(H, y2 + PAD))
        mask[y1:y2, x1:x2] = True

    if MASK_MODE == "black":
        out = np.zeros_like(arr)
    else:  # highlight
        out = (arr.astype(np.float32) * 0.5).astype(np.uint8)
    out[mask] = arr[mask]

    # rerun GUI에 별도 stream으로 mask 이미지 표시 (사용자 시각 확인용)
    try:
        import rerun as rr
        # lerobot이 사용하는 entity name 패턴과 비슷하게
        rr.log(f"c1_masked/{top_key.split('.')[-1]}", rr.Image(out))
        # 어떤 박스에 mask 적용됐는지도 (선택적)
        rr.log(
            f"c1_masked/target_detected",
            rr.TextLog(f"target={target_class} n_boxes={len(target_boxes)} mode={MASK_MODE}"),
        )
    except Exception as e:
        # rerun session 없거나 다른 이유로 실패 — 조용히 무시
        pass

    # 새 dict (원본 안 건드림)
    new_obs = dict(observation)
    new_obs[top_key] = out
    return new_obs


# ============================================================
# Monkey-patch predict_action
# ============================================================
from lerobot.utils import control_utils  # noqa: E402

_original_predict_action = control_utils.predict_action


def patched_predict_action(observation, policy, device, preprocessor, postprocessor,
                            use_amp, task=None, robot_type=None):
    if task:
        target_key = task.lower().replace("give me ", "").strip()
        target = PROMPT_TO_CLASS.get(target_key)
        if target:
            observation = _apply_top_mask_to_obs(observation, target)
    return _original_predict_action(
        observation=observation, policy=policy, device=device,
        preprocessor=preprocessor, postprocessor=postprocessor,
        use_amp=use_amp, task=task, robot_type=robot_type,
    )


control_utils.predict_action = patched_predict_action

# 일부 모듈은 `from ... import predict_action` 후 사용 — 같이 patch
try:
    import lerobot.scripts.lerobot_record as _record_mod
    if hasattr(_record_mod, "predict_action"):
        _record_mod.predict_action = patched_predict_action
except Exception:
    pass

print(f"[C1 wrapper] predict_action patched")
print(f"  mask_mode={MASK_MODE}  pad={PAD}  top_key_hint={TOP_KEY_HINT!r}  conf={CONF_THR}")
print(f"  yolo={YOLO_WEIGHTS}")


# ============================================================
# lerobot-record 호출 (CLI 인자 그대로)
# ============================================================
if __name__ == "__main__":
    from lerobot.scripts.lerobot_record import main as _record_main
    _record_main()
