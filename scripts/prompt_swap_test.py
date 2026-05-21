#!/usr/bin/env python3
"""Prompt Swap Test — language conditioning 작동 여부 검증.

같은 vision/state input에 prompt만 swap → 각 prompt별 action 차이 측정.
- 비대각선 diff 크면: 모델이 prompt로 행동 변조 (language conditioning 작동)
- 비대각선 diff 미미: 모델이 prompt 무시 → E 방향(mask-guided BC) 적합

LeRobot 표준 API만 사용 (predict_action / SmolVLAPolicy / BiOmxFollower / make_pre_post_processors).

사용 예:
    python scripts/prompt_swap_test.py \\
        --policy_repo minssuung/store_play_smolvla_phase3_full \\
        --prompts "give me strawberry" "give me pineapple" "give me kiwi" "give me broccoli" "give me grape"
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # headless — Qt 의존성 제거 (cv2/qt와 충돌 방지)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import torch
from ultralytics import YOLO

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.robots.bi_omx_follower import BiOmxFollower, BiOmxFollowerConfig
from lerobot.utils.control_utils import predict_action
from lerobot.utils.device_utils import get_safe_torch_device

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

INPUT_HW = (256, 256)


def yolo_mask_from_image(yolo: YOLO, img_rgb: np.ndarray, conf: float, pad_px: int) -> np.ndarray:
    """학습 mask(regen_mask_videos_selective.py)와 동일하게 모든 detect 객체 highlight."""
    h, w = img_rgb.shape[:2]
    mask = np.zeros((h, w, 3), dtype=np.uint8)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    res = yolo.predict(img_bgr, conf=conf, iou=0.5, verbose=False)
    r = res[0]
    if r.boxes is None or len(r.boxes) == 0:
        return mask
    for x1, y1, x2, y2 in r.boxes.xyxy.cpu().numpy():
        x1 = int(max(0, x1 - pad_px))
        y1 = int(max(0, y1 - pad_px))
        x2 = int(min(w, x2 + pad_px))
        y2 = int(min(h, y2 + pad_px))
        mask[y1:y2, x1:x2, :] = 255
    return mask


def resize_hwc(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    return cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)


def build_state_vector(obs: dict) -> np.ndarray:
    return np.array([obs[k] for k in ACTION_KEYS], dtype=np.float32)


def reseed(seed: int) -> None:
    """torch + numpy seed 고정 — flow matching noise 재현성 확보."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def main():
    ap = argparse.ArgumentParser(description="prompt swap test")
    ap.add_argument(
        "--policy_repo",
        default="minssuung/store_play_smolvla_phase3_full",
        help="SmolVLA 체크포인트 (HF repo id 또는 로컬 경로)",
    )
    ap.add_argument(
        "--prompts",
        nargs="+",
        required=True,
        help='swap할 prompt 목록 (2개 이상). 예: --prompts "give me strawberry" "give me pineapple"',
    )
    ap.add_argument(
        "--yolo_weights",
        default="/home/kyle/omx_store_play/models/yolov8n_storeplay_r7/weights/best.pt",
    )
    ap.add_argument("--yolo_conf", type=float, default=0.25)
    ap.add_argument("--mask_pad", type=int, default=12)
    ap.add_argument("--device", default="cuda", help="cuda|cpu")
    ap.add_argument("--robot_id", default="store_play_bimanual")
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="flow matching noise 시드. prompt 외 모든 stochastic 영향 제거",
    )
    ap.add_argument(
        "--n_trials",
        type=int,
        default=3,
        help="prompt당 동일 seed로 N번 호출 → 평균/표준편차 확인. n=1이면 단일 sample",
    )
    ap.add_argument(
        "--out_dir",
        default="/home/kyle/omx_store_play/.run_logs/prompt_swap_test",
        help="capture 이미지 + heatmap 저장 디렉토리",
    )
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(args.prompts) < 2:
        sys.exit("ERROR: --prompts에 2개 이상 필요")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("prompt_swap_test")

    # 1. Policy + processors
    log.info(f"policy 로딩: {args.policy_repo}")
    policy = SmolVLAPolicy.from_pretrained(args.policy_repo)
    policy.to(args.device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=args.policy_repo
    )
    device = get_safe_torch_device(args.device)

    # 2. YOLO
    log.info(f"YOLO 로딩: {args.yolo_weights}")
    yolo = YOLO(args.yolo_weights)

    # 3. Robot + cam — 1 frame만 capture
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

    log.info("1 frame capture...")
    obs = robot.get_observation()
    state = build_state_vector(obs)
    top_rgb = obs["top"]
    wl_rgb = obs["wrist_left"]
    wr_rgb = obs["wrist_right"]
    mask_top_raw = yolo_mask_from_image(yolo, top_rgb, args.yolo_conf, args.mask_pad)
    mask_wr_raw = yolo_mask_from_image(yolo, wr_rgb, args.yolo_conf, args.mask_pad)
    mt_pix = int((mask_top_raw > 0).any(axis=-1).sum())
    mw_pix = int((mask_wr_raw > 0).any(axis=-1).sum())
    log.info(f"mask_top pixels={mt_pix}, mask_wrist_right pixels={mw_pix}")
    if mt_pix == 0 and mw_pix == 0:
        log.warning("YOLO가 어떤 객체도 detect하지 못함 — mask가 비어있음. "
                    "장면에 객체를 둔 뒤 다시 실행 권장.")

    # robot 더 안 씀
    robot.disconnect()

    # capture 저장 (RGB → BGR for cv2.imwrite)
    cv2.imwrite(str(out_dir / "top.png"), cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "wrist_left.png"), cv2.cvtColor(wl_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "wrist_right.png"), cv2.cvtColor(wr_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "mask_top.png"), mask_top_raw)
    cv2.imwrite(str(out_dir / "mask_wrist_right.png"), mask_wr_raw)
    log.info(f"capture 저장: {out_dir}")

    # capture grid 한 장으로 모음
    fig_cap, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes[0, 0].imshow(top_rgb); axes[0, 0].set_title("top"); axes[0, 0].axis("off")
    axes[0, 1].imshow(wl_rgb); axes[0, 1].set_title("wrist_left"); axes[0, 1].axis("off")
    axes[0, 2].imshow(wr_rgb); axes[0, 2].set_title("wrist_right"); axes[0, 2].axis("off")
    axes[1, 0].imshow(mask_top_raw); axes[1, 0].set_title(f"mask_top ({mt_pix}px)"); axes[1, 0].axis("off")
    axes[1, 1].axis("off")
    axes[1, 2].imshow(mask_wr_raw); axes[1, 2].set_title(f"mask_wrist_right ({mw_pix}px)"); axes[1, 2].axis("off")
    fig_cap.suptitle("Prompt Swap Test — Captured frame", fontsize=14)
    fig_cap.tight_layout()
    fig_cap.savefig(out_dir / "captures.png", dpi=100, bbox_inches="tight")
    plt.close(fig_cap)

    top = resize_hwc(top_rgb, INPUT_HW)
    wl = resize_hwc(wl_rgb, INPUT_HW)
    wr = resize_hwc(wr_rgb, INPUT_HW)
    mask_top = resize_hwc(mask_top_raw, INPUT_HW)
    mask_wr = resize_hwc(mask_wr_raw, INPUT_HW)

    obs_frame = {
        "observation.state": state,
        "observation.images.top": top,
        "observation.images.wrist_left": wl,
        "observation.images.wrist_right": wr,
        "observation.images.mask_top": mask_top,
        "observation.images.mask_wrist_right": mask_wr,
    }

    # 4. prompt별 action 추출 — 같은 seed로 N trial
    log.info(f"prompt swap 추론 시작 (seed={args.seed}, n_trials={args.n_trials})")
    actions: dict[str, np.ndarray] = {}  # prompt → mean action (12,)
    actions_std: dict[str, np.ndarray] = {}  # prompt → std (12,)
    for prompt in args.prompts:
        trials = []
        for trial in range(args.n_trials):
            policy.reset()  # action queue 비움 → 매번 forward 강제
            reseed(args.seed + trial * 1000)  # trial별 다른 seed, prompt 간엔 동일 seed
            action_tensor = predict_action(
                observation=obs_frame,
                policy=policy,
                device=device,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                use_amp=False,
                task=prompt,
                robot_type="bi_omx_follower",
            )
            a = action_tensor.detach().cpu().numpy().astype(np.float32)
            if a.ndim == 2:
                a = a[0]
            trials.append(a)
        trials = np.stack(trials, axis=0)  # (n_trials, 12)
        actions[prompt] = trials.mean(axis=0)
        actions_std[prompt] = trials.std(axis=0)
        log.info(f"prompt={prompt!r}  mean={actions[prompt].round(3).tolist()}")

    # 5. action diff matrix (prompt × prompt L2)
    prompts = list(actions.keys())
    print()
    print("=" * 80)
    print("Action L2 distance matrix (prompt vs prompt)")
    print("=" * 80)
    col_w = 14
    name_w = 28
    header = f"{'':<{name_w}}" + "".join(f"{p[:col_w-1]:<{col_w}}" for p in prompts)
    print(header)
    for pi in prompts:
        row = [f"{pi[:name_w-1]:<{name_w}}"]
        for pj in prompts:
            d = float(np.linalg.norm(actions[pi] - actions[pj]))
            row.append(f"{d:<{col_w}.4f}")
        print("".join(row))

    # 6. trial-internal noise (같은 prompt 안에서 seed별 변동)
    print()
    print("=" * 80)
    print(f"Within-prompt action std (seed별 변동, n_trials={args.n_trials})")
    print("같은 prompt에서 seed만 바꿨을 때 action이 얼마나 흔들리는지 — noise level baseline")
    print("=" * 80)
    for pi in prompts:
        s = actions_std[pi]
        print(f"  {pi[:name_w]:<{name_w}}  mean_std={s.mean():.4f}  max_std={s.max():.4f}")

    # 7. 해석 가이드
    cross = []
    for i, pi in enumerate(prompts):
        for j, pj in enumerate(prompts):
            if i < j:
                cross.append(float(np.linalg.norm(actions[pi] - actions[pj])))
    within = float(np.mean([actions_std[p].mean() for p in prompts]))
    cross_mean = float(np.mean(cross)) if cross else 0.0

    ratio = cross_mean / max(within, 1e-9)
    print()
    print("=" * 80)
    print("해석")
    print("=" * 80)
    print(f"  cross-prompt L2 (prompt별 차이) 평균: {cross_mean:.4f}")
    print(f"  within-prompt std (seed 노이즈) 평균:   {within:.4f}")
    print(f"  비율 cross/within = {ratio:.2f}")
    print()
    print("  - 비율 < 1 : prompt 영향이 noise보다 작음 → 모델이 prompt 무시 (E 방향 적합)")
    print("  - 비율 ~ 1~3 : prompt 영향이 noise 수준 ~ 약간 큼 → 약한 language conditioning")
    print("  - 비율 > 3 : prompt가 action을 분명히 변조 → language conditioning 작동")

    # 8. heatmap 시각화
    n = len(prompts)
    mat = np.zeros((n, n), dtype=np.float32)
    for i, pi in enumerate(prompts):
        for j, pj in enumerate(prompts):
            mat[i, j] = np.linalg.norm(actions[pi] - actions[pj])
    fig_hm, ax = plt.subplots(figsize=(max(8, n * 1.5), max(6, n * 1.2)))
    im = ax.imshow(mat, cmap="viridis")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(prompts, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(prompts, fontsize=9)
    fig_hm.colorbar(im, ax=ax, label="L2 distance")
    vmax = float(mat.max()) if mat.max() > 0 else 1.0
    for i in range(n):
        for j in range(n):
            color = "white" if mat[i, j] < vmax / 2 else "black"
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                    color=color, fontsize=8)
    ax.set_title(
        f"Prompt Swap — Action L2 distance (cross/within = {ratio:.2f})",
        fontsize=11,
    )
    fig_hm.tight_layout()
    fig_hm.savefig(out_dir / "heatmap.png", dpi=100, bbox_inches="tight")
    plt.close(fig_hm)
    log.info(f"heatmap 저장: {out_dir/'heatmap.png'}")
    log.info(f"capture grid:  {out_dir/'captures.png'}")


if __name__ == "__main__":
    main()
