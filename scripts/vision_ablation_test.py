#!/usr/bin/env python3
"""Vision Ablation Test — vision 입력이 action 출력에 영향 미치는지 검증.

같은 prompt + state 고정 + vision을 condition별로 변형(zero-out)해서 baseline 대비 action L2 측정.
- baseline 대비 L2가 noise보다 크면: 그 cam이 action에 영향
- L2가 noise 수준: 그 cam을 모델이 무시

LeRobot 표준 API만 사용.

사용 예:
    python scripts/vision_ablation_test.py \\
        --policy_repo minssuung/store_play_smolvla_phase3_full \\
        --prompt "give me strawberry"
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # headless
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
    "left_shoulder_pan.pos", "left_shoulder_lift.pos", "left_elbow_flex.pos",
    "left_wrist_flex.pos", "left_wrist_roll.pos", "left_gripper.pos",
    "right_shoulder_pan.pos", "right_shoulder_lift.pos", "right_elbow_flex.pos",
    "right_wrist_flex.pos", "right_wrist_roll.pos", "right_gripper.pos",
]

INPUT_HW = (256, 256)

CAM_KEYS = [
    "observation.images.top",
    "observation.images.wrist_left",
    "observation.images.wrist_right",
    "observation.images.mask_top",
    "observation.images.mask_wrist_right",
]


def yolo_mask_from_image(yolo: YOLO, img_rgb: np.ndarray, conf: float, pad_px: int) -> np.ndarray:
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
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def run_inference(policy, preprocessor, postprocessor, device, obs_frame, prompt, seed, n_trials):
    """동일 obs+prompt에서 n_trial × 다른 seed → mean action 반환."""
    trials = []
    for t in range(n_trials):
        policy.reset()
        reseed(seed + t * 1000)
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
    trials = np.stack(trials, axis=0)
    return trials.mean(axis=0), trials.std(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_repo", default="minssuung/store_play_smolvla_phase3_full")
    ap.add_argument("--prompt", default="give me strawberry", help="고정 prompt")
    ap.add_argument(
        "--yolo_weights",
        default="/home/kyle/omx_store_play/models/yolov8n_storeplay_r7/weights/best.pt",
    )
    ap.add_argument("--yolo_conf", type=float, default=0.25)
    ap.add_argument("--mask_pad", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--robot_id", default="store_play_bimanual")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_trials", type=int, default=3)
    ap.add_argument(
        "--out_dir",
        default="/home/kyle/omx_store_play/.run_logs/vision_ablation_test",
    )
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("vision_ablation_test")

    # 1. Policy
    log.info(f"policy 로딩: {args.policy_repo}")
    policy = SmolVLAPolicy.from_pretrained(args.policy_repo)
    policy.to(args.device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=args.policy_repo
    )
    device = get_safe_torch_device(args.device)

    # 2. YOLO
    yolo = YOLO(args.yolo_weights)

    # 3. Robot — 1 frame capture
    cam_cfg = {
        "top": OpenCVCameraConfig(index_or_path="/dev/cam_top", width=640, height=480, fps=30, fourcc="MJPG", warmup_s=15),
        "wrist_left": OpenCVCameraConfig(index_or_path="/dev/cam_wrist_left", width=640, height=480, fps=30, fourcc="MJPG", warmup_s=15),
        "wrist_right": OpenCVCameraConfig(index_or_path="/dev/cam_wrist_right", width=640, height=480, fps=30, fourcc="MJPG", warmup_s=15),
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
    obs = robot.get_observation()
    state = build_state_vector(obs)
    top_rgb = obs["top"]
    wl_rgb = obs["wrist_left"]
    wr_rgb = obs["wrist_right"]
    mask_top_raw = yolo_mask_from_image(yolo, top_rgb, args.yolo_conf, args.mask_pad)
    mask_wr_raw = yolo_mask_from_image(yolo, wr_rgb, args.yolo_conf, args.mask_pad)
    robot.disconnect()
    log.info(f"mask_top pix={int((mask_top_raw>0).any(axis=-1).sum())}, "
             f"mask_wr pix={int((mask_wr_raw>0).any(axis=-1).sum())}")

    # capture 저장
    cv2.imwrite(str(out_dir / "top.png"), cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "wrist_left.png"), cv2.cvtColor(wl_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "wrist_right.png"), cv2.cvtColor(wr_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "mask_top.png"), mask_top_raw)
    cv2.imwrite(str(out_dir / "mask_wrist_right.png"), mask_wr_raw)

    top = resize_hwc(top_rgb, INPUT_HW)
    wl = resize_hwc(wl_rgb, INPUT_HW)
    wr = resize_hwc(wr_rgb, INPUT_HW)
    mask_top = resize_hwc(mask_top_raw, INPUT_HW)
    mask_wr = resize_hwc(mask_wr_raw, INPUT_HW)
    zero_img = np.zeros((INPUT_HW[0], INPUT_HW[1], 3), dtype=np.uint8)

    baseline_frame = {
        "observation.state": state,
        "observation.images.top": top,
        "observation.images.wrist_left": wl,
        "observation.images.wrist_right": wr,
        "observation.images.mask_top": mask_top,
        "observation.images.mask_wrist_right": mask_wr,
    }

    # 4. ablation conditions
    conditions = {
        "baseline":         dict(baseline_frame),
        "all_vision_zero":  {**baseline_frame, **{k: zero_img for k in CAM_KEYS}},
        "rgb_zero":         {**baseline_frame, **{k: zero_img for k in CAM_KEYS[:3]}},
        "mask_both_zero":   {**baseline_frame, **{k: zero_img for k in CAM_KEYS[3:]}},
        "top_zero":         {**baseline_frame, "observation.images.top": zero_img},
        "wrist_left_zero":  {**baseline_frame, "observation.images.wrist_left": zero_img},
        "wrist_right_zero": {**baseline_frame, "observation.images.wrist_right": zero_img},
        "mask_top_zero":    {**baseline_frame, "observation.images.mask_top": zero_img},
        "mask_wr_zero":     {**baseline_frame, "observation.images.mask_wrist_right": zero_img},
    }

    log.info(f"prompt={args.prompt!r}, conditions={list(conditions.keys())}")

    # 5. 각 condition별 inference
    results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, frame in conditions.items():
        mean_a, std_a = run_inference(
            policy, preprocessor, postprocessor, device, frame,
            args.prompt, args.seed, args.n_trials
        )
        results[name] = (mean_a, std_a)
        log.info(f"  {name:<20}  mean={mean_a.round(2).tolist()[:6]}...")

    # 6. baseline 대비 L2
    baseline_a = results["baseline"][0]
    diffs: dict[str, float] = {}
    for name, (mean_a, _) in results.items():
        diffs[name] = float(np.linalg.norm(mean_a - baseline_a))

    within = float(np.mean([results[n][1].mean() for n in results.keys()]))
    print()
    print("=" * 80)
    print(f"Baseline 대비 L2 (prompt={args.prompt!r}, n_trials={args.n_trials})")
    print("=" * 80)
    for name in conditions.keys():
        d = diffs[name]
        ratio = d / max(within, 1e-9)
        marker = ""
        if name == "baseline":
            marker = ""
        elif ratio > 3:
            marker = "  ← 큰 영향"
        elif ratio > 1:
            marker = "  ← 영향 있음"
        else:
            marker = "  ← noise 수준 (영향 없음)"
        print(f"  {name:<20}  L2={d:.4f}   ratio_vs_noise={ratio:.2f}{marker}")
    print()
    print(f"  within-condition noise std 평균: {within:.4f}")
    print()
    print("  - ratio > 3 : 그 vision이 action에 강한 영향 → 모델이 적극 사용")
    print("  - ratio 1~3 : 약한 영향")
    print("  - ratio < 1 : noise 수준 → 모델이 그 vision 무시")

    # 7. bar chart
    names = [n for n in conditions.keys() if n != "baseline"]
    vals = [diffs[n] for n in names]
    ratios = [v / max(within, 1e-9) for v in vals]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    bars = ax.bar(names, vals, color=["tab:gray" if r < 1 else "tab:orange" if r < 3 else "tab:red" for r in ratios])
    ax.axhline(within, color="blue", linestyle="--", label=f"noise std ({within:.3f})")
    ax.set_ylabel("L2 distance from baseline action")
    ax.set_title(f"Vision ablation — prompt={args.prompt!r}")
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.legend()
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax = axes[1]
    bars = ax.bar(names, ratios, color=["tab:gray" if r < 1 else "tab:orange" if r < 3 else "tab:red" for r in ratios])
    ax.axhline(1, color="gray", linestyle=":", label="ratio=1 (noise)")
    ax.axhline(3, color="red", linestyle=":", label="ratio=3 (strong)")
    ax.set_ylabel("L2 / within-noise ratio")
    ax.set_title("Normalized influence (ratio vs noise)")
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.legend()
    for bar, r in zip(bars, ratios):
        ax.text(bar.get_x() + bar.get_width() / 2, r, f"{r:.2f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "ablation.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    log.info(f"ablation chart 저장: {out_dir/'ablation.png'}")

    # 8. capture grid
    fig_cap, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes[0, 0].imshow(top_rgb); axes[0, 0].set_title("top"); axes[0, 0].axis("off")
    axes[0, 1].imshow(wl_rgb); axes[0, 1].set_title("wrist_left"); axes[0, 1].axis("off")
    axes[0, 2].imshow(wr_rgb); axes[0, 2].set_title("wrist_right"); axes[0, 2].axis("off")
    mt_pix = int((mask_top_raw > 0).any(axis=-1).sum())
    mw_pix = int((mask_wr_raw > 0).any(axis=-1).sum())
    axes[1, 0].imshow(mask_top_raw); axes[1, 0].set_title(f"mask_top ({mt_pix}px)"); axes[1, 0].axis("off")
    axes[1, 1].axis("off")
    axes[1, 2].imshow(mask_wr_raw); axes[1, 2].set_title(f"mask_wrist_right ({mw_pix}px)"); axes[1, 2].axis("off")
    fig_cap.suptitle("Vision Ablation Test — Captured frame", fontsize=14)
    fig_cap.tight_layout()
    fig_cap.savefig(out_dir / "captures.png", dpi=100, bbox_inches="tight")
    plt.close(fig_cap)


if __name__ == "__main__":
    main()
