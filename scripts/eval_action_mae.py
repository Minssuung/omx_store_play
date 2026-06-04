#!/usr/bin/env python3
"""ACT / SmolVLA offline action MAE 평가 (실제 로봇 불필요).

목적: ACT vs SmolVLA를 동일 episode·동일 지표로 정량 비교.
phase6_roi dataset(이미 ROI 마스킹됨)의 frame을 open-loop replay하여
predicted action vs ground-truth action의 L1 MAE를 joint별/전체로 측정한다.

dataset이 이미 ROI라 실시간 YOLO 오차가 끼지 않아 "순수 policy 예측 정확도"만 비교된다.

LeRobot 표준 API만 사용:
  - LeRobotDataset            (데이터 로딩)
  - <Policy>.from_pretrained  (정책 로딩, roi_inference.load_policy 재사용 형태)
  - make_pre_post_processors  (전/후처리 파이프라인)
  - predict_action            (single-step 추론 — roi_inference와 동일 경로)

자체 학습/추론 루프를 구현하지 않는다. select_action은 predict_action 내부에서 호출된다.

한계: open-loop라 누적오차(compounding error)는 반영 안 됨. "예측 정확도" 정량 비교용.

사용 예:
    python scripts/eval_action_mae.py --policy_type act \
        --policy_repo minssuung/store_play_act_v2_en_phase6_roi_step400k \
        --episodes 0,1,2,3,4

    python scripts/eval_action_mae.py --policy_type smolvla \
        --policy_repo minssuung/store_play_smolvla_phase6_roi \
        --episodes 0,1,2,3,4
"""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import torch
import cv2

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.control_utils import predict_action
from lerobot.utils.device_utils import get_safe_torch_device

ACTION_KEYS: list[str] = [
    "left_shoulder_pan.pos", "left_shoulder_lift.pos", "left_elbow_flex.pos",
    "left_wrist_flex.pos", "left_wrist_roll.pos", "left_gripper.pos",
    "right_shoulder_pan.pos", "right_shoulder_lift.pos", "right_elbow_flex.pos",
    "right_wrist_flex.pos", "right_wrist_roll.pos", "right_gripper.pos",
]
CAM_KEYS = [
    "observation.images.top",
    "observation.images.wrist_left",
    "observation.images.wrist_right",
]
# roi_inference.py와 동일: policy별 입력 해상도 (config.json input_features 기준)
INPUT_HW_BY_POLICY = {"act": (480, 640), "smolvla": (256, 256)}


def load_policy(policy_type: str, policy_repo: str, device: str):
    if policy_type == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        return SmolVLAPolicy.from_pretrained(policy_repo).to(device).eval()
    if policy_type == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy
        return ACTPolicy.from_pretrained(policy_repo).to(device).eval()
    raise ValueError(f"unknown policy_type: {policy_type}")


def chw_float_to_hwc_uint8(t: torch.Tensor) -> np.ndarray:
    """dataset image (3,H,W) float[0,1] → (H,W,3) uint8 (predict_action 입력 형식)."""
    return (t.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).numpy()


def resize_hwc(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    return cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("eval_action_mae")

    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_type", required=True, choices=["act", "smolvla"])
    ap.add_argument("--policy_repo", required=True)
    ap.add_argument("--dataset_repo", default="minssuung/store_play_v2_en_phase6_roi")
    ap.add_argument("--episodes", default="0,1,2,3,4",
                    help="comma-separated episode indices (ACT/SmolVLA 동일하게 주면 공정 비교)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_frames_per_ep", type=int, default=None,
                    help="ep당 평가 frame 제한 (빠른 점검용). None이면 전체")
    ap.add_argument("--save_npz", default=None,
                    help="per-frame pred/gt/ep_idx 저장 경로 (깊은 분석용)")
    ap.add_argument("--n_action_steps", type=int, default=None,
                    help="chunk 재사용 step 수. 1=매 프레임 재추론(최신 관측), 클수록 stale")
    args = ap.parse_args()

    eps = [int(x) for x in args.episodes.split(",")]
    input_hw = INPUT_HW_BY_POLICY[args.policy_type]
    device = get_safe_torch_device(args.device)
    log.info(f"policy_type={args.policy_type}  repo={args.policy_repo}")
    log.info(f"episodes={eps}  input_hw={input_hw}")

    ds = LeRobotDataset(args.dataset_repo, episodes=eps)
    log.info(f"dataset frames={len(ds)} (eps={eps})")

    policy = load_policy(args.policy_type, args.policy_repo, args.device)
    if args.n_action_steps is not None:
        policy.config.n_action_steps = args.n_action_steps
        log.info(f"n_action_steps override = {args.n_action_steps}")
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=args.policy_repo
    )

    abs_errs: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    gts: list[np.ndarray] = []
    ep_ids: list[int] = []
    fr_ids: list[int] = []
    dts: list[float] = []
    prev_ep = None
    per_ep_count: dict[int, int] = {}

    for i in range(len(ds)):
        s = ds[i]
        ep = int(s["episode_index"])
        if ep != prev_ep:
            policy.reset()  # ep 시작마다 action chunk queue 초기화
            prev_ep = ep
            per_ep_count[ep] = 0
        if args.max_frames_per_ep is not None and per_ep_count[ep] >= args.max_frames_per_ep:
            continue
        per_ep_count[ep] += 1

        obs: dict = {"observation.state": s["observation.state"].numpy().astype(np.float32)}
        for ck in CAM_KEYS:
            img = chw_float_to_hwc_uint8(s[ck])
            obs[ck] = resize_hwc(img, input_hw)

        t0 = time.perf_counter()
        pred = predict_action(
            observation=obs, policy=policy, device=device,
            preprocessor=preprocessor, postprocessor=postprocessor,
            use_amp=False, task=s["task"], robot_type="bi_omx_follower",
        )
        dts.append(time.perf_counter() - t0)
        pred = pred.detach().cpu().numpy().astype(np.float32)
        if pred.ndim == 2:
            pred = pred[0]
        gt = s["action"].numpy().astype(np.float32)
        abs_errs.append(np.abs(pred - gt))
        preds.append(pred)
        gts.append(gt)
        ep_ids.append(ep)
        fr_ids.append(int(s["frame_index"]))

        if len(abs_errs) % 200 == 0:
            log.info(f"  evaluated {len(abs_errs)} frames ...")

    errs = np.stack(abs_errs)  # (N, 12)
    mae_joint = errs.mean(axis=0)
    mae_total = errs.mean()
    dt_ms = np.array(dts) * 1000.0

    print("\n" + "=" * 60)
    print(f"  policy_type : {args.policy_type}")
    print(f"  repo        : {args.policy_repo}")
    print(f"  episodes    : {eps}   frames={len(errs)}")
    print(f"  input_hw    : {input_hw}")
    print("-" * 60)
    print(f"  {'joint':28s} {'MAE (motor.pos)':>15s}")
    for k, v in zip(ACTION_KEYS, mae_joint):
        print(f"  {k:28s} {v:15.4f}")
    print("-" * 60)
    print(f"  {'TOTAL MAE':28s} {mae_total:15.4f}")
    print(f"  {'gripper MAE (L/R avg)':28s} "
          f"{(mae_joint[ACTION_KEYS.index('left_gripper.pos')] + mae_joint[ACTION_KEYS.index('right_gripper.pos')]) / 2:15.4f}")
    print("-" * 60)
    print(f"  추론 latency: mean={dt_ms.mean():.1f}ms  "
          f"p50={np.percentile(dt_ms,50):.1f}ms  p95={np.percentile(dt_ms,95):.1f}ms  "
          f"→ {1000.0/dt_ms.mean():.1f} Hz")
    print("=" * 60 + "\n")

    if args.save_npz:
        np.savez(args.save_npz,
                 pred=np.stack(preds), gt=np.stack(gts),
                 ep=np.array(ep_ids), fr=np.array(fr_ids),
                 joints=np.array(ACTION_KEYS))
        log.info(f"saved per-frame data → {args.save_npz}")


if __name__ == "__main__":
    main()
