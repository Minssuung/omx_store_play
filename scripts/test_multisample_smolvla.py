#!/usr/bin/env python3
"""SmolVLA flow-matching jitter를 multi-sample 평균으로 줄일 수 있는지 측정.
같은 관측에 N번 추론(매번 reset → stochastic 재샘플) 후 평균 → MAE/jitter 비교.
8번 추론해서 N=1,2,4,8 누적평균을 한 번에 평가.
"""
from __future__ import annotations
import argparse, numpy as np, torch, cv2
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.control_utils import predict_action
from lerobot.utils.device_utils import get_safe_torch_device

ACTION_KEYS = ["left_shoulder_pan.pos","left_shoulder_lift.pos","left_elbow_flex.pos",
    "left_wrist_flex.pos","left_wrist_roll.pos","left_gripper.pos",
    "right_shoulder_pan.pos","right_shoulder_lift.pos","right_elbow_flex.pos",
    "right_wrist_flex.pos","right_wrist_roll.pos","right_gripper.pos"]
CAM_KEYS = ["observation.images.top","observation.images.wrist_left","observation.images.wrist_right"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_repo", default="minssuung/store_play_smolvla_phase6_roi")
    ap.add_argument("--episodes", default="0,1")
    ap.add_argument("--max_frames_per_ep", type=int, default=100)
    ap.add_argument("--n_max", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    eps = [int(x) for x in args.episodes.split(",")]
    device = get_safe_torch_device(args.device)

    ds = LeRobotDataset(args.policy_repo and args.__dict__.get("dataset","minssuung/store_play_v2_en_phase6_roi"),
                        episodes=eps)
    policy = SmolVLAPolicy.from_pretrained(args.policy_repo).to(args.device).eval()
    policy.config.n_action_steps = 1  # 매 호출 재추론(=새 sample)
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.policy_repo)

    Ns = [1, 2, 4, 8]
    errs = {N: [] for N in Ns}
    fdiffs = {N: [] for N in Ns}  # frame-to-frame 변화 (jitter)
    prev_pred = {N: None for N in Ns}
    prev_ep = None
    cnt = {}
    for i in range(len(ds)):
        s = ds[i]; ep = int(s["episode_index"])
        if ep != prev_ep:
            prev_ep = ep; cnt[ep] = 0
            for N in Ns: prev_pred[N] = None
        if cnt[ep] >= args.max_frames_per_ep:
            continue
        cnt[ep] += 1
        obs = {"observation.state": s["observation.state"].numpy().astype(np.float32)}
        for ck in CAM_KEYS:
            img = (s[ck].clamp(0,1)*255).to(torch.uint8).permute(1,2,0).numpy()
            obs[ck] = cv2.resize(img, (256,256), interpolation=cv2.INTER_AREA)
        # n_max개 sample
        samp = []
        for _ in range(args.n_max):
            policy.reset()
            a = predict_action(obs, policy, device, pre, post, use_amp=False,
                               task=s["task"], robot_type="bi_omx_follower")
            a = a.detach().cpu().numpy().astype(np.float32)
            samp.append(a[0] if a.ndim==2 else a)
        samp = np.array(samp)  # (n_max,12)
        gt = s["action"].numpy().astype(np.float32)
        for N in Ns:
            p = samp[:N].mean(0)
            errs[N].append(np.abs(p-gt))
            if prev_pred[N] is not None:
                fdiffs[N].append(np.abs(p-prev_pred[N]))
            prev_pred[N] = p

    print("\n"+"="*56)
    print("  SmolVLA multi-sample 평균 효과 (jitter 줄이기)")
    print(f"  episodes={eps}  frames/ep≤{args.max_frames_per_ep}")
    print("-"*56)
    print(f"  {'N(평균샘플)':>12s} {'MAE':>10s} {'frame-diff(jitter)':>20s}")
    for N in Ns:
        mae = np.stack(errs[N]).mean()
        fd = np.stack(fdiffs[N]).mean()
        print(f"  {N:>12d} {mae:10.3f} {fd:20.3f}")
    print("="*56+"\n")


if __name__ == "__main__":
    main()
