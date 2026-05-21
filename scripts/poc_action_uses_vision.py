"""Action expert가 vision feature를 실제로 활용하는지 ablation 검증.

방법:
1. 같은 sample에 대해 action 예측 두 번:
   - (a) 정상 image
   - (b) 검은 image (vision 정보 제거)
2. 두 action chunk 차이 측정 (MSE, cosine)
3. 큰 차이 = vision 활용. 작은 차이 = 무시

다양한 변형:
- Vision만 검게 (text + state 정상)
- Vision shuffle (다른 sample의 image)
- Vision zero (검은 영상)

각 task 5 sample × 5 class = 25 sample.
"""

from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import random
from pathlib import Path

import numpy as np
import polars as pl
import torch
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
DATA_PARQUET = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet"
REPO_ID = "minssuung/store_play_v1_en"
DATASET_ROOT = "/home/kyle/omx_store_play/datasets/store_play_v1_en"
POLICY_REPO = "minssuung/store_play_smolvla_en"
SAMPLES_PER_CLASS = 5
SEED = 42
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/poc_action_ablation")


def load_samples():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    df = pl.read_parquet(DATA_PARQUET)
    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
    out = []
    rng = random.Random(SEED)
    for cls in CLASSES:
        sub = df.filter(pl.col(f"conf_{cls}").is_not_null()).sort(f"conf_{cls}", descending=True)
        head = sub.head(200).to_dicts()
        rng.shuffle(head)
        for pick in head[:SAMPLES_PER_CLASS]:
            sample = ds[pick["global_index"]]
            out.append({
                "class": cls,
                "global_idx": pick["global_index"],
                "bbox": pick[f"bbox_{cls}"],
                "sample": sample,  # entire LeRobot sample dict
            })
    return out


def make_black_sample(sample, which="top"):
    """sample의 vision 채널 검은 이미지로 교체. 다른 view는 정상."""
    new_sample = {k: v for k, v in sample.items()}
    keys = []
    if which == "top":
        keys = ["observation.images.top"]
    elif which == "all":
        keys = ["observation.images.top", "observation.images.wrist_left", "observation.images.wrist_right"]
    elif which == "wrist":
        keys = ["observation.images.wrist_left", "observation.images.wrist_right"]
    for k in keys:
        if k in new_sample and isinstance(new_sample[k], torch.Tensor):
            new_sample[k] = torch.zeros_like(new_sample[k])
    return new_sample


def predict_action(policy, preprocessor, sample):
    """Policy를 통해 action chunk 예측."""
    # Add batch dim, move to cuda
    batch = {}
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.unsqueeze(0).cuda()
        elif isinstance(v, str):
            batch[k] = [v]
        else:
            batch[k] = v
    # preprocessor: key remap, normalize, etc.
    batch = preprocessor(batch)
    with torch.no_grad():
        policy.reset()
        action = policy.predict_action_chunk(batch)
    return action.squeeze(0).cpu()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[load] SmolVLA policy + preprocessor...")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    policy = SmolVLAPolicy.from_pretrained(POLICY_REPO)
    policy = policy.cuda().eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=POLICY_REPO,
    )
    print(f"[load] policy + preprocessor loaded, device={next(policy.parameters()).device}")

    print("[load] samples...")
    samples = load_samples()
    print(f"[load] {len(samples)} samples")

    results = []
    for i, s in enumerate(samples):
        print(f"\n[{i+1}/{len(samples)}] {s['class']} gi={s['global_idx']}")
        sample = s["sample"]

        # Normal prediction
        action_normal = predict_action(policy, preprocessor, sample)

        # Black TOP only
        sample_black_top = make_black_sample(sample, "top")
        action_btop = predict_action(policy, preprocessor, sample_black_top)

        # Black wrist
        sample_black_wrist = make_black_sample(sample, "wrist")
        action_bwrist = predict_action(policy, preprocessor, sample_black_wrist)

        # Black all cameras
        sample_black_all = make_black_sample(sample, "all")
        action_ball = predict_action(policy, preprocessor, sample_black_all)

        # Differences
        mse_btop = (action_normal - action_btop).pow(2).mean().item()
        mse_bwrist = (action_normal - action_bwrist).pow(2).mean().item()
        mse_ball = (action_normal - action_ball).pow(2).mean().item()
        norm_normal = action_normal.norm().item()

        # 첫 프레임의 그리퍼 위치 (action[0, :7] = left arm, action[0, 7:14] = right arm? — 확인 필요)
        # End-effector 위치 추정 — 단순화: action[0] full vector L2 norm
        # 더 의미 있는 metric: action chunk 첫 5 step의 차이
        diff_first5_btop = (action_normal[:5] - action_btop[:5]).abs().mean().item()
        diff_first5_ball = (action_normal[:5] - action_ball[:5]).abs().mean().item()

        results.append({
            "class": s["class"], "global_idx": s["global_idx"],
            "norm_normal": norm_normal,
            "mse_btop": mse_btop, "mse_bwrist": mse_bwrist, "mse_ball": mse_ball,
            "diff_first5_btop": diff_first5_btop, "diff_first5_ball": diff_first5_ball,
        })
        print(f"  action_norm={norm_normal:.3f}  MSE(blacktop)={mse_btop:.5f}  "
              f"MSE(blackwrist)={mse_bwrist:.5f}  MSE(blackall)={mse_ball:.5f}")

    # 통계
    print("\n" + "="*60 + "\n[summary] per-class MSE\n" + "="*60)
    print(f"{'class':<12}  {'MSE(black top)':>16}  {'MSE(black wrist)':>17}  {'MSE(black all)':>16}")
    by_class = {c: [r for r in results if r["class"] == c] for c in CLASSES}
    for c, rs in by_class.items():
        mt = np.mean([r["mse_btop"] for r in rs])
        mw = np.mean([r["mse_bwrist"] for r in rs])
        ma = np.mean([r["mse_ball"] for r in rs])
        print(f"  {c:<12}  {mt:>16.5f}  {mw:>17.5f}  {ma:>16.5f}")

    # 전체
    all_mse_btop = np.mean([r["mse_btop"] for r in results])
    all_mse_bwrist = np.mean([r["mse_bwrist"] for r in results])
    all_mse_ball = np.mean([r["mse_ball"] for r in results])
    all_norm = np.mean([r["norm_normal"] for r in results])

    print(f"\n[overall]")
    print(f"  action norm:        {all_norm:.3f}")
    print(f"  MSE (black top):    {all_mse_btop:.5f}  ({all_mse_btop/all_norm*100:.3f}% of norm)")
    print(f"  MSE (black wrist):  {all_mse_bwrist:.5f}  ({all_mse_bwrist/all_norm*100:.3f}%)")
    print(f"  MSE (black all):    {all_mse_ball:.5f}  ({all_mse_ball/all_norm*100:.3f}%)")

    # 해석
    print(f"\n[interpretation]")
    if all_mse_ball < all_mse_btop * 1.5:
        print("  Black all과 black top 차이가 비슷 → top 외 다른 view 무시?")
    if all_mse_btop < 0.001:
        print("  Black top MSE 매우 작음 → top vision 거의 활용 안 함 (action 거의 동일)")
    elif all_mse_btop < all_norm * 0.01:
        print("  Black top MSE 작음 → top vision의 영향 1% 미만")
    else:
        print(f"  Black top MSE {all_mse_btop:.4f} — top vision 어느 정도 활용")

    # 시각화
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(CLASSES))
    w = 0.25
    means_btop = [np.mean([r["mse_btop"] for r in by_class[c]]) for c in CLASSES]
    means_bwrist = [np.mean([r["mse_bwrist"] for r in by_class[c]]) for c in CLASSES]
    means_ball = [np.mean([r["mse_ball"] for r in by_class[c]]) for c in CLASSES]
    ax.bar(x - w, means_btop, w, label="Black TOP only", color="#4A90E2")
    ax.bar(x, means_bwrist, w, label="Black WRIST (both)", color="#F5A623")
    ax.bar(x + w, means_ball, w, label="Black ALL cameras", color="#E94B6E")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("Action chunk MSE (vs normal prediction)")
    ax.set_title(f"Action expert가 vision feature를 활용하나? — ablation test\n"
                 f"Higher MSE = vision dependence. Lower = ignores vision",
                 fontsize=12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(means_btop):
        ax.text(i - w, v + 0.0001, f"{v:.4f}", ha="center", fontsize=8)
    for i, v in enumerate(means_bwrist):
        ax.text(i, v + 0.0001, f"{v:.4f}", ha="center", fontsize=8)
    for i, v in enumerate(means_ball):
        ax.text(i + w, v + 0.0001, f"{v:.4f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ablation_mse.png", dpi=110, bbox_inches="tight")
    print(f"\n[viz] saved {OUT_DIR}/ablation_mse.png")


if __name__ == "__main__":
    main()
