"""학습 머신과 동일 metric으로 grounding 측정.

학습 머신 방법 (60%):
1. 각 episode frame 120 (5종 다 보임) 선택
2. 5 prompt로 50 step chunk 예측 (50, 12)
3. GT = 같은 episode frame 120~169 실제 trajectory (50, 12)
4. L2(pred, gt) 가장 작은 prompt = 정답
5. n=75 → 45/75 = 60%

우리 차이:
- 우리: pred[0]만 vs sample["action"] (1 frame)
- 학습 머신: full pred chunk vs full GT trajectory (50 frame)
"""

from __future__ import annotations
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import random
from pathlib import Path
import numpy as np
import polars as pl
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
PROMPTS = {
    "strawberry": "give me strawberry", "broccoli": "give me broccoli",
    "grape": "give me grapes", "kiwi": "give me kiwi", "pineapple": "give me pineapple",
}
REPO_ID = "minssuung/store_play_v1_en"
DATASET_ROOT = "/home/kyle/omx_store_play/datasets/store_play_v1_en"
POLICY_REPO = "minssuung/store_play_smolvla_en"
SEED = 42
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/poc_grounding_matched")

EPISODES_PER_CLASS = 15  # 75개 총 (학습 머신과 동일)
TASK_RANGES = {  # episode index 범위 per class
    "strawberry": (0, 50),
    "broccoli":   (50, 100),
    "grape":      (100, 150),
    "kiwi":       (150, 200),
    "pineapple":  (200, 250),
}
FRAME_OFFSET = 120  # episode 시작에서 120번째 frame
CHUNK_LEN = 50


def gather_test_samples():
    """각 task에서 15 episode × frame 120 → 75 samples."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
    ep_pd = ds.meta.episodes.to_pandas()

    rng = random.Random(SEED)
    out = []
    for cls, (lo, hi) in TASK_RANGES.items():
        ep_indices = list(range(lo, hi))
        rng.shuffle(ep_indices)
        picked = ep_indices[:EPISODES_PER_CLASS]
        for ep_idx in picked:
            row = ep_pd[ep_pd["episode_index"] == ep_idx]
            if row.empty: continue
            start = int(row["dataset_from_index"].iloc[0])
            end = int(row["dataset_to_index"].iloc[0])
            global_idx = start + FRAME_OFFSET
            if global_idx + CHUNK_LEN > end:
                # episode 짧으면 가능한 후반 frame
                global_idx = max(start, end - CHUNK_LEN - 1)
            # 현재 frame
            sample = ds[global_idx]
            # GT trajectory: frame [global_idx, global_idx+CHUNK_LEN]
            gt_traj = []
            for i in range(CHUNK_LEN):
                if global_idx + i > end:
                    break
                gt_traj.append(ds[global_idx + i]["action"])
            gt_traj = torch.stack(gt_traj)  # (chunk_len_actual, action_dim)
            out.append({
                "class": cls,
                "episode": ep_idx,
                "global_idx": global_idx,
                "sample": sample,
                "gt_traj": gt_traj,  # (CHUNK_LEN, 14)
            })
    return out


def predict_chunk(policy, preprocessor, postprocessor, sample, prompt, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    batch = {}
    for k, v in sample.items():
        if k == "task":
            batch[k] = [prompt]
        elif isinstance(v, torch.Tensor):
            batch[k] = v.unsqueeze(0).cuda()
        elif isinstance(v, str):
            batch[k] = [v]
        else:
            batch[k] = v
    batch = preprocessor(batch)
    with torch.no_grad():
        policy.reset()
        action = policy.predict_action_chunk(batch)
    if postprocessor is not None:
        action = postprocessor(action)
    return action.squeeze(0).cpu()  # (chunk_size, action_dim)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[load] policy...")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    policy = SmolVLAPolicy.from_pretrained(POLICY_REPO).cuda().eval()
    preproc, postproc = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=POLICY_REPO)

    print("[load] samples...")
    samples = gather_test_samples()
    print(f"[load] {len(samples)} samples (target 75 = 15 × 5)")

    correct = 0
    per_class = {c: {"correct": 0, "total": 0} for c in CLASSES}
    confusion = {c: {p: 0 for p in CLASSES} for c in CLASSES}
    distances = {}  # (i, prompt_cls) → L2

    for i, s in enumerate(samples):
        if i % 10 == 0:
            print(f"  [{i}/{len(samples)}] {s['class']} ep{s['episode']}")
        gt_traj = s["gt_traj"]  # (chunk_len_actual, action_dim)
        l2_per_prompt = {}
        for prompt_cls in CLASSES:
            pred = predict_chunk(policy, preproc, postproc, s["sample"],
                                  PROMPTS[prompt_cls], seed=SEED)
            n_step = min(pred.shape[0], gt_traj.shape[0])
            n_dim = min(pred.shape[1], gt_traj.shape[1])
            # L2 (학습 머신 방식)
            l2 = (pred[:n_step, :n_dim] - gt_traj[:n_step, :n_dim]).pow(2).sum().sqrt().item()
            l2_per_prompt[prompt_cls] = l2
            distances[(i, prompt_cls)] = l2
        best = min(l2_per_prompt, key=l2_per_prompt.get)
        per_class[s["class"]]["total"] += 1
        confusion[s["class"]][best] += 1
        if best == s["class"]:
            correct += 1
            per_class[s["class"]]["correct"] += 1

    acc = correct / len(samples)
    print(f"\n{'='*60}\n[result] task identification (FULL CHUNK L2)\n{'='*60}")
    print(f"Overall: {correct}/{len(samples)} = {acc*100:.1f}%")
    print(f"\nPer-class:")
    for c in CLASSES:
        t = per_class[c]["total"]
        cc = per_class[c]["correct"]
        if t > 0:
            print(f"  {c:<12} {cc}/{t} = {cc/t*100:.1f}%")

    print(f"\nConfusion (true → predicted):")
    print(f"  {'true \\ pred':<13}  " + "  ".join(f"{c[:6]:>7}" for c in CLASSES))
    for true_c in CLASSES:
        row = f"  {true_c:<13}  "
        for pred_c in CLASSES:
            row += f"  {confusion[true_c][pred_c]:>5}"
        print(row)

    # 95% CI
    p = acc
    n = len(samples)
    std = np.sqrt(p * (1-p) / n)
    ci_low = max(0, p - 1.96 * std)
    ci_hi = min(1, p + 1.96 * std)
    print(f"\n95% CI: [{ci_low*100:.1f}%, {ci_hi*100:.1f}%]")

    # 비교
    print(f"\n[comparison]")
    print(f"  학습 머신:   60% (n=75)")
    print(f"  노트북 (이번): {acc*100:.0f}% (n={len(samples)})")
    if abs(acc - 0.60) < 0.10:
        print(f"  → 일치 범위 내 (10%p 이내)")
    else:
        print(f"  → 여전히 차이. 다른 요인 확인 필요 (sample 선택, seed 등)")

    # 시각화
    fig, ax = plt.subplots(figsize=(10, 6))
    mat = np.array([[confusion[t][p] for p in CLASSES] for t in CLASSES])
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(5), CLASSES, rotation=45)
    ax.set_yticks(range(5), CLASSES)
    ax.set_xlabel("Predicted task")
    ax.set_ylabel("True task")
    ax.set_title(f"Matched-methodology grounding — acc {acc*100:.0f}% (n={n})\n"
                  f"95% CI [{ci_low*100:.0f}%, {ci_hi*100:.0f}%]")
    for i in range(5):
        for j in range(5):
            v = mat[i, j]
            ax.text(j, i, str(v), ha="center", va="center",
                     color="white" if v > 8 else "black")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "matched_grounding.png", dpi=110, bbox_inches="tight")
    print(f"\n[viz] saved {OUT_DIR}/matched_grounding.png")


if __name__ == "__main__":
    main()
