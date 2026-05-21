"""Phase 1 (paraphrase) 모델 grounding 측정 — 학습 머신 metric과 동일.

Base 모델 측정 (poc_grounding_matched.py)와 같은 75 ep × frame 120 × full chunk L2.
POLICY_REPO만 phase1으로 변경.

비교:
  Base (store_play_smolvla_en):   52%   (이미 측정)
  Phase 1 (..._phase1):           ??%   (이번 측정)

차이가 CI ±10%p 밖이면 통계적 의미 있음.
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
POLICY_REPO = "/home/kyle/omx_store_play/models/store_play_smolvla_en_phase1"  # 변경됨
SEED = 42
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/poc_grounding_phase1")

EPISODES_PER_CLASS = 15  # 75개
TASK_RANGES = {
    "strawberry": (0, 50), "broccoli": (50, 100),
    "grape": (100, 150), "kiwi": (150, 200), "pineapple": (200, 250),
}
FRAME_OFFSET = 120
CHUNK_LEN = 50


def gather_test_samples():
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
                global_idx = max(start, end - CHUNK_LEN - 1)
            sample = ds[global_idx]
            gt_traj = []
            for i in range(CHUNK_LEN):
                if global_idx + i > end: break
                gt_traj.append(ds[global_idx + i]["action"])
            gt_traj = torch.stack(gt_traj)
            out.append({"class": cls, "episode": ep_idx, "global_idx": global_idx,
                         "sample": sample, "gt_traj": gt_traj})
    return out


def predict_chunk(policy, preprocessor, postprocessor, sample, prompt, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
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
    return action.squeeze(0).cpu()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[load] policy: {POLICY_REPO}")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    policy = SmolVLAPolicy.from_pretrained(POLICY_REPO).cuda().eval()
    preproc, postproc = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=POLICY_REPO)

    print("[load] samples...")
    samples = gather_test_samples()
    print(f"[load] {len(samples)} samples (target 75)")

    correct = 0
    per_class = {c: {"correct": 0, "total": 0} for c in CLASSES}
    confusion = {c: {p: 0 for p in CLASSES} for c in CLASSES}

    for i, s in enumerate(samples):
        if i % 10 == 0:
            print(f"  [{i}/{len(samples)}] {s['class']} ep{s['episode']}")
        gt_traj = s["gt_traj"]
        l2_per_prompt = {}
        for prompt_cls in CLASSES:
            pred = predict_chunk(policy, preproc, postproc, s["sample"],
                                  PROMPTS[prompt_cls], seed=SEED)
            n_step = min(pred.shape[0], gt_traj.shape[0])
            n_dim = min(pred.shape[1], gt_traj.shape[1])
            l2 = (pred[:n_step, :n_dim] - gt_traj[:n_step, :n_dim]).pow(2).sum().sqrt().item()
            l2_per_prompt[prompt_cls] = l2
        best = min(l2_per_prompt, key=l2_per_prompt.get)
        per_class[s["class"]]["total"] += 1
        confusion[s["class"]][best] += 1
        if best == s["class"]:
            correct += 1
            per_class[s["class"]]["correct"] += 1

    acc = correct / len(samples)
    print(f"\n{'='*60}\n[result] Phase 1 task identification (FULL CHUNK L2)\n{'='*60}")
    print(f"Overall: {correct}/{len(samples)} = {acc*100:.1f}%")
    print(f"\nPer-class:")
    for c in CLASSES:
        t = per_class[c]["total"]; cc = per_class[c]["correct"]
        if t > 0: print(f"  {c:<12} {cc}/{t} = {cc/t*100:.1f}%")

    print(f"\nConfusion (true → pred):")
    print(f"  {'true \\ pred':<13}  " + "  ".join(f"{c[:6]:>7}" for c in CLASSES))
    for true_c in CLASSES:
        row = f"  {true_c:<13}  "
        for pred_c in CLASSES:
            row += f"  {confusion[true_c][pred_c]:>5}"
        print(row)

    p = acc; n = len(samples)
    std = np.sqrt(p*(1-p)/n)
    ci_low = max(0, p - 1.96*std); ci_hi = min(1, p + 1.96*std)
    print(f"\n95% CI: [{ci_low*100:.1f}%, {ci_hi*100:.1f}%]")

    print(f"\n[comparison]")
    print(f"  Base model:   52% (CI [40.7%, 63.3%], 이미 측정)")
    print(f"  Phase 1:      {acc*100:.1f}% (CI [{ci_low*100:.1f}%, {ci_hi*100:.1f}%])")
    if ci_low > 0.633:
        print(f"  → 확실한 향상! (Phase 1 CI 하한이 base CI 상한보다 높음)")
    elif ci_hi < 0.407:
        print(f"  → 확실한 하락! (확률상 매우 낮음)")
    else:
        print(f"  → CI 겹침 — 통계적 차이 X. paraphrase 효과 noise 안")

    # 시각화
    fig, ax = plt.subplots(figsize=(10, 6))
    mat = np.array([[confusion[t][p] for p in CLASSES] for t in CLASSES])
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(5), CLASSES, rotation=45)
    ax.set_yticks(range(5), CLASSES)
    ax.set_xlabel("Predicted task")
    ax.set_ylabel("True task")
    ax.set_title(f"Phase 1 (paraphrase) grounding — acc {acc*100:.0f}% (n={n})\n"
                  f"95% CI [{ci_low*100:.0f}%, {ci_hi*100:.0f}%], baseline 52%")
    for i in range(5):
        for j in range(5):
            v = mat[i, j]
            ax.text(j, i, str(v), ha="center", va="center",
                     color="white" if v > 8 else "black")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "phase1_grounding.png", dpi=110, bbox_inches="tight")
    print(f"\n[viz] saved {OUT_DIR}/phase1_grounding.png")


if __name__ == "__main__":
    main()
