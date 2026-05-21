"""View별 grounding 기여도 — task identification accuracy의 view ablation.

방법:
1. 50 sample (10 per class)
2. 각 view 조합으로 task identification 측정:
   - all views (정상): baseline
   - black top
   - black wrist_right
   - black wrist_left
   - black both wrists
   - top only (other view black)
   - wrist_right only
3. 가장 큰 accuracy drop이 발생한 view = 가장 중요한 view

seed 고정으로 noise floor 제거.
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
ANNO_TOP = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet"
REPO_ID = "minssuung/store_play_v1_en"
DATASET_ROOT = "/home/kyle/omx_store_play/datasets/store_play_v1_en"
POLICY_REPO = "minssuung/store_play_smolvla_en"
SAMPLES_PER_CLASS = 6
SEED = 42
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/poc_grounding_per_view")

VIEWS = ["observation.images.top",
         "observation.images.wrist_right",
         "observation.images.wrist_left"]

CONFIGS = {
    "all_views":         set(),  # nothing blacked
    "black_top":         {"observation.images.top"},
    "black_wrist_right": {"observation.images.wrist_right"},
    "black_wrist_left":  {"observation.images.wrist_left"},
    "black_both_wrists": {"observation.images.wrist_right", "observation.images.wrist_left"},
    "top_only":          {"observation.images.wrist_right", "observation.images.wrist_left"},
    "wrist_right_only":  {"observation.images.top", "observation.images.wrist_left"},
    "all_black":         set(VIEWS),
}


def load_samples():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    df = pl.read_parquet(ANNO_TOP)
    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
    rng = random.Random(SEED)
    out = []
    for cls in CLASSES:
        sub = df.filter(pl.col(f"conf_{cls}").is_not_null()).sort(f"conf_{cls}", descending=True)
        head = sub.head(100).to_dicts()
        rng.shuffle(head)
        for pick in head[:SAMPLES_PER_CLASS]:
            sample = ds[pick["global_index"]]
            out.append({
                "class": cls,
                "global_idx": pick["global_index"],
                "sample": sample,
                "gt_action": sample["action"],
            })
    return out


def predict_with_blackout(policy, preprocessor, postprocessor, sample, prompt, blackout_views, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    batch = {}
    for k, v in sample.items():
        if k == "task":
            batch[k] = [prompt]
        elif isinstance(v, torch.Tensor):
            tv = v.unsqueeze(0).cuda()
            # Black-out specific views
            if k in blackout_views:
                tv = torch.zeros_like(tv)
            batch[k] = tv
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


def task_accuracy(policy, preprocessor, postprocessor, samples, blackout_views):
    """주어진 view config로 task accuracy 측정."""
    correct = 0
    per_class = {c: {"correct": 0, "total": 0} for c in CLASSES}
    for s in samples:
        gt = s["gt_action"]
        mses = {}
        for prompt_cls in CLASSES:
            pred = predict_with_blackout(policy, preprocessor, postprocessor,
                                           s["sample"], PROMPTS[prompt_cls],
                                           blackout_views, seed=SEED)
            n_d = min(gt.shape[-1], pred.shape[-1])
            mse = (gt[:n_d] - pred[0, :n_d]).pow(2).mean().item()
            mses[prompt_cls] = mse
        best = min(mses, key=mses.get)
        per_class[s["class"]]["total"] += 1
        if best == s["class"]:
            correct += 1
            per_class[s["class"]]["correct"] += 1
    return correct / len(samples), per_class


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[load] policy...")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    policy = SmolVLAPolicy.from_pretrained(POLICY_REPO).cuda().eval()
    preproc, postproc = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=POLICY_REPO)

    print("[load] samples...")
    samples = load_samples()
    print(f"[load] {len(samples)} samples")

    results = {}
    for cfg_name, blackout in CONFIGS.items():
        print(f"\n[run] {cfg_name} (black: {blackout if blackout else 'none'})")
        acc, per_class = task_accuracy(policy, preproc, postproc, samples, blackout)
        results[cfg_name] = {"accuracy": acc, "per_class": per_class}
        print(f"  Accuracy: {acc*100:.1f}%")
        for c in CLASSES:
            t = per_class[c]["total"]
            cc = per_class[c]["correct"]
            print(f"    {c:<12} {cc}/{t} = {cc/t*100:.0f}%")

    # 결과 정리
    print("\n" + "="*60 + "\n[summary]\n" + "="*60)
    print(f"{'config':<22}  {'accuracy':>10}  {'Δ vs all':>10}")
    base_acc = results["all_views"]["accuracy"]
    for cfg_name in CONFIGS:
        acc = results[cfg_name]["accuracy"]
        delta = acc - base_acc
        print(f"  {cfg_name:<22}  {acc*100:>9.1f}%  {delta*100:>+9.1f}%")

    # View 중요도 — 각 view 가렸을 때 drop 측정
    print("\n[view importance — single view ablation]")
    for view_name, key in [("top", "black_top"),
                              ("wrist_right", "black_wrist_right"),
                              ("wrist_left", "black_wrist_left")]:
        drop = base_acc - results[key]["accuracy"]
        print(f"  {view_name:<15} accuracy drop: {drop*100:+.1f}%")

    print("\n[view sufficiency — single view only]")
    for view_name, key in [("top only", "top_only"),
                              ("wrist_right only", "wrist_right_only")]:
        acc = results[key]["accuracy"]
        ratio = acc / base_acc
        print(f"  {view_name:<20}: {acc*100:.1f}% (of baseline {base_acc*100:.0f}% = {ratio*100:.0f}%)")

    # 시각화 — bar chart
    fig, ax = plt.subplots(figsize=(13, 6))
    cfgs = list(CONFIGS.keys())
    accs = [results[c]["accuracy"] * 100 for c in cfgs]
    colors = ["#2a9d8f"] + ["#4A90E2"] * 4 + ["#F5A623"] * 2 + ["#E94B6E"]
    bars = ax.bar(cfgs, accs, color=colors)
    ax.axhline(20, color="gray", linestyle=":", label="Chance (20%)")
    ax.axhline(base_acc * 100, color="black", linestyle="--",
                label=f"Baseline all-views ({base_acc*100:.0f}%)")
    ax.set_ylabel("Task identification accuracy (%)")
    ax.set_title("View ablation — which view matters for grounding?")
    ax.legend()
    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels(cfgs, rotation=30, ha="right")
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1, f"{v:.0f}%",
                 ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "view_ablation.png", dpi=110, bbox_inches="tight")
    print(f"\n[viz] saved {OUT_DIR}/view_ablation.png")


if __name__ == "__main__":
    main()
