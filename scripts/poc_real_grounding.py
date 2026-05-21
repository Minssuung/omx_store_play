"""진짜 grounding 측정 — 60% 숫자 자체 검증.

방법:
1. 50 sample (10 per class) — 각 sample의 task 알려져 있음
2. 같은 sample에 prompt만 5개로 바꿔 예측 → 5개 action 출력
3. 비교 metric:
   (a) Prompt sensitivity: 5 action 중 max MSE pair (clamp는 0이면 무시, 큰값이면 prompt 따라 다름)
   (b) Task accuracy: GT action에 가장 가까운 prompt가 진짜 정답 prompt인지
   (c) Vision-only baseline: prompt 자리 비우면 어떻게 되나
4. Seed 고정 (fact-checker 지적)

해석:
- Prompt sensitivity 낮음 → model ignores prompt
- Task accuracy 50%+ → prompt 따라 action 변화 (grounding 작동)
- Task accuracy ~20% (chance level 1/5) → prompt 따라 변하긴 하지만 잘못된 방향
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
    "strawberry": "give me strawberry",
    "broccoli":   "give me broccoli",
    "grape":      "give me grapes",
    "kiwi":       "give me kiwi",
    "pineapple":  "give me pineapple",
}
ANNO_TOP = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet"
REPO_ID = "minssuung/store_play_v1_en"
DATASET_ROOT = "/home/kyle/omx_store_play/datasets/store_play_v1_en"
POLICY_REPO = "minssuung/store_play_smolvla_en"
SAMPLES_PER_CLASS = 10
SEED = 42
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/poc_real_grounding")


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
                "gt_action": sample["action"],  # (chunk_size, action_dim) GT teleop
                "true_prompt": sample.get("task", PROMPTS[cls]),
            })
    return out


def predict_action(policy, preprocessor, postprocessor, sample, prompt_override=None, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    batch = {}
    for k, v in sample.items():
        if k == "task" and prompt_override is not None:
            batch[k] = [prompt_override]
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
    # 적용 postprocessor — raw action space로 변환
    if postprocessor is not None:
        action = postprocessor(action)
    return action.squeeze(0).cpu()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[load] policy...")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    policy = SmolVLAPolicy.from_pretrained(POLICY_REPO).cuda().eval()
    preproc, postproc = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=POLICY_REPO)

    print("[load] samples...")
    samples = load_samples()
    print(f"[load] {len(samples)} samples (10 per class)")

    print("\n[run] prompt × sample matrix...")
    # 결과 저장: sample × prompt → action (chunk, 14)
    all_actions = {}  # (sample_idx, prompt_cls) → action tensor
    gt_actions = {}   # sample_idx → gt action

    for i, s in enumerate(samples):
        if i % 5 == 0:
            print(f"  [{i+1}/{len(samples)}] {s['class']}")
        # GT
        gt_actions[i] = s["gt_action"]  # 이미 (chunk_size, action_dim) 텐서
        # 5개 prompt로 예측
        for prompt_cls in CLASSES:
            prompt = PROMPTS[prompt_cls]
            action = predict_action(policy, preproc, postproc, s["sample"],
                                      prompt_override=prompt, seed=SEED)
            all_actions[(i, prompt_cls)] = action

    # 분석
    # 1. Prompt sensitivity: 같은 sample의 5 prompt action 간 MSE (max-min)
    print("\n" + "="*60 + "\n[1] Prompt sensitivity\n" + "="*60)
    sensitivities = []
    for i, s in enumerate(samples):
        actions = [all_actions[(i, c)] for c in CLASSES]
        # pairwise MSE
        pair_mses = []
        for a in range(5):
            for b in range(a+1, 5):
                mse = (actions[a] - actions[b]).pow(2).mean().item()
                pair_mses.append(mse)
        max_pair = max(pair_mses)
        mean_pair = np.mean(pair_mses)
        norm = actions[0].norm().item()
        sensitivities.append({"class": s["class"], "max_pair_mse": max_pair,
                              "mean_pair_mse": mean_pair, "norm": norm})

    overall_max = np.mean([x["max_pair_mse"] for x in sensitivities])
    overall_mean = np.mean([x["mean_pair_mse"] for x in sensitivities])
    overall_norm = np.mean([x["norm"] for x in sensitivities])
    print(f"  Across-prompt MSE (max pair): {overall_max:.4f}  ({overall_max/overall_norm*100:.3f}% of norm)")
    print(f"  Across-prompt MSE (mean pair): {overall_mean:.4f}  ({overall_mean/overall_norm*100:.3f}%)")
    print(f"  → prompt에 따라 action이 얼마나 달라지나? 큰 값이면 prompt 활용")

    # 2. Task accuracy: GT에 가장 가까운 prompt가 정답인지
    print("\n" + "="*60 + "\n[2] Task accuracy — 어느 prompt가 GT에 가장 가까운가\n" + "="*60)
    correct = 0
    per_class_correct = {c: 0 for c in CLASSES}
    per_class_total = {c: 0 for c in CLASSES}
    per_class_confusion = {c: {p: 0 for p in CLASSES} for c in CLASSES}

    for i, s in enumerate(samples):
        gt = gt_actions[i]
        # GT는 (chunk_size_gt, dim_gt), predict는 (50, 14) — 길이/dim 맞춰야
        # GT의 chunk_size가 다를 수 있음. 가장 짧은 길이로 맞춤
        mses = {}
        for prompt_cls in CLASSES:
            pred = all_actions[(i, prompt_cls)]
            # GT는 (action_dim,) single step. pred는 (chunk, action_dim) — pred[0]과 비교
            n_dim = min(gt.shape[-1], pred.shape[-1])
            mse = (gt[:n_dim] - pred[0, :n_dim]).pow(2).mean().item()
            mses[prompt_cls] = mse
        best_prompt = min(mses, key=mses.get)
        true_cls = s["class"]
        per_class_total[true_cls] += 1
        per_class_confusion[true_cls][best_prompt] += 1
        if best_prompt == true_cls:
            correct += 1
            per_class_correct[true_cls] += 1

    accuracy = correct / len(samples)
    print(f"\n  Overall task accuracy: {correct}/{len(samples)} = {accuracy*100:.1f}%")
    print(f"  Random chance: 20%")
    print(f"  Per-class accuracy:")
    for c in CLASSES:
        acc = per_class_correct[c] / per_class_total[c]
        print(f"    {c:<12} {per_class_correct[c]}/{per_class_total[c]} = {acc*100:.1f}%")

    print(f"\n  Confusion matrix (true → predicted best):")
    print(f"    {'true \\ pred':<13}  " + "  ".join(f"{c[:6]:>7}" for c in CLASSES))
    for true_c in CLASSES:
        row = f"    {true_c:<13}  "
        for pred_c in CLASSES:
            row += f"  {per_class_confusion[true_c][pred_c]:>5}"
        print(row)

    # 3. GT MSE 통계 (각 prompt의 평균 GT-distance)
    print("\n" + "="*60 + "\n[3] Per-prompt mean GT MSE\n" + "="*60)
    for prompt_cls in CLASSES:
        mses_with_prompt = []
        for i in range(len(samples)):
            gt = gt_actions[i]
            pred = all_actions[(i, prompt_cls)]
            # GT는 (action_dim,) single step. pred는 (chunk, action_dim) — pred[0]과 비교
            n_dim = min(gt.shape[-1], pred.shape[-1])
            mse = (gt[:n_dim] - pred[0, :n_dim]).pow(2).mean().item()
            mses_with_prompt.append(mse)
        print(f"  prompt='{PROMPTS[prompt_cls]:<20}': MSE = {np.mean(mses_with_prompt):.4f}")

    # 시각화: confusion matrix heatmap
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    mat = np.array([[per_class_confusion[t][p] for p in CLASSES] for t in CLASSES])
    im = axes[0].imshow(mat, cmap="Blues")
    axes[0].set_xticks(range(5), CLASSES, rotation=45)
    axes[0].set_yticks(range(5), CLASSES)
    axes[0].set_xlabel("Predicted task (prompt that best matches GT action)")
    axes[0].set_ylabel("True task")
    axes[0].set_title(f"Task identification — accuracy {accuracy*100:.0f}% (chance 20%)\n"
                       "Higher diagonal = better grounding")
    for i in range(5):
        for j in range(5):
            v = mat[i, j]
            axes[0].text(j, i, str(v), ha="center", va="center",
                          color="white" if v > 5 else "black")

    # Per-prompt average MSE bar
    prompt_mses = []
    for pc in CLASSES:
        ms = []
        for i in range(len(samples)):
            gt = gt_actions[i]
            pr = all_actions[(i, pc)]
            n_d = min(gt.shape[-1], pr.shape[-1])
            ms.append((gt[:n_d] - pr[0, :n_d]).pow(2).mean().item())
        prompt_mses.append(np.mean(ms))
    axes[1].bar(CLASSES, prompt_mses, color=["#e63946","#2a9d8f","#7209b7","#90be6d","#f9c74f"])
    axes[1].set_ylabel("Mean MSE to GT action")
    axes[1].set_title("Per-prompt GT distance (averaged across all sample classes)")
    axes[1].grid(axis="y", alpha=0.3)
    for i, v in enumerate(prompt_mses):
        axes[1].text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "task_accuracy.png", dpi=110, bbox_inches="tight")
    print(f"\n[viz] saved {OUT_DIR}/task_accuracy.png")

    # 최종 평가
    print("\n" + "="*60 + "\n[interpretation]\n" + "="*60)
    if accuracy >= 0.5:
        print(f"  Task identification {accuracy*100:.0f}% — model uses prompt correctly")
    elif accuracy >= 0.3:
        print(f"  Task identification {accuracy*100:.0f}% — prompt 활용 일부, 혼동 큼")
    else:
        print(f"  Task identification {accuracy*100:.0f}% — prompt 거의 무시 (chance level 근처)")

    if overall_mean / overall_norm < 0.001:
        print(f"  Prompt sensitivity ~0.1% — model 결정에 prompt 영향 작음")


if __name__ == "__main__":
    main()
