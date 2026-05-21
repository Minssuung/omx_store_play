"""Action expert vision 활용 v2 — wrist 포함 + shuffled image.

전 PoC 결과: black image에서 MSE 0.017 (norm 24.2의 0.07%). 너무 작아서 두 해석 가능:
  A. vision 진짜 무시
  B. 모델이 "missing image"에 robust (검은 이미지 = "정보 없음" 처리)

이 PoC: shuffled image (같은 class의 다른 sample image) vs black 비교.
shuffled에서도 비슷한 MSE면 해석 A (vision 무시 확정).
shuffled MSE가 black보다 훨씬 크면 해석 B (vision 활용은 함, robust할 뿐).

추가: wrist_right view에 객체 보이는 sample 선택 (top+wrist 둘 다 detection 있는 sample).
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
ANNO_TOP = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet"
ANNO_WRIST = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_wrist_right.parquet"
REPO_ID = "minssuung/store_play_v1_en"
DATASET_ROOT = "/home/kyle/omx_store_play/datasets/store_play_v1_en"
POLICY_REPO = "minssuung/store_play_smolvla_en"
SAMPLES_PER_CLASS = 5
SEED = 42
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/poc_action_ablation_v2")


def load_samples_with_wrist_visible():
    """top + wrist_right 모두 detection 있는 sample만 선택 (wrist 효과 측정 위해)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    df_top = pl.read_parquet(ANNO_TOP)
    df_wrist = pl.read_parquet(ANNO_WRIST)
    print(f"[load] top {df_top.height} rows, wrist {df_wrist.height} rows")

    out = []
    rng = random.Random(SEED)
    print("[load] loading LeRobotDataset...")
    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)

    for cls in CLASSES:
        # top과 wrist 모두 같은 class detection 있는 sample
        top_has = df_top.filter(pl.col(f"conf_{cls}").is_not_null()).select(
            ["global_index", f"conf_{cls}", f"bbox_{cls}"]
        ).rename({f"conf_{cls}": "conf_top", f"bbox_{cls}": "bbox_top"})
        wrist_has = df_wrist.filter(pl.col(f"conf_{cls}").is_not_null()).select(
            ["global_index", f"conf_{cls}", f"bbox_{cls}"]
        ).rename({f"conf_{cls}": "conf_wrist", f"bbox_{cls}": "bbox_wrist"})
        joined = top_has.join(wrist_has, on="global_index", how="inner")
        # 양쪽 conf 평균 높은 순으로 정렬
        joined = joined.with_columns(
            ((pl.col("conf_top") + pl.col("conf_wrist")) / 2).alias("conf_avg")
        ).sort("conf_avg", descending=True)
        head = joined.head(50).to_dicts()
        rng.shuffle(head)
        for pick in head[:SAMPLES_PER_CLASS]:
            global_idx = pick["global_index"]
            sample = ds[global_idx]
            out.append({
                "class": cls,
                "global_idx": global_idx,
                "bbox_top": pick["bbox_top"],
                "bbox_wrist": pick["bbox_wrist"],
                "conf_top": pick["conf_top"],
                "conf_wrist": pick["conf_wrist"],
                "sample": sample,
            })
    print(f"[load] {len(out)} samples (top+wrist both visible)")
    return out


def make_modified(sample, mod):
    """sample 변형:
       mod = "black_top" / "black_wrist" / "black_all" / "shuffle_top" / "shuffle_wrist"
       shuffle은 다른 sample의 vision tensor 필요 (외부에서 주입)
    """
    new = {k: v for k, v in sample.items()}
    return new


def make_with_other_image(sample, other_sample, view):
    """sample의 특정 view를 다른 sample의 view로 교체."""
    new = {k: v for k, v in sample.items()}
    other_v = other_sample[view]
    new[view] = other_v.clone() if isinstance(other_v, torch.Tensor) else other_v
    return new


def black_view(sample, view):
    new = {k: v for k, v in sample.items()}
    if view in new and isinstance(new[view], torch.Tensor):
        new[view] = torch.zeros_like(new[view])
    return new


def predict_action(policy, preprocessor, sample):
    batch = {}
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.unsqueeze(0).cuda()
        elif isinstance(v, str):
            batch[k] = [v]
        else:
            batch[k] = v
    batch = preprocessor(batch)
    with torch.no_grad():
        policy.reset()
        action = policy.predict_action_chunk(batch)
    return action.squeeze(0).cpu()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[load] SmolVLA policy...")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    policy = SmolVLAPolicy.from_pretrained(POLICY_REPO).cuda().eval()
    preprocessor, _ = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=POLICY_REPO)

    samples = load_samples_with_wrist_visible()

    # Shuffle용 다른 sample 준비 (다른 class에서)
    rng_shuffle = random.Random(SEED + 1)

    results = []
    for i, s in enumerate(samples):
        print(f"\n[{i+1}/{len(samples)}] {s['class']} gi={s['global_idx']} "
              f"conf_top={s['conf_top']:.2f} conf_wrist={s['conf_wrist']:.2f}")
        sample = s["sample"]

        # Shuffle source: 다른 class의 sample
        other_candidates = [o for o in samples if o["class"] != s["class"]]
        other = rng_shuffle.choice(other_candidates)["sample"]

        # 변형 변형 변형
        a_normal = predict_action(policy, preprocessor, sample)

        a_black_top = predict_action(policy, preprocessor,
                                       black_view(sample, "observation.images.top"))
        a_black_wrist = predict_action(policy, preprocessor,
                                         black_view(sample, "observation.images.wrist_right"))
        a_black_wleft = predict_action(policy, preprocessor,
                                         black_view(sample, "observation.images.wrist_left"))

        # Shuffled — 다른 sample의 image 사용 (검은 X)
        a_shuf_top = predict_action(policy, preprocessor,
                                      make_with_other_image(sample, other, "observation.images.top"))
        a_shuf_wrist = predict_action(policy, preprocessor,
                                        make_with_other_image(sample, other, "observation.images.wrist_right"))
        a_shuf_wleft = predict_action(policy, preprocessor,
                                        make_with_other_image(sample, other, "observation.images.wrist_left"))

        norm_n = a_normal.norm().item()
        def mse(a): return (a_normal - a).pow(2).mean().item()
        mses = {
            "norm": norm_n,
            "black_top": mse(a_black_top),
            "black_wrist_right": mse(a_black_wrist),
            "black_wrist_left": mse(a_black_wleft),
            "shuf_top": mse(a_shuf_top),
            "shuf_wrist_right": mse(a_shuf_wrist),
            "shuf_wrist_left": mse(a_shuf_wleft),
        }
        print(f"  norm={norm_n:.2f}  black: top={mses['black_top']:.4f} "
              f"wR={mses['black_wrist_right']:.4f} wL={mses['black_wrist_left']:.4f}  "
              f"shuf: top={mses['shuf_top']:.4f} wR={mses['shuf_wrist_right']:.4f} "
              f"wL={mses['shuf_wrist_left']:.4f}")
        results.append({"class": s["class"], **mses})

    # 통계
    print("\n" + "="*70 + "\n[summary]\n" + "="*70)
    keys_to_avg = ["black_top", "black_wrist_right", "black_wrist_left",
                    "shuf_top", "shuf_wrist_right", "shuf_wrist_left"]
    avg = {k: np.mean([r[k] for r in results]) for k in keys_to_avg}
    avg_norm = np.mean([r["norm"] for r in results])
    print(f"avg action norm: {avg_norm:.3f}")
    print(f"\n{'modification':<25}  {'MSE':>10}  {'% of norm':>10}")
    for k in keys_to_avg:
        print(f"  {k:<23}  {avg[k]:>10.4f}  {avg[k]/avg_norm*100:>9.3f}%")

    # 핵심 비교: black vs shuffled
    print(f"\n[critical comparison]")
    for view in ["top", "wrist_right", "wrist_left"]:
        b = avg[f"black_{view}"]
        s_ = avg[f"shuf_{view}"]
        ratio = s_ / b if b > 0 else float('inf')
        print(f"  {view}: shuffled / black = {ratio:.2f}x")
        if ratio < 1.5:
            print(f"    → 비슷 — vision content 무시 (해석 A)")
        elif ratio > 3:
            print(f"    → shuffled가 훨씬 큼 — vision content 활용 (해석 B, model robust to missing)")
        else:
            print(f"    → 중간 — vision 일부 활용")

    # 시각화
    fig, ax = plt.subplots(figsize=(13, 7))
    views = ["top", "wrist_right", "wrist_left"]
    x = np.arange(len(views))
    w = 0.35
    blacks = [avg[f"black_{v}"] for v in views]
    shufs = [avg[f"shuf_{v}"] for v in views]
    ax.bar(x - w/2, blacks, w, label="Black image (zero out)", color="#4A90E2")
    ax.bar(x + w/2, shufs, w, label="Shuffled image (different sample)", color="#E94B6E")
    ax.set_xticks(x)
    ax.set_xticklabels(views)
    ax.set_ylabel("Action chunk MSE vs normal")
    ax.set_title("Vision usage by SmolVLA action expert (top + wrist views)\n"
                 "Black=missing, Shuffled=different content. "
                 "If shuffled >> black → vision IS used (robust to missing).",
                 fontsize=11)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (b, s_) in enumerate(zip(blacks, shufs)):
        ax.text(i - w/2, b + 0.001, f"{b:.4f}\n({b/avg_norm*100:.2f}%)",
                ha="center", fontsize=8)
        ax.text(i + w/2, s_ + 0.001, f"{s_:.4f}\n({s_/avg_norm*100:.2f}%)",
                ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ablation_black_vs_shuf.png", dpi=110, bbox_inches="tight")
    print(f"\n[viz] saved {OUT_DIR}/ablation_black_vs_shuf.png")


if __name__ == "__main__":
    main()
