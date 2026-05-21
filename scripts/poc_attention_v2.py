"""A1 PoC v2 — 5 클래스 × 3 sample × best-head 시각화.

v1 문제:
- head 평균을 시각화해서 best head (= L20 head 12)가 안 보임
- 단일 sample (딸기)만 테스트, 클래스 일관성 못 확인

v2 변경:
- 5 클래스 모두 (strawberry, broccoli, grape, kiwi, pineapple)
- 각 3 sample (다른 bbox 위치)
- 각 layer × head 별 score 계산 → 클래스/sample 공통 best (layer, head) 찾기
- best head만 단독 시각화 (head 평균 X)
"""

from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from PIL import Image
from scipy.ndimage import zoom
from matplotlib.patches import Rectangle
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
DATA_PARQUET = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet"
REPO_ID = "minssuung/store_play_v1_en"
DATASET_ROOT = "/home/kyle/omx_store_play/datasets/store_play_v1_en"
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/poc_attention_v2")

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
PROMPT_FMT = "give me {cls}"
PROMPT_OVERRIDES = {"grape": "give me grapes"}  # 실제 task는 "give me grapes"
SAMPLES_PER_CLASS = 3


def load_samples():
    """각 class별로 conf 높은 sample N개씩 + bbox 위치 다양하게 선택."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    df = pl.read_parquet(DATA_PARQUET)
    print(f"[load] dataset ready, loading LeRobotDataset")
    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)

    out = []  # list of dict
    for cls in CLASSES:
        sub = df.filter(pl.col(f"conf_{cls}").is_not_null())
        sub = sub.sort(f"conf_{cls}", descending=True)
        # bbox 중심 다양하게: 상위 100 중 bbox center x sort 해서 가장 왼쪽/중앙/오른쪽
        head = sub.head(100).to_dicts()
        # 중심 x계산
        for r in head:
            bb = r[f"bbox_{cls}"]
            r["_cx"] = (bb[0] + bb[2]) / 2
        head.sort(key=lambda r: r["_cx"])
        # 3개: 왼쪽, 중앙, 오른쪽
        picks = [head[5], head[len(head)//2], head[-5]]
        for pick in picks:
            global_idx = pick["global_index"]
            bbox = pick[f"bbox_{cls}"]
            sample = ds[global_idx]
            img = sample["observation.images.top"]
            arr = (img.numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            pil = Image.fromarray(arr)
            out.append({
                "class": cls,
                "global_idx": global_idx,
                "bbox": bbox,
                "conf": pick[f"conf_{cls}"],
                "pil": pil,
                "prompt": PROMPT_OVERRIDES.get(cls, PROMPT_FMT.format(cls=cls)),
            })
            print(f"  [{cls}] gi={global_idx}, bbox cx={pick['_cx']:.2f}, conf={pick[f'conf_{cls}']:.3f}")
    return out


def load_model():
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model, proc


def find_target_token_pos(tokens, target_word):
    """token 리스트에서 target_word ('strawberry' 등)에 해당하는 위치 찾기."""
    target_lower = target_word.lower()
    for i, tok in enumerate(tokens):
        tok_clean = tok.lstrip("Ġ▁ ").lower()
        # grape vs grapes: "Ġgrapes" 포함 매칭
        if tok_clean.startswith(target_lower) or target_lower.startswith(tok_clean) and len(tok_clean) >= 4:
            return i
    return None


def forward_and_extract(model, proc, pil, prompt, target_class):
    """1 sample forward → (layer, head, 8, 8) global attention map."""
    msgs = [{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = proc(text=text, images=[pil], return_tensors="pt").to(model.device)
    ids = inputs["input_ids"][0].tolist()
    tokens = proc.tokenizer.convert_ids_to_tokens(ids)
    image_token_id = model.config.image_token_id
    image_positions = [i for i, t in enumerate(ids) if t == image_token_id]
    target_pos = find_target_token_pos(tokens, target_class)
    if target_pos is None:
        print(f"  [warn] no target token for {target_class}, using last token")
        target_pos = len(tokens) - 1

    with torch.no_grad():
        out = model(**inputs, output_attentions=True, return_dict=True)
    attentions = out.attentions  # tuple len=32, each (1, 15, T, T)

    # global tile = 마지막 64
    GLOBAL = 64
    SIDE = 8
    global_pos_t = torch.tensor(image_positions[-GLOBAL:])
    n_layers = len(attentions)
    n_heads = attentions[0].shape[1]
    maps = np.zeros((n_layers, n_heads, SIDE, SIDE), dtype=np.float32)
    for li in range(n_layers):
        attn = attentions[li][0].float().cpu()  # (H, T, T)
        slice_ = attn[:, target_pos, global_pos_t]  # (H, 64)
        maps[li] = slice_.reshape(n_heads, SIDE, SIDE).numpy()
    return maps, tokens[target_pos]


def bbox_score(attn_map, bbox):
    """attention이 bbox 안에 있는 비율 (0-1). baseline = bbox area frac."""
    H, W = attn_map.shape
    x1, y1, x2, y2 = bbox
    mask = np.zeros_like(attn_map)
    mask[int(y1*H):int(y2*H), int(x1*W):int(x2*W)] = 1.0
    total = attn_map.sum() + 1e-12
    return (attn_map * mask).sum() / total, mask.mean()


def overlay_attention(ax, pil, bbox, attn_8x8, title):
    """8×8 attention을 image 위에 overlay."""
    W, H = pil.size
    img_arr = np.array(pil)
    heat = (attn_8x8 - attn_8x8.min()) / (attn_8x8.max() - attn_8x8.min() + 1e-12)
    heat_up = zoom(heat, (H/8, W/8), order=1)
    ax.imshow(img_arr)
    ax.imshow(heat_up, cmap="jet", alpha=0.5)
    x1, y1, x2, y2 = bbox
    ax.add_patch(Rectangle((x1*W, y1*H), (x2-x1)*W, (y2-y1)*H,
                            fill=False, edgecolor="lime", lw=2))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[load] gathering samples...")
    samples = load_samples()
    print(f"[load] total {len(samples)} samples ({len(CLASSES)} classes × {SAMPLES_PER_CLASS})")

    print("\n[load] loading SmolVLM2 once...")
    model, proc = load_model()
    print(f"[load] model on {model.device}")

    # 각 sample에 대해 (32, 15, 8, 8) maps + score (32, 15)
    print("\n[run] running forward for each sample...")
    all_maps = {}  # (cls, idx) → (maps, score_grid)
    all_scores = []  # for global ranking — list of (cls, idx, score_grid, bbox, pil, target_token)

    for s in samples:
        print(f"  [{s['class']}] gi={s['global_idx']} prompt={s['prompt']!r}")
        maps, target_token = forward_and_extract(model, proc, s["pil"], s["prompt"], s["class"])
        # 8×8 attn은 normalized? 아니, row softmax (T축) 된 거. bbox score 계산
        n_layers, n_heads = maps.shape[:2]
        score_grid = np.zeros((n_layers, n_heads))
        baseline = None
        for li in range(n_layers):
            for hi in range(n_heads):
                sc, bl = bbox_score(maps[li, hi], s["bbox"])
                score_grid[li, hi] = sc
                baseline = bl
        s["target_token"] = target_token
        s["baseline"] = baseline
        all_maps[(s["class"], s["global_idx"])] = maps
        all_scores.append((s, score_grid))

    # 클래스/sample 공통 ranking — 평균 score 가장 높은 (layer, head)
    avg_score = np.mean([sg for _, sg in all_scores], axis=0)  # (32, 15)
    print(f"\n[rank] mean score across {len(all_scores)} samples")
    print(f"[rank] baseline (random uniform avg): {np.mean([s['baseline'] for s in samples]):.3f}")
    flat = [(avg_score[li, hi], li, hi) for li in range(32) for hi in range(15)]
    flat.sort(reverse=True)
    print(f"[rank] TOP 10 (layer, head) by mean score:")
    for sc, li, hi in flat[:10]:
        per_sample = [sg[li, hi] for _, sg in all_scores]
        std = np.std(per_sample)
        print(f"  L{li:02d} H{hi:02d}  mean={sc:.3f}  std={std:.3f}  "
              f"min={min(per_sample):.3f} max={max(per_sample):.3f}")

    # 최고 (layer, head) 의 grid 시각화 — 5 class × 3 sample
    best_sc, best_li, best_hi = flat[0]
    print(f"\n[viz] best (L{best_li}, H{best_hi}) — score {best_sc:.3f}")

    # 1) Top-5 (layer, head) combos 시각화 (5 class × 3 sample 평균)
    fig, axes = plt.subplots(5, 3, figsize=(15, 25))
    for row_idx, (sc, li, hi) in enumerate(flat[:5]):
        # 각 클래스 first sample 시각화
        first_per_class = {}
        for s, sg in all_scores:
            if s["class"] not in first_per_class:
                first_per_class[s["class"]] = (s, sg)
        # 5 class, but axes는 5×3. layer 5개 보여주려면 5 row × 3 col 다른 sample
        # → 단순화: 각 row = (layer, head) 하나, 3 col = first 3 sample
        if row_idx < 5:
            for col_idx in range(3):
                s_obj, _ = all_scores[col_idx * SAMPLES_PER_CLASS]  # first sample of class col_idx
                # use class index col_idx → strawberry/broccoli/grape
                cls_idx = col_idx
                if cls_idx >= len(CLASSES): continue
                target_class = CLASSES[cls_idx]
                # find sample
                s_pick = next(s for s in samples if s["class"] == target_class and s == samples[cls_idx * SAMPLES_PER_CLASS])
                maps = all_maps[(s_pick["class"], s_pick["global_idx"])]
                attn = maps[li, hi]
                ax = axes[row_idx][col_idx]
                overlay_attention(ax, s_pick["pil"], s_pick["bbox"], attn,
                                  f"L{li}H{hi} {target_class}\n"
                                  f"score={all_scores[cls_idx*SAMPLES_PER_CLASS][1][li,hi]:.3f}")

    fig.suptitle(f"Top-5 (layer, head) — first sample of each class\nlime=bbox", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "top5_layers_per_class.png", dpi=85, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] saved top5_layers_per_class.png")

    # 2) Best (layer, head) only — 5 class × 3 sample 전체
    fig, axes = plt.subplots(len(CLASSES), SAMPLES_PER_CLASS, figsize=(SAMPLES_PER_CLASS*5, len(CLASSES)*4))
    for ci, cls in enumerate(CLASSES):
        for si in range(SAMPLES_PER_CLASS):
            idx = ci * SAMPLES_PER_CLASS + si
            s = samples[idx]
            sg = all_scores[idx][1]
            maps = all_maps[(s["class"], s["global_idx"])]
            attn = maps[best_li, best_hi]
            ax = axes[ci][si] if len(CLASSES) > 1 else axes[si]
            sc = sg[best_li, best_hi]
            overlay_attention(ax, s["pil"], s["bbox"], attn,
                              f"{cls} #{si} score={sc:.3f} (base={s['baseline']:.3f})")
    fig.suptitle(f"BEST (L{best_li}, H{best_hi}) — mean score {best_sc:.3f}\n"
                 f"5 class × 3 sample, lime=bbox", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "best_layer_head_all_samples.png", dpi=85, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] saved best_layer_head_all_samples.png")

    # 3) JSON summary
    summary = {
        "samples": [{"class": s["class"], "global_idx": s["global_idx"],
                      "bbox": s["bbox"], "prompt": s["prompt"],
                      "target_token": s["target_token"], "baseline": s["baseline"]}
                     for s in samples],
        "baseline_mean": float(np.mean([s["baseline"] for s in samples])),
        "top_10_layer_head": [
            {"layer": li, "head": hi, "mean_score": float(sc),
             "per_sample_scores": [float(all_scores[i][1][li, hi]) for i in range(len(all_scores))]}
            for sc, li, hi in flat[:10]
        ],
    }
    (OUT_DIR / "_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] summary → {OUT_DIR / '_summary.json'}")
    print(f"[done] PNG → {OUT_DIR}")


if __name__ == "__main__":
    main()
