"""A1 PoC 가설 검증 — pretrained vs fine-tuned SmolVLA의 VLM attention 비교.

가설: D1을 하면 A1 더 잘됨. 검증 단축 버전:
fine-tuned (action 학습된) SmolVLA의 VLM이 pretrained보다 더 grounded면,
D1 (직접 detection 학습)은 더 큰 효과 기대 — 결정적 evidence.

방법:
1. 같은 sample × 같은 prompt × 같은 (layer, head)로
2. (a) pretrained SmolVLM2 vs (b) fine-tuned SmolVLA의 VLM 부분 비교
3. fine-tuned > pretrained 면 fine-tuning이 attention 개선 → D1은 더 강한 신호.

결과 출력:
  - 같은 (L14 H07) 등 best candidate에 대해 pretrained vs fine-tuned score 비교
  - 모든 (layer, head) 평균 score 비교 (전체적으로 fine-tune이 더 grounded?)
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
import safetensors.torch as st
import torch
from PIL import Image
from scipy.ndimage import zoom
from matplotlib.patches import Rectangle
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SMOLVLA_CKPT_DIR = Path("/home/kyle/.cache/huggingface/hub/models--minssuung--store_play_smolvla_en")
DATA_PARQUET = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet"
REPO_ID = "minssuung/store_play_v1_en"
DATASET_ROOT = "/home/kyle/omx_store_play/datasets/store_play_v1_en"
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/poc_attention_compare")

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
PROMPT_OVERRIDES = {"grape": "give me grapes"}
SAMPLES_PER_CLASS = 3


def find_ckpt():
    snap_dir = next((SMOLVLA_CKPT_DIR / "snapshots").iterdir())
    return snap_dir / "model.safetensors"


def load_finetuned_vlm():
    """Fine-tuned VLM 가중치만 추출해서 vanilla SmolVLM2에 로드."""
    print(f"[finetuned] loading vanilla SmolVLM2 structure...")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    ckpt_path = find_ckpt()
    print(f"[finetuned] loading SmolVLA ckpt: {ckpt_path}")
    weights = st.load_file(str(ckpt_path))
    prefix = "model.vlm_with_expert.vlm."
    vlm_weights = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    print(f"[finetuned] {len(vlm_weights)} VLM weights")

    # Load into model
    missing, unexpected = model.load_state_dict(vlm_weights, strict=False)
    print(f"[finetuned] missing keys: {len(missing)}, unexpected: {len(unexpected)}")
    if len(unexpected) > 0:
        print(f"  first unexpected: {unexpected[:3]}")
    if len(missing) > 0:
        # missing should be empty if all VLM weights match
        non_lora_missing = [k for k in missing if 'lora' not in k.lower()]
        print(f"  non-lora missing ({len(non_lora_missing)}): {non_lora_missing[:5]}")

    model.eval().cuda()
    return model


def load_pretrained_vlm():
    print(f"[pretrained] loading vanilla SmolVLM2...")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    model.eval().cuda()
    return model


def load_samples():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    df = pl.read_parquet(DATA_PARQUET)
    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
    out = []
    for cls in CLASSES:
        sub = df.filter(pl.col(f"conf_{cls}").is_not_null()).sort(f"conf_{cls}", descending=True)
        head = sub.head(100).to_dicts()
        for r in head:
            bb = r[f"bbox_{cls}"]
            r["_cx"] = (bb[0] + bb[2]) / 2
        head.sort(key=lambda r: r["_cx"])
        picks = [head[5], head[len(head)//2], head[-5]]
        for pick in picks:
            global_idx = pick["global_index"]
            sample = ds[global_idx]
            img = sample["observation.images.top"]
            arr = (img.numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            out.append({
                "class": cls, "global_idx": global_idx,
                "bbox": pick[f"bbox_{cls}"], "pil": Image.fromarray(arr),
                "prompt": PROMPT_OVERRIDES.get(cls, f"give me {cls}"),
            })
    return out


def forward_extract(model, proc, pil, prompt, target_class):
    msgs = [{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = proc(text=text, images=[pil], return_tensors="pt").to(model.device)
    ids = inputs["input_ids"][0].tolist()
    tokens = proc.tokenizer.convert_ids_to_tokens(ids)
    image_token_id = model.config.image_token_id
    image_positions = [i for i, t in enumerate(ids) if t == image_token_id]
    # target token
    target_lower = target_class.lower()
    target_pos = None
    for i, tok in enumerate(tokens):
        tok_clean = tok.lstrip("Ġ▁ ").lower()
        if tok_clean.startswith(target_lower) or (target_lower.startswith(tok_clean) and len(tok_clean) >= 4):
            target_pos = i
            break
    if target_pos is None:
        target_pos = len(tokens) - 1

    with torch.no_grad():
        out = model(**inputs, output_attentions=True, return_dict=True)
    attentions = out.attentions
    GLOBAL = 64
    SIDE = 8
    global_pos_t = torch.tensor(image_positions[-GLOBAL:])
    n_layers = len(attentions)
    n_heads = attentions[0].shape[1]
    maps = np.zeros((n_layers, n_heads, SIDE, SIDE), dtype=np.float32)
    for li in range(n_layers):
        attn = attentions[li][0].float().cpu()
        slice_ = attn[:, target_pos, global_pos_t]
        maps[li] = slice_.reshape(n_heads, SIDE, SIDE).numpy()
    return maps


def bbox_score(attn_map, bbox):
    H, W = attn_map.shape
    x1, y1, x2, y2 = bbox
    mask = np.zeros_like(attn_map)
    mask[int(y1*H):int(y2*H), int(x1*W):int(x2*W)] = 1.0
    total = attn_map.sum() + 1e-12
    return (attn_map * mask).sum() / total, mask.mean()


def compute_score_grid(maps, bbox):
    n_l, n_h = maps.shape[:2]
    sg = np.zeros((n_l, n_h))
    bl = 0
    for li in range(n_l):
        for hi in range(n_h):
            sc, bl = bbox_score(maps[li, hi], bbox)
            sg[li, hi] = sc
    return sg, bl


def overlay_attention(ax, pil, bbox, attn_8x8, title):
    W, H = pil.size
    img_arr = np.array(pil)
    heat = (attn_8x8 - attn_8x8.min()) / (attn_8x8.max() - attn_8x8.min() + 1e-12)
    heat_up = zoom(heat, (H/8, W/8), order=1)
    ax.imshow(img_arr)
    ax.imshow(heat_up, cmap="jet", alpha=0.5)
    x1, y1, x2, y2 = bbox
    ax.add_patch(Rectangle((x1*W, y1*H), (x2-x1)*W, (y2-y1)*H,
                            fill=False, edgecolor="lime", lw=2))
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[load] gathering samples...")
    samples = load_samples()
    print(f"[load] {len(samples)} samples")

    proc = AutoProcessor.from_pretrained(MODEL_ID)

    print("\n" + "="*60 + "\n[A] PRETRAINED SmolVLM2\n" + "="*60)
    model_pre = load_pretrained_vlm()
    scores_pre = []
    maps_pre = []
    for s in samples:
        maps = forward_extract(model_pre, proc, s["pil"], s["prompt"], s["class"])
        sg, bl = compute_score_grid(maps, s["bbox"])
        scores_pre.append(sg); maps_pre.append(maps); s["baseline"] = bl
        print(f"  {s['class']} gi={s['global_idx']}: best={sg.max():.3f}, mean={sg.mean():.3f}, baseline={bl:.3f}")
    del model_pre; torch.cuda.empty_cache()

    print("\n" + "="*60 + "\n[B] FINE-TUNED SmolVLA's VLM\n" + "="*60)
    model_ft = load_finetuned_vlm()
    scores_ft = []
    maps_ft = []
    for s in samples:
        maps = forward_extract(model_ft, proc, s["pil"], s["prompt"], s["class"])
        sg, bl = compute_score_grid(maps, s["bbox"])
        scores_ft.append(sg); maps_ft.append(maps)
        print(f"  {s['class']} gi={s['global_idx']}: best={sg.max():.3f}, mean={sg.mean():.3f}, baseline={bl:.3f}")
    del model_ft; torch.cuda.empty_cache()

    # 분석
    avg_pre = np.mean(scores_pre, axis=0)  # (32, 15)
    avg_ft = np.mean(scores_ft, axis=0)
    delta = avg_ft - avg_pre

    baseline_mean = np.mean([s["baseline"] for s in samples])

    print("\n" + "="*60 + "\n[compare] 가설 검증\n" + "="*60)
    print(f"baseline (uniform): {baseline_mean:.3f}")
    print(f"\n--- pretrained: top 5 (layer, head) ---")
    flat_pre = sorted([(avg_pre[li,hi], li, hi) for li in range(32) for hi in range(15)], reverse=True)
    for sc, li, hi in flat_pre[:5]:
        print(f"  L{li:02d} H{hi:02d}  pretrained mean={sc:.3f}")
    print(f"\n--- fine-tuned: top 5 (layer, head) ---")
    flat_ft = sorted([(avg_ft[li,hi], li, hi) for li in range(32) for hi in range(15)], reverse=True)
    for sc, li, hi in flat_ft[:5]:
        print(f"  L{li:02d} H{hi:02d}  fine-tuned mean={sc:.3f}")
    print(f"\n--- delta (fine-tuned - pretrained) ---")
    print(f"  Best pretrained head ({flat_pre[0][1]},{flat_pre[0][2]}): "
          f"{avg_pre[flat_pre[0][1], flat_pre[0][2]]:.3f} → "
          f"{avg_ft[flat_pre[0][1], flat_pre[0][2]]:.3f}  "
          f"(Δ={avg_ft[flat_pre[0][1], flat_pre[0][2]] - avg_pre[flat_pre[0][1], flat_pre[0][2]]:+.3f})")
    print(f"  Best fine-tuned head ({flat_ft[0][1]},{flat_ft[0][2]}): "
          f"pretrained {avg_pre[flat_ft[0][1], flat_ft[0][2]]:.3f} → "
          f"finetuned {avg_ft[flat_ft[0][1], flat_ft[0][2]]:.3f}  "
          f"(Δ={avg_ft[flat_ft[0][1], flat_ft[0][2]] - avg_pre[flat_ft[0][1], flat_ft[0][2]]:+.3f})")
    print(f"\nMean across all (layer, head):  pretrained {avg_pre.mean():.3f}  vs  fine-tuned {avg_ft.mean():.3f}")
    print(f"Max across all:                  pretrained {avg_pre.max():.3f}  vs  fine-tuned {avg_ft.max():.3f}")
    n_better = (delta > 0).sum()
    print(f"\n{n_better}/{32*15} = {n_better/480*100:.1f}% (layer, head) pairs improved by fine-tuning")
    print(f"Mean delta:  {delta.mean():+.4f}")
    print(f"Max positive delta: {delta.max():+.3f} at L{delta.argmax()//15} H{delta.argmax()%15}")
    print(f"Max negative delta: {delta.min():+.3f} at L{delta.argmin()//15} H{delta.argmin()%15}")

    # 시각화: best ft (L, H)에서 pretrained vs fine-tuned 5 sample 비교
    best_ft_li, best_ft_hi = flat_ft[0][1], flat_ft[0][2]
    fig, axes = plt.subplots(5, 6, figsize=(24, 20))  # 5 class × (3 pre + 3 ft) panels
    for ci, cls in enumerate(CLASSES):
        for si in range(SAMPLES_PER_CLASS):
            idx = ci * SAMPLES_PER_CLASS + si
            s = samples[idx]
            ax_pre = axes[ci][si]
            ax_ft = axes[ci][si + 3]
            overlay_attention(ax_pre, s["pil"], s["bbox"], maps_pre[idx][best_ft_li, best_ft_hi],
                              f"PRE {cls}#{si} {scores_pre[idx][best_ft_li, best_ft_hi]:.3f}")
            overlay_attention(ax_ft, s["pil"], s["bbox"], maps_ft[idx][best_ft_li, best_ft_hi],
                              f"FT  {cls}#{si} {scores_ft[idx][best_ft_li, best_ft_hi]:.3f}")
    fig.suptitle(f"PRETRAINED vs FINE-TUNED at L{best_ft_li} H{best_ft_hi} (best fine-tuned)\n"
                 f"Left 3 = pretrained, Right 3 = fine-tuned. lime=bbox", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pre_vs_ft_best_head.png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[viz] saved {OUT_DIR}/pre_vs_ft_best_head.png")

    # save JSON
    def f(x): return float(x)
    summary = {
        "baseline": f(baseline_mean),
        "pretrained_top5": [{"L": int(li), "H": int(hi), "score": f(sc)} for sc, li, hi in flat_pre[:5]],
        "finetuned_top5": [{"L": int(li), "H": int(hi), "score": f(sc)} for sc, li, hi in flat_ft[:5]],
        "delta_mean": f(delta.mean()),
        "n_heads_improved": int((delta > 0).sum()),
        "n_heads_total": 32 * 15,
        "delta_at_pretrained_best": f(delta[flat_pre[0][1], flat_pre[0][2]]),
        "delta_at_finetuned_best": f(delta[flat_ft[0][1], flat_ft[0][2]]),
    }
    (OUT_DIR / "_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] summary → {OUT_DIR / '_summary.json'}")


if __name__ == "__main__":
    main()
