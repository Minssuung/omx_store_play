"""A1 (bbox aux loss) PoC — SmolVLM2 self-attention에서 text→vision attention 추출.

목표:
1. 우리 데이터 1 sample (딸기 visible) 로드
2. SmolVLM2에 image + "strawberry" prompt 넣어서 forward (output_attentions=True)
3. 32개 text_model layer 각각에서:
   - "strawberry" text token이 vision patch에 주는 attention 추출
   - 1D vision token → 2D patch grid (32×32) reshape
   - Original image에 overlay
4. 어느 layer / head가 가장 "딸기 영역"에 집중하는지 시각화
5. 그 layer/head 번호를 학습 머신 핸드오프에 명시 가능

산출물:
  - docs/figures/poc_attention/layer_NN.png — head 평균 attention heatmap
  - docs/figures/poc_attention/best_per_layer.png — 각 layer의 best 종합
  - docs/figures/poc_attention/_summary.json — 결과 metric (IoU-like score)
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
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
DATA_PARQUET = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet"
REPO_ID = "minssuung/store_play_v1_en"
DATASET_ROOT = "/home/kyle/omx_store_play/datasets/store_play_v1_en"
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/poc_attention")
TARGET_CLASS = "strawberry"
TARGET_TEXT = "strawberry"  # 단일 토큰화 가능성 ↑

# 결정: 우리 task는 "give me strawberry" 같은 형식. 학습 phase에서는 이걸 그대로 입력.
# PoC에서도 같은 형식 시험 + 단순 "strawberry"만 시험 비교.
PROMPTS_TO_TEST = [
    "give me strawberry",
    "strawberry",
]


def load_sample_with_strawberry():
    """auto_annotations에서 strawberry bbox 가장 크고 confidence 높은 sample 찾기."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    print("[load] reading parquet...")
    df = pl.read_parquet(DATA_PARQUET)
    # strawberry bbox 있는 sample만, conf 높은 순
    df_s = df.filter(pl.col("conf_strawberry").is_not_null()).sort("conf_strawberry", descending=True)
    print(f"[load] {df_s.height} samples with strawberry detected")
    top_row = df_s.row(0, named=True)
    global_idx = top_row["global_index"]
    bbox = top_row["bbox_strawberry"]  # [x1, y1, x2, y2] normalized
    print(f"[load] picked global_idx={global_idx}, bbox={bbox}, conf={top_row['conf_strawberry']:.3f}")

    print("[load] loading dataset...")
    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
    sample = ds[global_idx]
    img_tensor = sample["observation.images.top"]  # (3, H, W) float [0,1]
    arr = (img_tensor.numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(arr)
    print(f"[load] image size: {pil.size}, bbox in pixels: "
          f"({bbox[0]*pil.width:.0f}, {bbox[1]*pil.height:.0f}) - "
          f"({bbox[2]*pil.width:.0f}, {bbox[3]*pil.height:.0f})")
    return pil, bbox, global_idx


def run_model(pil_img, prompt):
    """SmolVLM2 forward with output_attentions."""
    print(f"\n[model] loading {MODEL_ID}")
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="eager",  # output_attentions 필요
    )
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    device = next(model.parameters()).device
    print(f"[model] device={device}")

    # 채팅 메시지 형식 — SmolVLM2 권장 형식
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = proc.apply_chat_template(messages, add_generation_prompt=True)
    print(f"[model] prompt template:\n  {text!r}")
    inputs = proc(text=text, images=[pil_img], return_tensors="pt").to(device)
    print(f"[model] input_ids shape: {inputs['input_ids'].shape}")

    # input_ids → tokens, image token 위치 찾기
    ids = inputs["input_ids"][0].tolist()
    tokens = proc.tokenizer.convert_ids_to_tokens(ids)
    image_token_id = model.config.image_token_id
    image_positions = [i for i, t in enumerate(ids) if t == image_token_id]
    print(f"[model] {len(image_positions)} image tokens at positions "
          f"[{image_positions[0]}..{image_positions[-1]}]")
    # 인접 image token 간격 분석 (grid 구조 추정)
    diffs = [image_positions[i+1] - image_positions[i] for i in range(len(image_positions)-1)]
    unique_diffs = sorted(set(diffs))
    print(f"[model] image_position diffs unique values: {unique_diffs[:5]}")
    gap_positions = [i for i in range(len(diffs)) if diffs[i] > 1]
    print(f"[model] {len(gap_positions)} gaps (likely row breaks)")
    if gap_positions:
        # 첫 gap까지의 image token 수 = row 길이
        row_len = gap_positions[0] + 1
        n_rows = len(image_positions) // row_len
        print(f"[model] estimated grid: {n_rows} rows × {row_len} cols")
    # target text 토큰 찾기 — "strawberry" 가 들어간 첫 토큰
    target_positions = []
    target_lower = TARGET_TEXT.lower()
    for i, tok in enumerate(tokens):
        tok_clean = tok.lstrip("Ġ▁ ").lower()  # remove sentencepiece prefix
        if target_lower in tok_clean or tok_clean in target_lower:
            target_positions.append((i, tok))
    print(f"[model] target token candidates ({TARGET_TEXT!r}):")
    for i, tok in target_positions[:10]:
        print(f"    pos {i}: {tok!r}")
    if not target_positions:
        # fallback — just look at last few tokens (assume target is at end of prompt)
        print("[model] no direct match, using last 3 non-special tokens as target")
        target_positions = [(i, tokens[i]) for i in range(len(tokens) - 5, len(tokens))]

    target_pos = target_positions[0][0]  # use first match
    print(f"[model] using target position: {target_pos} ({tokens[target_pos]!r})")

    print("[model] forward with output_attentions=True...")
    with torch.no_grad():
        out = model(**inputs, output_attentions=True, return_dict=True)
    attentions = out.attentions  # tuple of (B, H, T, T)
    print(f"[model] got {len(attentions)} layers, shape per layer: {attentions[0].shape}")
    return attentions, image_positions, target_pos, tokens


def compute_attention_maps(attentions, image_positions, target_pos):
    """SmolVLM2는 13 tile × 64 token (image_seq_len=64). 마지막 64 = global thumbnail.
    Global을 8×8 grid로 사용 (전체 이미지 커버).

    Returns:
        per_layer: list of np.ndarray, each (H_head, 8, 8)
        side: 8
        per_layer_tile_sum: list of np.ndarray, each (H_head, 13) — tile별 total attention
    """
    n_layers = len(attentions)
    n_img = len(image_positions)
    print(f"\n[attn] {n_layers} layers, {n_img} image tokens (= 13 tile × 64 = global + 12 sub)")
    # global = 마지막 64 (Idefics3 convention)
    GLOBAL_TILE_SIZE = 64
    SIDE = 8
    N_TILES = n_img // GLOBAL_TILE_SIZE  # 13
    print(f"[attn] using last {GLOBAL_TILE_SIZE} positions as global thumbnail (8×8)")

    img_pos_t = torch.tensor(image_positions)
    global_pos = img_pos_t[-GLOBAL_TILE_SIZE:]  # last 64

    per_layer = []
    per_layer_tile_sum = []
    for li in range(n_layers):
        attn = attentions[li][0].float().cpu()  # (H, T, T)
        # global tile만 (8×8)
        global_slice = attn[:, target_pos, global_pos]  # (H, 64)
        global_slice = global_slice.reshape(global_slice.shape[0], SIDE, SIDE).numpy()
        per_layer.append(global_slice)
        # tile별 합 (어느 tile에 집중하는지)
        all_img = attn[:, target_pos, img_pos_t]  # (H, n_img)
        tile_sum = all_img.reshape(all_img.shape[0], N_TILES, GLOBAL_TILE_SIZE).sum(dim=-1).numpy()
        per_layer_tile_sum.append(tile_sum)
    return per_layer, SIDE, per_layer_tile_sum


def bbox_iou_score(attn_map, bbox):
    """attention의 mass가 bbox 영역에 얼마나 집중되어 있는지 score (0-1).

    Score = sum(attn inside bbox) / sum(attn total).
    1에 가까우면 완벽 grounded.
    """
    H, W = attn_map.shape
    x1, y1, x2, y2 = bbox
    mask = np.zeros_like(attn_map)
    mask[int(y1*H):int(y2*H), int(x1*W):int(x2*W)] = 1.0
    bbox_area_frac = mask.mean()  # bbox가 이미지에서 차지하는 비율 (baseline)
    attn_in_bbox = (attn_map * mask).sum()
    total = attn_map.sum() + 1e-12
    return attn_in_bbox / total, bbox_area_frac


def visualize(pil_img, bbox, per_layer, side, out_dir, prompt):
    """layer별 head-averaged attention 시각화 + per-layer best head."""
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = pil_img.size
    img_arr = np.array(pil_img)

    # 각 layer 결과 score
    summary = {"prompt": prompt, "layers": []}
    n_layers = len(per_layer)

    # Layer마다: head 평균 + best head
    fig, axes = plt.subplots(8, 4, figsize=(20, 36))
    axes = axes.flatten()
    for li in range(n_layers):
        attn = per_layer[li]  # (H_head, side, side)
        head_avg = attn.mean(axis=0)
        head_max = attn.max(axis=0)
        # normalize 0-1 for visualization
        head_avg_n = (head_avg - head_avg.min()) / (head_avg.max() - head_avg.min() + 1e-12)

        score_avg, baseline = bbox_iou_score(head_avg, bbox)
        # best head per layer
        head_scores = [bbox_iou_score(attn[h], bbox)[0] for h in range(attn.shape[0])]
        best_head = int(np.argmax(head_scores))
        best_score = head_scores[best_head]

        summary["layers"].append({
            "layer": li,
            "score_head_avg": float(score_avg),
            "score_best_head": float(best_score),
            "best_head_idx": best_head,
            "bbox_area_frac": float(baseline),
        })

        ax = axes[li]
        # upscale heatmap to image size
        from scipy.ndimage import zoom
        zoom_factor = (H / side, W / side)
        heat_up = zoom(head_avg_n, zoom_factor, order=1)
        ax.imshow(img_arr)
        ax.imshow(heat_up, cmap="jet", alpha=0.45)
        x1, y1, x2, y2 = bbox
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((x1*W, y1*H), (x2-x1)*W, (y2-y1)*H,
                                fill=False, edgecolor="lime", lw=2))
        ax.set_title(f"L{li:02d}  avg={score_avg:.2f}  best_head={best_head}={best_score:.2f}",
                     fontsize=9)
        ax.axis("off")

    fig.suptitle(f"Per-layer head-avg attention (lime=bbox) | prompt={prompt!r}\n"
                 f"score = attention mass in bbox / total. baseline (uniform) = {baseline:.2f}",
                 fontsize=12)
    fig.tight_layout()
    out_path = out_dir / f"all_layers_avg_{prompt.replace(' ', '_')}.png"
    fig.savefig(out_path, dpi=80, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] saved {out_path}")

    return summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pil_img, bbox, global_idx = load_sample_with_strawberry()
    # original image save for reference
    pil_img.save(OUT_DIR / "input_image.png")
    print(f"[save] input image: {OUT_DIR / 'input_image.png'}")

    all_summary = {"global_idx": global_idx, "bbox": list(bbox), "runs": []}

    for prompt in PROMPTS_TO_TEST:
        print(f"\n{'='*60}\n[run] prompt={prompt!r}\n{'='*60}")
        attentions, image_positions, target_pos, tokens = run_model(pil_img, prompt)
        per_layer, side, tile_sums = compute_attention_maps(attentions, image_positions, target_pos)
        summary = visualize(pil_img, bbox, per_layer, side, OUT_DIR, prompt)
        # tile별 분포 — 어느 tile (global vs sub)에 attention 집중?
        tile_dist = np.stack(tile_sums).mean(axis=(0, 1))  # 13개 tile별 평균
        tile_dist = tile_dist / (tile_dist.sum() + 1e-12)
        print(f"\n[tile_dist] 13 tile별 attention 분포 (마지막=global):")
        for ti, frac in enumerate(tile_dist):
            marker = " ← global" if ti == len(tile_dist)-1 else ""
            print(f"  tile {ti:2d}: {frac:.3f}{marker}")
        summary["tile_distribution"] = tile_dist.tolist()
        summary["target_token"] = tokens[target_pos]
        summary["target_pos"] = target_pos
        summary["side"] = side
        all_summary["runs"].append(summary)

    # 결과 종합
    print(f"\n{'='*60}\n[summary] best layers per prompt\n{'='*60}")
    for run in all_summary["runs"]:
        print(f"\nprompt={run['prompt']!r}, target_token={run['target_token']!r}")
        sorted_layers = sorted(run["layers"],
                                key=lambda x: x["score_best_head"], reverse=True)[:5]
        print(f"  baseline (random uniform): {sorted_layers[0]['bbox_area_frac']:.3f}")
        print(f"  top 5 layers (by best_head score):")
        for r in sorted_layers:
            print(f"    L{r['layer']:02d}  best_head={r['best_head_idx']:>2}  "
                  f"score={r['score_best_head']:.3f}  (avg={r['score_head_avg']:.3f})")

    (OUT_DIR / "_summary.json").write_text(json.dumps(all_summary, indent=2))
    print(f"\n[done] summary → {OUT_DIR / '_summary.json'}")


if __name__ == "__main__":
    main()
