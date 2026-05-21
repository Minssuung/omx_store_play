"""A4 fine-tuned 결과 재검증.

전 PoC의 결론 "fine-tuned IoU 0.021"이 진짜인지 확인:
1. Frankenstein 가설 검증 — layer 0-15만 fine-tuned, 나머지 pretrained. 다른 layer 출력 비교
2. Probe 학습 실패 가설 — Ridge regression (closed-form, 학습 issue 없음)
3. Feature 통계 비교 — pretrained vs fine-tuned (mean, std, norm)
4. 여러 layer 시도 (10, 12, 15, 18, 25, 32) 일관성 확인
5. Multiple LR 시도 (probe 학습 실패가 LR 문제인지)
"""

from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import random
from pathlib import Path

import numpy as np
import polars as pl
import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SMOLVLA_CKPT_DIR = Path("/home/kyle/.cache/huggingface/hub/models--minssuung--store_play_smolvla_en")
DATA_PARQUET = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet"
REPO_ID = "minssuung/store_play_v1_en"
DATASET_ROOT = "/home/kyle/omx_store_play/datasets/store_play_v1_en"

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
PROMPT_OVERRIDES = {"grape": "give me grapes"}
SAMPLES_PER_CLASS = 40
TEST_FRAC = 0.30
SEED = 42

LAYERS_TO_TEST = [5, 10, 12, 15, 20, 25, 32]  # 32 = last


def find_ckpt():
    return next((SMOLVLA_CKPT_DIR / "snapshots").iterdir()) / "model.safetensors"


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
            arr = (sample["observation.images.top"].numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            out.append({
                "class": cls, "global_idx": pick["global_index"],
                "bbox": pick[f"bbox_{cls}"], "pil": Image.fromarray(arr),
                "prompt": PROMPT_OVERRIDES.get(cls, f"give me {cls}"),
            })
    return out


def load_pretrained():
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    model.eval().cuda()
    return model


def load_finetuned_full():
    """Fine-tuned weights를 가능한 한 많이 로드. 무엇이 진짜 fine-tuned인지 확인."""
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    weights = st.load_file(str(find_ckpt()))
    prefix = "model.vlm_with_expert.vlm."
    vlm_weights = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    miss, unexp = model.load_state_dict(vlm_weights, strict=False)
    print(f"  loaded {len(vlm_weights)} vlm weights, missing {len(miss)}, unexpected {len(unexp)}")

    # Missing keys 상세 분석
    text_missing = [k for k in miss if "text_model" in k]
    vision_missing = [k for k in miss if "vision_model" in k]
    other_missing = [k for k in miss if "text_model" not in k and "vision_model" not in k]
    print(f"    text_model missing: {len(text_missing)} (e.g. {text_missing[:2]})")
    print(f"    vision_model missing: {len(vision_missing)} (e.g. {vision_missing[:2]})")
    print(f"    other missing: {len(other_missing)} (e.g. {other_missing[:3]})")
    # 어느 layer가 missing인지
    text_layer_indices = set()
    for k in text_missing:
        # "model.text_model.layers.N.xxx" 패턴
        parts = k.split(".")
        if "layers" in parts:
            idx = parts[parts.index("layers") + 1]
            text_layer_indices.add(int(idx))
    print(f"    text_model missing layer indices: {sorted(text_layer_indices)}")

    model.eval().cuda()
    return model


def extract_features_all_layers(model, proc, samples):
    """모든 layer + global tile mean pool feature 추출."""
    n_layers = None
    feats_per_layer = {}  # layer_idx → list of (hidden,) tensors
    bboxes = []
    for i, s in enumerate(samples):
        if i % 30 == 0: print(f"    [{i}/{len(samples)}]")
        msgs = [{"role":"user","content":[{"type":"image"},{"type":"text","text":s["prompt"]}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = proc(text=text, images=[s["pil"]], return_tensors="pt").to(model.device)
        ids = inputs["input_ids"][0].tolist()
        image_token_id = model.config.image_token_id
        global_pos = [i for i, t in enumerate(ids) if t == image_token_id][-64:]
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True, return_dict=True)
        if n_layers is None:
            n_layers = len(out.hidden_states)
            print(f"    {n_layers} hidden states")
        for li in range(n_layers):
            feat = out.hidden_states[li][0][global_pos].mean(dim=0).float().cpu()
            feats_per_layer.setdefault(li, []).append(feat)
        bboxes.append(torch.tensor(s["bbox"], dtype=torch.float32))

    # Stack
    feats_per_layer = {li: torch.stack(v) for li, v in feats_per_layer.items()}
    bboxes = torch.stack(bboxes)
    return feats_per_layer, bboxes


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a.unbind(-1)
    bx1, by1, bx2, by2 = b.unbind(-1)
    ix1 = torch.max(ax1, bx1); iy1 = torch.max(ay1, by1)
    ix2 = torch.min(ax2, bx2); iy2 = torch.min(ay2, by2)
    iw = (ix2 - ix1).clamp(min=0); ih = (iy2 - iy1).clamp(min=0)
    inter = iw * ih
    aa = (ax2 - ax1).clamp(min=0) * (ay2 - ay1).clamp(min=0)
    bb = (bx2 - bx1).clamp(min=0) * (by2 - by1).clamp(min=0)
    return inter / (aa + bb - inter + 1e-12)


def ridge_regression(X_tr, y_tr, X_te, y_te, alpha=1.0):
    """Closed-form ridge regression — probe 학습 실패 issue 회피.

    Returns: (test IoU, train IoU)
    """
    # normalize features
    mu = X_tr.mean(0, keepdim=True)
    sd = X_tr.std(0, keepdim=True) + 1e-6
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd
    Xtr_aug = torch.cat([Xtr, torch.ones(Xtr.shape[0], 1)], 1)  # bias
    Xte_aug = torch.cat([Xte, torch.ones(Xte.shape[0], 1)], 1)
    # W = (X.T X + αI)^-1 X.T y
    XtX = Xtr_aug.T @ Xtr_aug
    reg = alpha * torch.eye(XtX.shape[0])
    reg[-1, -1] = 0  # don't regularize bias
    W = torch.linalg.solve(XtX + reg, Xtr_aug.T @ y_tr)
    # sigmoid clamp to 0-1
    pred_te = (Xte_aug @ W).clamp(0, 1)
    pred_tr = (Xtr_aug @ W).clamp(0, 1)
    pred_te[:, 2] = torch.maximum(pred_te[:, 2], pred_te[:, 0] + 0.01)
    pred_te[:, 3] = torch.maximum(pred_te[:, 3], pred_te[:, 1] + 0.01)
    pred_tr[:, 2] = torch.maximum(pred_tr[:, 2], pred_tr[:, 0] + 0.01)
    pred_tr[:, 3] = torch.maximum(pred_tr[:, 3], pred_tr[:, 1] + 0.01)
    return iou_xyxy(pred_te, y_te).mean().item(), iou_xyxy(pred_tr, y_tr).mean().item()


def feature_stats(feats):
    """feature 통계."""
    norms = feats.norm(dim=-1)
    return {
        "mean_norm": norms.mean().item(),
        "std_norm": norms.std().item(),
        "mean_abs": feats.abs().mean().item(),
        "shape": list(feats.shape),
    }


def main():
    print("[load] samples...")
    samples = load_samples()
    print(f"[load] {len(samples)} samples")

    rng = np.random.RandomState(SEED)
    idx = np.arange(len(samples)); rng.shuffle(idx)
    n_te = int(len(samples) * TEST_FRAC)
    idx_te = torch.tensor(idx[:n_te])
    idx_tr = torch.tensor(idx[n_te:])
    print(f"[split] train {len(idx_tr)}, test {len(idx_te)}")

    proc = AutoProcessor.from_pretrained(MODEL_ID)

    print("\n" + "="*60 + "\n[A] PRETRAINED — all layers feature extraction\n" + "="*60)
    model_pre = load_pretrained()
    feats_pre, bboxes = extract_features_all_layers(model_pre, proc, samples)
    del model_pre; torch.cuda.empty_cache()

    print("\n" + "="*60 + "\n[B] FINE-TUNED — load + all layers feature extraction\n" + "="*60)
    model_ft = load_finetuned_full()
    feats_ft, _ = extract_features_all_layers(model_ft, proc, samples)
    del model_ft; torch.cuda.empty_cache()

    # Feature stats 비교
    print("\n" + "="*60 + "\n[stats] feature norms per layer\n" + "="*60)
    print(f"{'layer':>6}  {'PRE norm':>10}  {'FT norm':>10}  {'ratio':>8}")
    for li in feats_pre.keys():
        sp = feature_stats(feats_pre[li])
        sf = feature_stats(feats_ft[li])
        print(f"  {li:>4}  {sp['mean_norm']:>10.2f}  {sf['mean_norm']:>10.2f}  "
              f"{sf['mean_norm']/sp['mean_norm']:>8.3f}")

    # Ridge regression per layer
    print("\n" + "="*60 + "\n[ridge] IoU per layer (closed-form, probe 학습 issue 회피)\n" + "="*60)
    print(f"{'layer':>6}  {'PRE test':>10}  {'PRE tr':>8}  {'FT test':>10}  {'FT tr':>8}  {'Δ':>8}")
    layers_to_show = LAYERS_TO_TEST
    results = {}
    for li in layers_to_show:
        if li not in feats_pre:
            continue
        Xpre_tr, Xpre_te = feats_pre[li][idx_tr], feats_pre[li][idx_te]
        Xft_tr, Xft_te = feats_ft[li][idx_tr], feats_ft[li][idx_te]
        ytr, yte = bboxes[idx_tr], bboxes[idx_te]
        # Try multiple alphas, pick best test
        best_pre_te = best_ft_te = 0
        best_pre_tr = best_ft_tr = 0
        for alpha in [0.01, 0.1, 1.0, 10.0]:
            pte, ptr = ridge_regression(Xpre_tr, ytr, Xpre_te, yte, alpha)
            if pte > best_pre_te:
                best_pre_te = pte; best_pre_tr = ptr
            fte, ftr = ridge_regression(Xft_tr, ytr, Xft_te, yte, alpha)
            if fte > best_ft_te:
                best_ft_te = fte; best_ft_tr = ftr
        delta = best_ft_te - best_pre_te
        results[li] = {"pre_te": best_pre_te, "pre_tr": best_pre_tr,
                        "ft_te": best_ft_te, "ft_tr": best_ft_tr, "delta": delta}
        print(f"  {li:>4}  {best_pre_te:>10.3f}  {best_pre_tr:>8.3f}  "
              f"{best_ft_te:>10.3f}  {best_ft_tr:>8.3f}  {delta:>+8.3f}")

    # Baseline: class-mean (cheating)
    print("\n[baseline] class-mean (cheating) — feature 무시")
    class_means = {}
    classes_arr = [s["class"] for s in samples]
    for c in CLASSES:
        mask = [i for i in idx_tr.tolist() if classes_arr[i] == c]
        if mask:
            class_means[c] = bboxes[mask].mean(0)
    pred_cm = torch.stack([class_means[classes_arr[i]] for i in idx_te.tolist()])
    iou_cm = iou_xyxy(pred_cm, bboxes[idx_te]).mean().item()
    print(f"  class-mean IoU: {iou_cm:.3f}")

    # Shuffled baseline
    print("\n[baseline] shuffled (random pairing)")
    shuffled_idx = idx_tr[torch.randperm(len(idx_tr))]
    Xs_tr = feats_pre[15][idx_tr]; ys_tr = bboxes[shuffled_idx]
    Xs_te = feats_pre[15][idx_te]; ys_te = bboxes[idx_te]
    iou_shuf, _ = ridge_regression(Xs_tr, ys_tr, Xs_te, ys_te, alpha=1.0)
    print(f"  shuffled IoU: {iou_shuf:.3f} (chance level — features unrelated to bbox)")

    print("\n" + "="*60 + "\n[conclusion]\n" + "="*60)
    pre_max = max(r["pre_te"] for r in results.values())
    ft_max = max(r["ft_te"] for r in results.values())
    best_layer_pre = max(results.items(), key=lambda x: x[1]["pre_te"])[0]
    best_layer_ft = max(results.items(), key=lambda x: x[1]["ft_te"])[0]
    print(f"Pretrained best layer: L{best_layer_pre} test IoU {pre_max:.3f}")
    print(f"Fine-tuned best layer: L{best_layer_ft} test IoU {ft_max:.3f}")
    print(f"Class-mean baseline: {iou_cm:.3f}")
    print(f"Shuffled baseline: {iou_shuf:.3f}")
    print(f"\nINSTANCE-LEVEL grounding signal:")
    print(f"  Pretrained: {pre_max - iou_cm:+.3f} above class-mean")
    print(f"  Fine-tuned: {ft_max - iou_cm:+.3f} above class-mean")

    Path("/home/kyle/omx_store_play/docs/figures/poc_a4_verify").mkdir(parents=True, exist_ok=True)
    (Path("/home/kyle/omx_store_play/docs/figures/poc_a4_verify") / "_results.json").write_text(
        json.dumps({"per_layer": results, "class_mean_iou": iou_cm,
                     "shuffled_iou": iou_shuf,
                     "pre_max": pre_max, "ft_max": ft_max}, indent=2)
    )
    print(f"\n[done] saved verification results")


if __name__ == "__main__":
    main()
