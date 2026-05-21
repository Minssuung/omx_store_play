"""Fact-check A4: shuffled-bbox baseline + constant baseline + fine-tuned diagnostics.

Critical 검증:
1. Constant baseline: feature 무시, 평균 bbox 출력 → IoU?
2. Class-mean baseline: feature 무시, 클래스별 평균 bbox 출력 → IoU?
3. Shuffled baseline: pretrained L15 feature 그대로, 단 bbox만 셔플 → MLP IoU?
   - 만약 여기서도 높은 IoU 나오면 = MLP가 평균 외우는 cheating
4. Fine-tuned feature 진단: norm, missing keys, train curve
5. 메인 PoC와 동일 seed/split 사용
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
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/factcheck_a4")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
PROMPT_OVERRIDES = {"grape": "give me grapes"}
SAMPLES_PER_CLASS = 40
TEST_FRAC = 0.30
SEED = 42


def find_ckpt():
    snap_dir = next((SMOLVLA_CKPT_DIR / "snapshots").iterdir())
    return snap_dir / "model.safetensors"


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
        picks = head[:SAMPLES_PER_CLASS]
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


def load_model(use_finetuned: bool):
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    )
    missing_keys = []
    if use_finetuned:
        weights = st.load_file(str(find_ckpt()))
        prefix = "model.vlm_with_expert.vlm."
        vlm_weights = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
        miss, unexp = model.load_state_dict(vlm_weights, strict=False)
        missing_keys = list(miss)
        print(f"  fine-tuned VLM: missing={len(miss)} unexpected={len(unexp)}")
    model.eval().cuda()
    return model, missing_keys


def extract_global_feature(model, proc, pil, prompt):
    msgs = [{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = proc(text=text, images=[pil], return_tensors="pt").to(model.device)
    ids = inputs["input_ids"][0].tolist()
    image_token_id = model.config.image_token_id
    image_positions = [i for i, t in enumerate(ids) if t == image_token_id]
    global_pos = image_positions[-64:]
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, return_dict=True)
    layer15 = out.hidden_states[15][0]
    feat_l15 = layer15[global_pos].mean(dim=0).float().cpu()
    return feat_l15


class MLPProbe(nn.Module):
    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 4),
        )
    def forward(self, x):
        return torch.sigmoid(self.net(x))


def train_probe(probe, X_tr, y_tr, X_te, y_te, n_steps=2000, lr=1e-3, verbose=False):
    probe = probe.cuda()
    X_tr, y_tr = X_tr.cuda(), y_tr.cuda()
    X_te, y_te = X_te.cuda(), y_te.cuda()
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    best_iou = 0
    history = []
    for step in range(n_steps):
        probe.train()
        pred = probe(X_tr)
        loss = F.l1_loss(pred, y_tr)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0 or step == n_steps - 1:
            probe.eval()
            with torch.no_grad():
                pred_te = probe(X_te)
                pred_te_c = pred_te.clone()
                pred_te_c[:, 2] = torch.maximum(pred_te[:, 2], pred_te[:, 0] + 0.01)
                pred_te_c[:, 3] = torch.maximum(pred_te[:, 3], pred_te[:, 1] + 0.01)
                ious = iou_xyxy(pred_te_c, y_te)
                test_iou = ious.mean().item()
                best_iou = max(best_iou, test_iou)
                history.append((step, loss.item(), test_iou))
                if verbose:
                    print(f"      step {step:>4d}  train_l1={loss.item():.4f}  test_IoU={test_iou:.3f}")
    return best_iou, history


def main():
    print("[load] samples...")
    samples = load_samples()
    bboxes = torch.stack([torch.tensor(s["bbox"], dtype=torch.float32) for s in samples])
    classes_arr = [s["class"] for s in samples]
    print(f"  {len(samples)} samples")

    rng = np.random.RandomState(SEED)
    all_idx = np.arange(len(samples))
    rng.shuffle(all_idx)
    n_test = int(len(samples) * TEST_FRAC)
    idx_te = torch.tensor(all_idx[:n_test], dtype=torch.long)
    idx_tr = torch.tensor(all_idx[n_test:], dtype=torch.long)
    y_tr = bboxes[idx_tr]; y_te = bboxes[idx_te]
    te_classes = [classes_arr[i] for i in idx_te.tolist()]
    print(f"  train {len(idx_tr)}, test {len(idx_te)}")

    results = {}

    # ===== 1. CONSTANT baseline (global mean bbox) =====
    print("\n[1] Constant baseline: global mean bbox")
    mean_bbox = y_tr.mean(dim=0)
    pred_const = mean_bbox.unsqueeze(0).expand_as(y_te)
    iou_const = iou_xyxy(pred_const, y_te).mean().item()
    print(f"  global mean = {mean_bbox.tolist()}")
    print(f"  test IoU = {iou_const:.3f}")
    results["const_global_mean"] = iou_const

    # ===== 2. CLASS-MEAN baseline =====
    print("\n[2] Class-mean baseline: per-class mean bbox")
    class_means = {}
    for cls in CLASSES:
        mask_tr = torch.tensor([classes_arr[i] == cls for i in idx_tr.tolist()])
        if mask_tr.sum() > 0:
            class_means[cls] = y_tr[mask_tr].mean(dim=0)
        else:
            class_means[cls] = mean_bbox
    pred_cm = torch.stack([class_means[c] for c in te_classes])
    iou_cm = iou_xyxy(pred_cm, y_te).mean().item()
    per_class_cm = {}
    ious_cm = iou_xyxy(pred_cm, y_te)
    for cls in CLASSES:
        ids = [i for i, c in enumerate(te_classes) if c == cls]
        per_class_cm[cls] = float(np.mean([ious_cm[i].item() for i in ids])) if ids else 0
    print(f"  mean test IoU = {iou_cm:.3f}")
    for cls, v in per_class_cm.items():
        print(f"    {cls}: {v:.3f}")
    results["const_class_mean"] = iou_cm
    results["const_class_mean_per_class"] = per_class_cm

    # ===== 3. Extract pretrained L15 features (재현) =====
    print("\n[3] Extracting pretrained L15 features...")
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model_pre, _ = load_model(use_finetuned=False)
    feats_pre = []
    for i, s in enumerate(samples):
        if i % 40 == 0:
            print(f"    [{i}/{len(samples)}]")
        f = extract_global_feature(model_pre, proc, s["pil"], s["prompt"])
        feats_pre.append(f)
    feats_pre = torch.stack(feats_pre)
    print(f"  pretrained feature: shape={feats_pre.shape}, norm_mean={feats_pre.norm(dim=1).mean():.2f}, std={feats_pre.std():.4f}")

    # 진짜 probe (재현)
    print("\n[4] MLP probe on PRETRAINED L15 (재현)")
    X_tr, X_te = feats_pre[idx_tr], feats_pre[idx_te]
    iou_real, _ = train_probe(MLPProbe(X_tr.shape[1]), X_tr, y_tr, X_te, y_te, verbose=True)
    print(f"  best test IoU = {iou_real:.3f}")
    results["mlp_pretrained_real"] = iou_real

    # ===== 5. SHUFFLED bbox baseline (CRITICAL) =====
    print("\n[5] CRITICAL: SHUFFLED bbox MLP probe on PRETRAINED L15")
    print("  same features, but bboxes shuffled randomly")
    rng2 = np.random.RandomState(123)
    shuf_perm = np.arange(len(samples))
    rng2.shuffle(shuf_perm)
    bboxes_shuf = bboxes[torch.tensor(shuf_perm, dtype=torch.long)]
    y_tr_s = bboxes_shuf[idx_tr]; y_te_s = bboxes_shuf[idx_te]
    iou_shuf, hist_shuf = train_probe(MLPProbe(X_tr.shape[1]), X_tr, y_tr_s, X_te, y_te_s, verbose=True)
    print(f"  shuffled test IoU = {iou_shuf:.3f}")
    results["mlp_shuffled"] = iou_shuf

    # ===== 6. Within-class shuffle (더 엄격) =====
    print("\n[6] Within-class shuffled bbox (가장 엄격)")
    print("  feature는 그대로, 같은 class 내에서만 bbox 셔플")
    bboxes_wcs = bboxes.clone()
    rng3 = np.random.RandomState(456)
    for cls in CLASSES:
        idx_cls = [i for i, c in enumerate(classes_arr) if c == cls]
        perm = idx_cls.copy()
        rng3.shuffle(perm)
        for src, dst in zip(idx_cls, perm):
            bboxes_wcs[src] = bboxes[dst]
    y_tr_w = bboxes_wcs[idx_tr]; y_te_w = bboxes_wcs[idx_te]
    iou_wcs, _ = train_probe(MLPProbe(X_tr.shape[1]), X_tr, y_tr_w, X_te, y_te_w, verbose=True)
    print(f"  within-class shuffled IoU = {iou_wcs:.3f}")
    results["mlp_within_class_shuffled"] = iou_wcs

    del model_pre; torch.cuda.empty_cache()

    # ===== 7. Fine-tuned feature 진단 =====
    print("\n[7] Fine-tuned VLM diagnostics")
    model_ft, missing = load_model(use_finetuned=True)

    # Missing keys 분포 분석
    layer_missing = {}
    other_missing = []
    for k in missing:
        if ".layers." in k:
            parts = k.split(".layers.")[1].split(".")
            layer_idx = int(parts[0])
            layer_missing.setdefault(layer_idx, 0)
            layer_missing[layer_idx] += 1
        else:
            other_missing.append(k)
    print(f"  missing keys by layer:")
    for li in sorted(layer_missing.keys()):
        print(f"    layer {li}: {layer_missing[li]} keys")
    print(f"  non-layer missing ({len(other_missing)}):")
    for k in other_missing[:10]:
        print(f"    {k}")

    # Fine-tuned feature 추출
    feats_ft = []
    for i, s in enumerate(samples):
        if i % 40 == 0:
            print(f"    [{i}/{len(samples)}]")
        f = extract_global_feature(model_ft, proc, s["pil"], s["prompt"])
        feats_ft.append(f)
    feats_ft = torch.stack(feats_ft)
    print(f"  fine-tuned feature: shape={feats_ft.shape}, norm_mean={feats_ft.norm(dim=1).mean():.2f}, std={feats_ft.std():.4f}")
    print(f"  PRETRAINED norm: {feats_pre.norm(dim=1).mean():.2f}, FINE-TUNED norm: {feats_ft.norm(dim=1).mean():.2f}")

    # Cosine similarity
    pre_norm = F.normalize(feats_pre, dim=1)
    ft_norm = F.normalize(feats_ft, dim=1)
    cos = (pre_norm * ft_norm).sum(dim=1)
    print(f"  cosine(pre, ft) per sample — mean: {cos.mean():.3f}, std: {cos.std():.3f}")

    # Fine-tuned probe — 다양한 LR
    print("\n[8] Fine-tuned probe with multiple LRs")
    X_tr_ft, X_te_ft = feats_ft[idx_tr], feats_ft[idx_te]
    for lr in [1e-3, 1e-4, 1e-2]:
        iou_ft, hist_ft = train_probe(MLPProbe(X_tr_ft.shape[1]), X_tr_ft, y_tr, X_te_ft, y_te, lr=lr, verbose=False)
        last = hist_ft[-1]
        print(f"  lr={lr}: best IoU={iou_ft:.3f}, final train_l1={last[1]:.4f}, final test_IoU={last[2]:.3f}")
        results[f"mlp_ft_lr{lr}"] = iou_ft

    # ===== Final summary =====
    print("\n" + "="*60)
    print("[SUMMARY]")
    print("="*60)
    print(f"  Constant (global mean bbox)            IoU = {results['const_global_mean']:.3f}")
    print(f"  Class-mean baseline                    IoU = {results['const_class_mean']:.3f}")
    print(f"  Real MLP on pretrained L15             IoU = {results['mlp_pretrained_real']:.3f}")
    print(f"  Shuffled bbox MLP                      IoU = {results['mlp_shuffled']:.3f}")
    print(f"  Within-class shuffled MLP              IoU = {results['mlp_within_class_shuffled']:.3f}")
    print(f"  Fine-tuned MLP (lr=1e-3)               IoU = {results.get('mlp_ft_lr0.001', 0):.3f}")
    print("\n  >>> Real - ClassMean = signal beyond bias?")
    delta = results['mlp_pretrained_real'] - results['const_class_mean']
    print(f"       {delta:+.3f}")

    (OUT_DIR / "_results.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"\n[done] saved to {OUT_DIR}/_results.json")


if __name__ == "__main__":
    main()
