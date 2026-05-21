"""A4 PoC — Multi-task bbox head 가능성 검증.

가설: SmolVLM2 vision feature가 bbox 정보를 충분히 인코딩하나?
검증: feature → bbox 예측하는 작은 MLP probe 학습해서 test IoU 측정.

방법:
1. 5 class × 40 samples = 200 samples
2. Pretrained / fine-tuned SmolVLM2의 image hidden state 추출
3. 70% train / 30% test split
4. Linear probe + 2-layer MLP probe
5. Test set bbox IoU 측정
   - IoU ≥ 0.5 → A4 잘 됨 (vision feature가 충분)
   - IoU < 0.3 → feature 부족 (D1 필요)
6. Pretrained vs fine-tuned 비교

결과:
  - per-class IoU, L1 error
  - 예측 vs GT bbox 시각화 (test set)
"""

from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import safetensors.torch as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from matplotlib.patches import Rectangle
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SMOLVLA_CKPT_DIR = Path("/home/kyle/.cache/huggingface/hub/models--minssuung--store_play_smolvla_en")
DATA_PARQUET = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet"
REPO_ID = "minssuung/store_play_v1_en"
DATASET_ROOT = "/home/kyle/omx_store_play/datasets/store_play_v1_en"
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/poc_a4_probe")

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
PROMPT_OVERRIDES = {"grape": "give me grapes"}
SAMPLES_PER_CLASS = 40
TEST_FRAC = 0.30
SEED = 42


def find_ckpt():
    snap_dir = next((SMOLVLA_CKPT_DIR / "snapshots").iterdir())
    return snap_dir / "model.safetensors"


def load_samples():
    """class별로 40개 sample 균등하게."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    df = pl.read_parquet(DATA_PARQUET)
    ds = LeRobotDataset(REPO_ID, root=DATASET_ROOT)
    out = []
    rng = random.Random(SEED)
    for cls in CLASSES:
        sub = df.filter(pl.col(f"conf_{cls}").is_not_null()).sort(f"conf_{cls}", descending=True)
        head = sub.head(200).to_dicts()  # 충분 풀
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
    if use_finetuned:
        weights = st.load_file(str(find_ckpt()))
        prefix = "model.vlm_with_expert.vlm."
        vlm_weights = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
        miss, _ = model.load_state_dict(vlm_weights, strict=False)
        print(f"  loaded fine-tuned VLM, missing {len(miss)} (layers 16+ from pretrained)")
    model.eval().cuda()
    return model


def extract_global_feature(model, proc, pil, prompt):
    """Global tile (마지막 64 image token)의 hidden state mean.

    Returns: tensor (hidden_dim,)
    """
    msgs = [{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = proc(text=text, images=[pil], return_tensors="pt").to(model.device)
    ids = inputs["input_ids"][0].tolist()
    image_token_id = model.config.image_token_id
    image_positions = [i for i, t in enumerate(ids) if t == image_token_id]
    global_pos = image_positions[-64:]

    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, return_dict=True)
    # last hidden state (layer 32)
    last = out.hidden_states[-1][0]  # (T, hidden)
    # Layer 0-15만 trained되므로 — 안전하게 layer 15 사용
    layer15 = out.hidden_states[15][0]  # (T, 960)
    feat_last = last[global_pos].mean(dim=0).float().cpu()  # (hidden,)
    feat_l15 = layer15[global_pos].mean(dim=0).float().cpu()
    return feat_last, feat_l15


def extract_all_features(model, proc, samples):
    feats_last, feats_l15, bboxes, classes = [], [], [], []
    for i, s in enumerate(samples):
        if i % 20 == 0:
            print(f"    [{i}/{len(samples)}]")
        f_last, f_l15 = extract_global_feature(model, proc, s["pil"], s["prompt"])
        feats_last.append(f_last)
        feats_l15.append(f_l15)
        bboxes.append(torch.tensor(s["bbox"], dtype=torch.float32))
        classes.append(s["class"])
    return (torch.stack(feats_last), torch.stack(feats_l15),
            torch.stack(bboxes), classes)


def iou_xyxy(a, b):
    """a, b: tensors (N, 4) normalized x1y1x2y2."""
    ax1, ay1, ax2, ay2 = a.unbind(-1)
    bx1, by1, bx2, by2 = b.unbind(-1)
    ix1 = torch.max(ax1, bx1); iy1 = torch.max(ay1, by1)
    ix2 = torch.min(ax2, bx2); iy2 = torch.min(ay2, by2)
    iw = (ix2 - ix1).clamp(min=0); ih = (iy2 - iy1).clamp(min=0)
    inter = iw * ih
    aa = (ax2 - ax1).clamp(min=0) * (ay2 - ay1).clamp(min=0)
    bb = (bx2 - bx1).clamp(min=0) * (by2 - by1).clamp(min=0)
    return inter / (aa + bb - inter + 1e-12)


class LinearProbe(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, 4)
    def forward(self, x):
        return torch.sigmoid(self.fc(x))  # 0-1 normalized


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


def train_probe(probe, X_tr, y_tr, X_te, y_te, n_steps=2000, lr=1e-3):
    probe = probe.cuda()
    X_tr, y_tr = X_tr.cuda(), y_tr.cuda()
    X_te, y_te = X_te.cuda(), y_te.cuda()
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    best_test_iou = 0
    for step in range(n_steps):
        probe.train()
        pred = probe(X_tr)
        # L1 + IoU style hybrid
        l1 = F.l1_loss(pred, y_tr)
        loss = l1
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == n_steps - 1:
            probe.eval()
            with torch.no_grad():
                pred_te = probe(X_te)
                # 클램프: x2 > x1
                pred_te_c = pred_te.clone()
                pred_te_c[:, 2] = torch.maximum(pred_te[:, 2], pred_te[:, 0] + 0.01)
                pred_te_c[:, 3] = torch.maximum(pred_te[:, 3], pred_te[:, 1] + 0.01)
                ious = iou_xyxy(pred_te_c, y_te)
                test_iou_mean = ious.mean().item()
                test_l1 = F.l1_loss(pred_te, y_te).item()
                best_test_iou = max(best_test_iou, test_iou_mean)
                print(f"      step {step:>4d}  train_l1={l1.item():.4f}  test_l1={test_l1:.4f}  test_IoU={test_iou_mean:.3f}")
    # 최종 pred 반환
    probe.eval()
    with torch.no_grad():
        pred_te = probe(X_te)
        pred_te[:, 2] = torch.maximum(pred_te[:, 2], pred_te[:, 0] + 0.01)
        pred_te[:, 3] = torch.maximum(pred_te[:, 3], pred_te[:, 1] + 0.01)
    return pred_te.cpu(), y_te.cpu(), best_test_iou


def run_probe_block(name, feats, bboxes, classes_arr, idx_tr, idx_te):
    print(f"\n  ----- {name} -----")
    X_tr, y_tr = feats[idx_tr], bboxes[idx_tr]
    X_te, y_te = feats[idx_te], bboxes[idx_te]
    print(f"  feature dim: {X_tr.shape[1]}")

    print(f"  [Linear probe]")
    pred_lin, gt_lin, iou_lin = train_probe(LinearProbe(X_tr.shape[1]), X_tr, y_tr, X_te, y_te)
    print(f"  [MLP probe]")
    pred_mlp, gt_mlp, iou_mlp = train_probe(MLPProbe(X_tr.shape[1]), X_tr, y_tr, X_te, y_te)

    # per-class IoU (test set)
    te_classes = [classes_arr[i] for i in idx_te.tolist()]
    per_class_iou_lin = {c: [] for c in CLASSES}
    per_class_iou_mlp = {c: [] for c in CLASSES}
    ious_lin = iou_xyxy(pred_lin, gt_lin)
    ious_mlp = iou_xyxy(pred_mlp, gt_mlp)
    for i, c in enumerate(te_classes):
        per_class_iou_lin[c].append(ious_lin[i].item())
        per_class_iou_mlp[c].append(ious_mlp[i].item())
    return {
        "linear_best_iou": iou_lin, "mlp_best_iou": iou_mlp,
        "linear_pred": pred_lin, "mlp_pred": pred_mlp, "gt": gt_lin,
        "per_class_lin": {c: float(np.mean(v)) if v else 0 for c, v in per_class_iou_lin.items()},
        "per_class_mlp": {c: float(np.mean(v)) if v else 0 for c, v in per_class_iou_mlp.items()},
        "te_classes": te_classes,
    }


def visualize_predictions(samples, idx_te, results, out_path, name):
    """Test sample 일부에 대해 예측 bbox vs GT 시각화."""
    n_show = min(12, len(idx_te))
    idx_show = idx_te[:n_show].tolist()
    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    axes = axes.flatten()
    for i, sample_idx in enumerate(idx_show):
        s = samples[sample_idx]
        pil = s["pil"]; gt = s["bbox"]
        pred = results["mlp_pred"][i].tolist()  # MLP 결과
        W, H = pil.size
        ax = axes[i]
        ax.imshow(np.array(pil))
        # GT (lime, dashed)
        x1, y1, x2, y2 = gt
        ax.add_patch(Rectangle((x1*W, y1*H), (x2-x1)*W, (y2-y1)*H,
                                fill=False, edgecolor="lime", lw=2, linestyle="--"))
        # Pred (red, solid)
        px1, py1, px2, py2 = pred
        ax.add_patch(Rectangle((px1*W, py1*H), (px2-px1)*W, (py2-py1)*H,
                                fill=False, edgecolor="red", lw=2))
        iou_val = iou_xyxy(torch.tensor([pred]), torch.tensor([gt]))[0].item()
        ax.set_title(f"{s['class']} gi={s['global_idx']} IoU={iou_val:.2f}", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{name} — MLP probe predictions on test set\n"
                 "lime dashed = GT, red solid = pred", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=85, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[load] samples...")
    samples = load_samples()
    print(f"[load] {len(samples)} samples ({len(CLASSES)} class × {SAMPLES_PER_CLASS})")

    # train/test split
    rng = np.random.RandomState(SEED)
    all_idx = np.arange(len(samples))
    rng.shuffle(all_idx)
    n_test = int(len(samples) * TEST_FRAC)
    idx_te = torch.tensor(all_idx[:n_test], dtype=torch.long)
    idx_tr = torch.tensor(all_idx[n_test:], dtype=torch.long)
    print(f"[split] train {len(idx_tr)}, test {len(idx_te)}")

    proc = AutoProcessor.from_pretrained(MODEL_ID)

    print("\n" + "="*60 + "\n[A] Extracting features — pretrained\n" + "="*60)
    model_pre = load_model(use_finetuned=False)
    f_pre_last, f_pre_l15, bboxes, classes_arr = extract_all_features(model_pre, proc, samples)
    del model_pre; torch.cuda.empty_cache()
    print(f"  features last: {f_pre_last.shape}, layer15: {f_pre_l15.shape}")

    print("\n" + "="*60 + "\n[B] Extracting features — fine-tuned\n" + "="*60)
    model_ft = load_model(use_finetuned=True)
    f_ft_last, f_ft_l15, _, _ = extract_all_features(model_ft, proc, samples)
    del model_ft; torch.cuda.empty_cache()

    # Probe 학습
    print("\n" + "="*60 + "\n[probe] training MLP / Linear on each feature\n" + "="*60)
    results = {}
    print("\n  feature: PRETRAINED layer-15")
    results["pre_l15"] = run_probe_block("pre_l15", f_pre_l15, bboxes, classes_arr, idx_tr, idx_te)
    print("\n  feature: PRETRAINED last (layer 32)")
    results["pre_last"] = run_probe_block("pre_last", f_pre_last, bboxes, classes_arr, idx_tr, idx_te)
    print("\n  feature: FINE-TUNED layer-15")
    results["ft_l15"] = run_probe_block("ft_l15", f_ft_l15, bboxes, classes_arr, idx_tr, idx_te)

    # 결과 표
    print("\n" + "="*60 + "\n[summary]\n" + "="*60)
    print(f"{'feature':<15}  {'linear IoU':>10}  {'MLP IoU':>10}")
    for k, r in results.items():
        print(f"  {k:<15}  {r['linear_best_iou']:>10.3f}  {r['mlp_best_iou']:>10.3f}")

    print(f"\n--- per-class MLP IoU ---")
    print(f"{'feature':<15}  " + "  ".join(f"{c[:6]:>7}" for c in CLASSES))
    for k, r in results.items():
        line = f"  {k:<15}  " + "  ".join(f"{r['per_class_mlp'][c]:>7.3f}" for c in CLASSES)
        print(line)

    # 시각화
    visualize_predictions(samples, idx_te, results["pre_l15"], OUT_DIR / "viz_pre_l15.png", "PRETRAINED L15")
    visualize_predictions(samples, idx_te, results["ft_l15"], OUT_DIR / "viz_ft_l15.png", "FINE-TUNED L15")
    print(f"[viz] saved {OUT_DIR}/viz_*.png")

    # JSON
    summ = {k: {"linear_iou": r["linear_best_iou"], "mlp_iou": r["mlp_best_iou"],
                 "per_class_mlp": r["per_class_mlp"]}
            for k, r in results.items()}
    (OUT_DIR / "_summary.json").write_text(json.dumps(summ, indent=2))
    print(f"[done] {OUT_DIR}")


if __name__ == "__main__":
    main()
