"""Ridge verification 결과 시각화."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES_PATH = Path("/home/kyle/omx_store_play/docs/figures/poc_a4_verify/_results.json")
OUT = Path("/home/kyle/omx_store_play/docs/figures/poc_a4_verify/ridge_compare.png")

data = json.loads(RES_PATH.read_text())
layers = sorted([int(k) for k in data["per_layer"].keys()])
pre_te = [data["per_layer"][str(l)]["pre_te"] for l in layers]
ft_te = [data["per_layer"][str(l)]["ft_te"] for l in layers]
class_mean = data["class_mean_iou"]
shuffled = data["shuffled_iou"]

fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(layers))
w = 0.35
ax.bar(x - w/2, pre_te, w, label="Pretrained SmolVLM2", color="#4A90E2")
ax.bar(x + w/2, ft_te, w, label="Fine-tuned SmolVLA's VLM", color="#E94B6E")
ax.axhline(class_mean, color="#666", linestyle="--", lw=2,
           label=f"Class-mean baseline ({class_mean:.3f}) — feature ignored")
ax.axhline(shuffled, color="#999", linestyle=":", lw=2,
           label=f"Shuffled random ({shuffled:.3f}) — chance level")
ax.set_xticks(x)
ax.set_xticklabels([f"L{l}" for l in layers])
ax.set_xlabel("VLM Layer (hidden state)", fontsize=11)
ax.set_ylabel("Test IoU (Ridge regression, closed-form)", fontsize=11)
ax.set_title("A4 Probe Verification — Pretrained vs Fine-tuned\n"
             "(closed-form Ridge avoids MLP training failure issue)",
             fontsize=12)
ax.legend(loc="upper right", fontsize=10)
ax.set_ylim(0, 0.55)
# annotate values
for i, (p, f) in enumerate(zip(pre_te, ft_te)):
    ax.text(i - w/2, p + 0.005, f"{p:.3f}", ha="center", fontsize=8)
    ax.text(i + w/2, f + 0.005, f"{f:.3f}", ha="center", fontsize=8)

# Instance-level annotation
ax.annotate(f"Instance signal:\n  Pretrained: +{max(pre_te) - class_mean:.3f}\n"
            f"  Fine-tuned: +{max(ft_te) - class_mean:.3f}",
            xy=(0.02, 0.78), xycoords="axes fraction",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9),
            fontsize=10, va="top")

plt.tight_layout()
plt.savefig(OUT, dpi=110, bbox_inches="tight")
print(f"saved: {OUT}")
