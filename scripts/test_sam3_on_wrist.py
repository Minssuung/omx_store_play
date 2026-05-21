"""SAM3 text prompt — wrist view 객체 detection 검증.

A 아키텍처: top=R4 YOLOv8n, wrist=SAM3 text 모드 채택 전 SAM3 wrist 동작 확인.

각 task 첫 episode, 5 frame fraction, 2 wrist cam = 5 × 5 × 2 = 50 PNG.
"""

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from ultralytics.models.sam import SAM3SemanticPredictor

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
COLORS = {"strawberry": "#e63946", "broccoli": "#2a9d8f", "grape": "#7209b7",
          "kiwi": "#90be6d", "pineapple": "#f9c74f"}

TASKS = {
    "strawberry": "give me strawberry", "broccoli": "give me broccoli",
    "grape": "give me grapes", "kiwi": "give me kiwi", "pineapple": "give me pineapple",
}

OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/sam3_wrist_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WRIST_CAMS = ["observation.images.wrist_left", "observation.images.wrist_right"]


def chw_float_to_pil(t):
    arr = t.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


print("[init] loading SAM3")
overrides = dict(conf=0.25, task="segment", mode="predict",
                 model="/home/kyle/omx_store_play/SAM3/sam3/sam3.pt",
                 half=True, save=False, verbose=False)
sam3 = SAM3SemanticPredictor(overrides=overrides)

ds = LeRobotDataset("minssuung/store_play_v1_en",
                    root="/home/kyle/omx_store_play/datasets/store_play_v1_en")
ep_pd = ds.meta.episodes.to_pandas()

stats = []
workdir = OUT_DIR / "_tmp"
workdir.mkdir(exist_ok=True)

for target, task_str in TASKS.items():
    matches = ep_pd[ep_pd["tasks"].apply(lambda x: task_str in list(x))]
    if len(matches) == 0: continue
    ep_idx = int(matches.iloc[0]["episode_index"])
    ep_len = int(matches.iloc[0]["length"])
    start = int(matches.iloc[0]["dataset_from_index"])

    for frac in [0.05, 0.30, 0.50, 0.70, 0.90]:
        local_f = int(frac * ep_len)
        sample = ds[start + local_f]
        for cam in WRIST_CAMS:
            cam_short = cam.split(".")[-1]
            pil = chw_float_to_pil(sample[cam])
            tmp = workdir / f"{target}_{cam_short}_f{int(frac*100):02d}.jpg"
            pil.save(tmp, quality=92)
            sam3.set_image(str(tmp))
            r = sam3(text=CLASSES)[0]

            if r.boxes is not None and len(r.boxes):
                boxes = r.boxes.xyxy.cpu().numpy()
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)
                scores = r.boxes.conf.cpu().numpy()
            else:
                boxes, cls_ids, scores = [], [], []

            fig, ax = plt.subplots(figsize=(7, 5))
            ax.imshow(pil)
            target_found = False
            for box, cid, sc in zip(boxes, cls_ids, scores):
                x1, y1, x2, y2 = box
                if cid >= len(CLASSES): continue
                cname = CLASSES[int(cid)]
                col = COLORS[cname]
                ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                               linewidth=2, edgecolor=col,
                                               facecolor="none"))
                ax.text(x1, max(y1-3, 0), f"{cname}:{sc:.2f}",
                        color="white", fontsize=9,
                        bbox=dict(facecolor=col, alpha=0.85, pad=1))
                if cname == target:
                    target_found = True
            ax.set_title(f"SAM3  task={target}  {cam_short}  f{int(frac*100):02d}  "
                         f"({len(boxes)} dets, target={'✓' if target_found else '✗'})",
                         fontsize=10)
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(OUT_DIR / f"{target}_{cam_short}_f{int(frac*100):02d}.png",
                        dpi=120, bbox_inches="tight")
            plt.close(fig)

            stats.append({
                "target": target, "cam": cam_short, "frac": frac,
                "n_dets": int(len(boxes)),
                "target_found": target_found,
                "max_conf": float(max(scores, default=0)),
                "classes": [CLASSES[int(c)] for c in cls_ids if c < len(CLASSES)],
            })

print("\n=== SAM3 wrist detection 통계 ===")
print(f"{'target':<11} {'cam':<12} {'frac':<5} {'#det':<5} {'target?':<8} {'maxconf':<8}")
for s in stats:
    print(f"{s['target']:<11} {s['cam']:<12} {s['frac']:<5} {s['n_dets']:<5} "
          f"{'✓' if s['target_found'] else '✗':<8} {s['max_conf']:<8.2f}")

print("\n=== task별 target 발견율 (5 frame × 2 wrist cam = 10) ===")
for target in CLASSES:
    sub = [s for s in stats if s["target"] == target]
    hits = sum(1 for s in sub if s["target_found"])
    print(f"  {target}: {hits}/{len(sub)}")

print(f"\nPNGs: {OUT_DIR}")
