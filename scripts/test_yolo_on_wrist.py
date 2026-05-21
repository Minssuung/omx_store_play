"""R4 모델로 wrist_right view 객체 detection 검증.

학습 데이터는 top view만 → wrist view는 OOD. 얼마나 동작하는지 측정.

각 task 첫 episode에서 5%/50%/80% frame 3개씩 = 5×3 = 15 wrist_right 이미지.
"""

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
COLORS = {"strawberry": "#e63946", "broccoli": "#2a9d8f", "grape": "#7209b7",
          "kiwi": "#90be6d", "pineapple": "#f9c74f"}

TASKS = {
    "strawberry": "give me strawberry",
    "broccoli": "give me broccoli",
    "grape": "give me grapes",
    "kiwi": "give me kiwi",
    "pineapple": "give me pineapple",
}

WEIGHTS = "/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt"
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/r4_wrist_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def chw_float_to_pil(t):
    arr = t.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


print("[init] loading R4 model")
model = YOLO(WEIGHTS)

ds = LeRobotDataset("minssuung/store_play_v1_en",
                    root="/home/kyle/omx_store_play/datasets/store_play_v1_en")
ep_pd = ds.meta.episodes.to_pandas()

# 좌 / 우 wrist 둘 다 테스트
WRIST_CAMS = ["observation.images.wrist_left", "observation.images.wrist_right"]

stats = []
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
            r = model.predict(pil, conf=0.20, iou=0.5, verbose=False)[0]

            if r.boxes is not None and len(r.boxes):
                boxes = r.boxes.xyxy.cpu().numpy()
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)
                scores = r.boxes.conf.cpu().numpy()
            else:
                boxes, cls_ids, scores = [], [], []

            # 시각화
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.imshow(pil)
            target_detected = False
            for box, cid, sc in zip(boxes, cls_ids, scores):
                x1, y1, x2, y2 = box
                cname = CLASSES[int(cid)]
                col = COLORS[cname]
                ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                               linewidth=2, edgecolor=col,
                                               facecolor="none"))
                ax.text(x1, max(y1-3, 0), f"{cname}:{sc:.2f}",
                        color="white", fontsize=9,
                        bbox=dict(facecolor=col, alpha=0.85, pad=1))
                if cname == target:
                    target_detected = True
            ax.set_title(f"task={target}  {cam_short}  ep{ep_idx} frame {local_f}/{ep_len}\n"
                         f"{len(boxes)} dets  target_found={target_detected}",
                         fontsize=10)
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(OUT_DIR / f"{target}_{cam_short}_f{int(frac*100):02d}.png",
                        dpi=120, bbox_inches="tight")
            plt.close(fig)

            stats.append({
                "target": target, "cam": cam_short, "frac": frac,
                "n_dets": len(boxes),
                "target_found": target_detected,
                "max_conf": float(max(scores, default=0)),
                "classes": [CLASSES[int(c)] for c in cls_ids],
            })

# 요약 출력
print("\n=== Wrist view detection 통계 (R4 모델, conf=0.20) ===")
print(f"{'target':<11} {'cam':<12} {'frac':<5} {'#det':<5} {'target?':<8} {'maxconf':<8} {'classes'}")
for s in stats:
    print(f"{s['target']:<11} {s['cam']:<12} {s['frac']:<5} {s['n_dets']:<5} "
          f"{'✓' if s['target_found'] else '✗':<8} {s['max_conf']:<8.2f} {s['classes']}")

# task별 target 발견율
print("\n=== task별 target 발견율 (5 frame × 2 wrist cam = 10) ===")
for target in CLASSES:
    sub = [s for s in stats if s["target"] == target]
    hits = sum(1 for s in sub if s["target_found"])
    print(f"  {target}: {hits}/{len(sub)}")

print(f"\nPNGs: {OUT_DIR}")
