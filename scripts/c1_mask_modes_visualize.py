"""C1 mask 모드 시각화 비교.

각 task 한 frame에 4 가지 모드 적용:
  1. ORIGINAL (mask 없음, baseline 입력)
  2. BLACK mask, pad=12 (현재 c1_top_only 모드)
  3. HIGHLIGHT mask, pad=12 (50% 어둡게, 정보 보존)
  4. BLACK mask, pad=50 (주변 문맥 보존)

한 task → 한 PNG (4 panel).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from ultralytics import YOLO

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
TASKS = {
    "strawberry": "give me strawberry",
    "broccoli": "give me broccoli",
    "grape": "give me grapes",
    "kiwi": "give me kiwi",
    "pineapple": "give me pineapple",
}
WEIGHTS = "/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt"
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/c1_mask_modes")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def chw_to_pil(t):
    arr = t.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


def apply_mask(pil, boxes, mode, pad):
    arr = np.array(pil)
    H, W = arr.shape[:2]
    mask = np.zeros((H, W), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        x1 = int(max(0, x1 - pad)); y1 = int(max(0, y1 - pad))
        x2 = int(min(W, x2 + pad)); y2 = int(min(H, y2 + pad))
        mask[y1:y2, x1:x2] = True
    if mode == "black":
        out = np.zeros_like(arr)
    elif mode == "highlight":
        out = (arr.astype(np.float32) * 0.5).astype(np.uint8)
    else:
        out = np.zeros_like(arr)
    out[mask] = arr[mask]
    return Image.fromarray(out)


print(f"[init] loading model")
yolo = YOLO(WEIGHTS)
ds = LeRobotDataset("minssuung/store_play_v1_en",
                    root="/home/kyle/omx_store_play/datasets/store_play_v1_en")
ep_pd = ds.meta.episodes.to_pandas()

for short, task_str in TASKS.items():
    matches = ep_pd[ep_pd["tasks"].apply(lambda x: task_str in list(x))]
    ep_idx = int(matches.iloc[0]["episode_index"])
    ep_len = int(matches.iloc[0]["length"])
    start = int(matches.iloc[0]["dataset_from_index"])
    # frame 120 (or 5% if length too short) — 검증과 동일 시점
    frame = min(120, ep_len - 51)
    sample = ds[start + frame]
    top_pil = chw_to_pil(sample["observation.images.top"])
    target_id = CLASSES.index(short)

    r = yolo.predict(top_pil, conf=0.30, iou=0.5, verbose=False)[0]
    target_boxes = []
    if r.boxes is not None and len(r.boxes):
        boxes = r.boxes.xyxy.cpu().numpy()
        cls_ids = r.boxes.cls.cpu().numpy().astype(int)
        for box, cid in zip(boxes, cls_ids):
            if int(cid) == target_id:
                target_boxes.append(box.tolist())

    # 4 panel
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
    axes[0].imshow(top_pil); axes[0].set_title(f"ORIGINAL (baseline 입력)", fontsize=11)
    if target_boxes:
        for x1, y1, x2, y2 in target_boxes:
            axes[0].add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1,
                                            edgecolor="cyan", facecolor="none", linewidth=2))
            axes[0].text(x1, max(y1-3, 0), f"target={short}", color="white",
                         fontsize=9, bbox=dict(facecolor="cyan", alpha=0.85, pad=1))
    axes[0].axis("off")

    axes[1].imshow(apply_mask(top_pil, target_boxes, "black", 12))
    axes[1].set_title("BLACK pad=12  (c1_top_only)", fontsize=11)
    axes[1].axis("off")

    axes[2].imshow(apply_mask(top_pil, target_boxes, "highlight", 12))
    axes[2].set_title("HIGHLIGHT pad=12  (50% 어둡게)", fontsize=11)
    axes[2].axis("off")

    axes[3].imshow(apply_mask(top_pil, target_boxes, "black", 50))
    axes[3].set_title("BLACK pad=50  (문맥 보존)", fontsize=11)
    axes[3].axis("off")

    fig.suptitle(f"task={short!r}  ep{ep_idx} frame {frame}  (R4 detected {len(target_boxes)} target boxes)",
                 fontsize=12, y=0.98)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{short}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  {short}: {len(target_boxes)} boxes → {OUT_DIR / f'{short}.png'}")

print(f"\n[done] {OUT_DIR}")
