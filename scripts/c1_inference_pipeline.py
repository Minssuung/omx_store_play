"""C1 추론 파이프라인 — YOLOv8n target detect → mask 전처리 → SmolVLA → action.

흐름:
  1. 카메라 이미지 + prompt ("give me strawberry")
  2. YOLOv8n으로 5종 detect
  3. prompt의 target 클래스 박스만 골라서, 그 외 영역 mask (옵션: black / highlight)
  4. SmolVLA에 마스킹된 이미지 + state + prompt 입력
  5. action chunk 반환

이 모듈은 다른 스크립트(검증, 실로봇 추론)에서 import 해서 사용.
스탠드얼론으로 돌리면 한 episode 한 frame에서 [원본 vs C1 적용] 비교 PNG 생성.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
CAMERAS = ["observation.images.top", "observation.images.wrist_left", "observation.images.wrist_right"]


def prompt_to_target(prompt: str) -> str | None:
    """'give me strawberry' → 'strawberry'. 매칭 안 되면 None."""
    p = prompt.lower().strip()
    p = p.replace("give me ", "").replace("a ", "").strip()
    for c in CLASSES:
        if c in p or p.startswith(c[:4]):
            return c
    # plural / variants
    if "grape" in p: return "grape"
    if "pineapple" in p: return "pineapple"
    return None


def detect_target_boxes(yolo: YOLO, pil: Image.Image, target: str,
                        conf: float = 0.25) -> list[tuple[float, float, float, float, float]]:
    """target 클래스 박스만 반환. (x1, y1, x2, y2, conf)"""
    results = yolo.predict(pil, conf=conf, iou=0.5, verbose=False)
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    boxes = r.boxes.xyxy.cpu().numpy()
    cls_ids = r.boxes.cls.cpu().numpy().astype(int)
    scores = r.boxes.conf.cpu().numpy()
    out = []
    target_id = CLASSES.index(target)
    for box, cid, sc in zip(boxes, cls_ids, scores):
        if int(cid) == target_id:
            out.append((float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(sc)))
    return out


def apply_mask(
    pil: Image.Image,
    boxes: list[tuple[float, float, float, float, float]],
    mode: Literal["black", "highlight", "blur"] = "black",
    pad: int = 12,
) -> Image.Image:
    """target boxes 외부를 mask. pad: 박스 여유 공간(픽셀)."""
    if not boxes:
        return pil  # no detection → 원본 (fallback)
    arr = np.array(pil)
    H, W = arr.shape[:2]
    mask = np.zeros((H, W), dtype=bool)
    for x1, y1, x2, y2, _ in boxes:
        x1 = int(max(0, x1 - pad))
        y1 = int(max(0, y1 - pad))
        x2 = int(min(W, x2 + pad))
        y2 = int(min(H, y2 + pad))
        mask[y1:y2, x1:x2] = True

    if mode == "black":
        out = np.zeros_like(arr)
        out[mask] = arr[mask]
    elif mode == "highlight":
        # 외부 50% 어둡게
        out = (arr.astype(np.float32) * 0.5).astype(np.uint8)
        out[mask] = arr[mask]
    elif mode == "blur":
        from PIL import ImageFilter
        blurred = np.array(pil.filter(ImageFilter.GaussianBlur(radius=12)))
        out = blurred.copy()
        out[mask] = arr[mask]
    else:
        raise ValueError(f"unknown mode {mode}")
    return Image.fromarray(out)


class C1Pipeline:
    """C1 추론 파이프라인 — 외부에서 inject 해서 사용.

    sample 입력 (LeRobotDataset 한 frame):
      {
        "observation.images.top": tensor[C,H,W],
        ...
        "observation.state": tensor[12],
        "task": "give me strawberry",
      }

    선택: SmolVLAPolicy를 같이 들고 다니면 한 줄로 action 까지.
    """

    def __init__(self, yolo_weights: str, mask_mode: str = "black",
                 conf: float = 0.25, pad: int = 12,
                 policy=None, device: str = "cuda"):
        self.yolo = YOLO(yolo_weights)
        self.mask_mode = mask_mode
        self.conf = conf
        self.pad = pad
        self.policy = policy
        self.device = device

    def preprocess(self, images: dict[str, Image.Image], task: str
                  ) -> tuple[dict[str, Image.Image], dict[str, list]]:
        """images: dict[cam_name → PIL]. task: prompt 문자열.

        Returns:
          masked_images: 동일 dict, target 외부 mask
          detections: dict[cam_name → list of (x1,y1,x2,y2,conf)]
        """
        target = prompt_to_target(task)
        if target is None:
            return images, {k: [] for k in images}  # 알 수 없는 prompt → 원본
        masked = {}
        dets = {}
        for cam, pil in images.items():
            boxes = detect_target_boxes(self.yolo, pil, target, self.conf)
            dets[cam] = boxes
            masked[cam] = apply_mask(pil, boxes, self.mask_mode, self.pad)
        return masked, dets


def chw_float_to_pil(t: torch.Tensor) -> Image.Image:
    arr = t.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo-weights", default="/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt")
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v1_en")
    ap.add_argument("--repo-id", default="minssuung/store_play_v1_en")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/docs/figures/c1_pipeline_demo")
    ap.add_argument("--mask-mode", default="black", choices=["black", "highlight", "blur"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--pad", type=int, default=12)
    ap.add_argument("--frame-frac", type=float, default=0.05)
    args = ap.parse_args()

    import matplotlib.pyplot as plt
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = LeRobotDataset(args.repo_id, root=args.dataset_root)
    ep_pd = ds.meta.episodes.to_pandas()
    pipe = C1Pipeline(args.yolo_weights, mask_mode=args.mask_mode,
                      conf=args.conf, pad=args.pad)

    # 각 task 첫 episode 첫 5% frame
    tasks = ["give me strawberry", "give me broccoli", "give me grapes",
             "give me kiwi", "give me pineapple"]
    for task_str in tasks:
        matches = ep_pd[ep_pd["tasks"].apply(lambda x: task_str in list(x))]
        if len(matches) == 0: continue
        ep_idx = int(matches.iloc[0]["episode_index"])
        ep_len = int(matches.iloc[0]["length"])
        local_f = int(args.frame_frac * ep_len)
        gidx = int(matches.iloc[0]["dataset_from_index"]) + local_f
        sample = ds[gidx]

        images = {cam: chw_float_to_pil(sample[cam]) for cam in CAMERAS}
        masked, dets = pipe.preprocess(images, task_str)

        # 시각화: 3 카메라 × 2 (원본/마스킹) = 6 panel
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for col, cam in enumerate(CAMERAS):
            cam_short = cam.split(".")[-1]
            axes[0, col].imshow(images[cam])
            axes[0, col].set_title(f"{cam_short}  ORIGINAL", fontsize=10)
            axes[0, col].axis("off")
            axes[1, col].imshow(masked[cam])
            n_det = len(dets[cam])
            axes[1, col].set_title(
                f"{cam_short}  C1 ({n_det} target box, mask={args.mask_mode})",
                fontsize=10,
            )
            axes[1, col].axis("off")
        fig.suptitle(f"task = {task_str!r}  ep{ep_idx} f{local_f}", fontsize=12, y=0.99)
        fig.tight_layout()
        target = prompt_to_target(task_str)
        fig.savefig(out_dir / f"{target}_ep{ep_idx}_f{local_f}.png",
                    dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  [{task_str!r}] saved (target={target}, dets per cam={[len(dets[c]) for c in CAMERAS]})")

    print(f"[done] preview → {out_dir}")


if __name__ == "__main__":
    main()
