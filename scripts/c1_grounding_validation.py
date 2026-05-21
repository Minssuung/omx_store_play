"""C1 grounding 검증 — baseline vs YOLO mask 전처리 비교.

베이스: 학습 머신 grounding_validation_v3.py (Evaluation A + C).
C1 추가: top view에 YOLOv8n mask 전처리 후 inference.

비교:
  - 모드 'baseline' (원본 이미지)
  - 모드 'c1_top_only' (top view C1 mask, wrist 원본)
  - 모드 'c1_all_cams' (모든 카메라 mask, wrist fallback)

출력:
  per-mode accuracy A / C, confusion matrix, per-object 비교 PNG.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

# ────────────────────────────────────────────────────────────────────
POLICY_REPO = "minssuung/store_play_smolvla_en"
DATASET_REPO = "minssuung/store_play_v1_en"
DATASET_ROOT = "/home/kyle/omx_store_play/datasets/store_play_v1_en"
YOLO_WEIGHTS = "/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt"

RENAME_MAP = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist_left": "observation.images.camera2",
    "observation.images.wrist_right": "observation.images.camera3",
}
TASK_TO_EPS = {
    "strawberry": list(range(0, 50)),
    "broccoli":   list(range(50, 100)),
    "grapes":     list(range(100, 150)),
    "kiwi":       list(range(150, 200)),
    "pineapple":  list(range(200, 250)),
}
OBJECTS = list(TASK_TO_EPS.keys())
YOLO_CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
PROMPT_TO_YOLO = {  # task name (학습 머신 prompt → YOLO class name)
    "strawberry": "strawberry", "broccoli": "broccoli",
    "grapes": "grape", "kiwi": "kiwi", "pineapple": "pineapple",
}
CAMS = ["observation.images.top", "observation.images.wrist_left", "observation.images.wrist_right"]
TOP_CAM = "observation.images.top"
WRIST_CAMS = ["observation.images.wrist_left", "observation.images.wrist_right"]

N_TEST_PER_OBJ = 15
GRASP_THRESHOLD = 40
SKIP_INITIAL = 50
TEST_FRAME = 120


# ──────────────────────────────────────────────────────────────
def find_grasp_frame(actions):
    rg = actions[:, 11]
    L = len(rg)
    rg_smooth = np.convolve(rg, np.ones(7) / 7, mode="same")
    for i in range(SKIP_INITIAL, L):
        if rg_smooth[i] < GRASP_THRESHOLD:
            return i
    return None


def tensor_chw_to_pil(t: torch.Tensor) -> Image.Image:
    arr = t.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


def pil_to_tensor_chw(pil: Image.Image, ref: torch.Tensor) -> torch.Tensor:
    arr = np.asarray(pil).astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(chw).to(dtype=ref.dtype, device=ref.device)


class TopMasker:
    """Top view C1 mask 전처리."""

    def __init__(self, weights: str, conf: float = 0.30, mask_mode: str = "black",
                 pad: int = 12):
        from ultralytics import YOLO
        self.yolo = YOLO(weights)
        self.conf = conf
        self.mask_mode = mask_mode
        self.pad = pad

    def mask_image(self, pil: Image.Image, target_class: str) -> tuple[Image.Image, int]:
        """target_class 박스로 외부 mask. (masked_pil, n_target_boxes)."""
        if target_class not in YOLO_CLASSES:
            return pil, 0
        target_id = YOLO_CLASSES.index(target_class)
        r = self.yolo.predict(pil, conf=self.conf, iou=0.5, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return pil, 0  # fallback 원본
        boxes = r.boxes.xyxy.cpu().numpy()
        cls_ids = r.boxes.cls.cpu().numpy().astype(int)
        target_boxes = [boxes[i] for i in range(len(cls_ids)) if int(cls_ids[i]) == target_id]
        if not target_boxes:
            return pil, 0

        arr = np.array(pil)
        H, W = arr.shape[:2]
        mask = np.zeros((H, W), dtype=bool)
        for x1, y1, x2, y2 in target_boxes:
            x1 = int(max(0, x1 - self.pad)); y1 = int(max(0, y1 - self.pad))
            x2 = int(min(W, x2 + self.pad)); y2 = int(min(H, y2 + self.pad))
            mask[y1:y2, x1:x2] = True

        if self.mask_mode == "black":
            out = np.zeros_like(arr)
        elif self.mask_mode == "highlight":
            out = (arr.astype(np.float32) * 0.5).astype(np.uint8)
        else:
            out = np.zeros_like(arr)
        out[mask] = arr[mask]
        return Image.fromarray(out), len(target_boxes)


def apply_c1_to_sample(sample: dict, target_yolo_class: str, masker: TopMasker,
                       mode: str = "top_only") -> tuple[dict, dict]:
    """sample의 이미지에 C1 mask 적용.

    mode: 'top_only' → top만 mask, 'all_cams' → 모든 cam mask (wrist 자동 fallback)
    """
    info = {"top_target_dets": 0}
    new_sample = dict(sample)
    if mode in ("top_only", "all_cams"):
        pil = tensor_chw_to_pil(sample[TOP_CAM])
        masked, n = masker.mask_image(pil, target_yolo_class)
        info["top_target_dets"] = n
        new_sample[TOP_CAM] = pil_to_tensor_chw(masked, sample[TOP_CAM])
    if mode == "all_cams":
        for cam in WRIST_CAMS:
            pil = tensor_chw_to_pil(sample[cam])
            masked, n = masker.mask_image(pil, target_yolo_class)
            info.setdefault("wrist_dets", {})[cam.split(".")[-1]] = n
            if n > 0:  # detection 있을 때만 mask 적용 (없으면 원본)
                new_sample[cam] = pil_to_tensor_chw(masked, sample[cam])
    return new_sample, info


# ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "c1_top_only", "c1_all_cams"],
                    default="baseline")
    ap.add_argument("--yolo", default=YOLO_WEIGHTS)
    ap.add_argument("--n-per-obj", type=int, default=N_TEST_PER_OBJ)
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/docs/figures/c1_grounding_validation")
    ap.add_argument("--mask-mode", default="black", choices=["black", "highlight"])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[mode] {args.mode}, yolo={args.yolo}, n_per_obj={args.n_per_obj}")

    device = "cuda"
    print("[init] loading SmolVLA policy...")
    policy = SmolVLAPolicy.from_pretrained(POLICY_REPO).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=POLICY_REPO,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": RENAME_MAP},
        },
    )

    masker = None
    if args.mode != "baseline":
        print(f"[init] loading YOLOv8n masker (mask_mode={args.mask_mode})")
        masker = TopMasker(args.yolo, mask_mode=args.mask_mode)

    # Step 1: gather GT
    print("\n[step1] gathering GT grasp pose per episode")
    ep_grasp_info = {}
    for obj, all_eps in TASK_TO_EPS.items():
        for ep in all_eps[: args.n_per_obj]:
            ds = LeRobotDataset(DATASET_REPO, root=DATASET_ROOT, episodes=[ep])
            L = len(ds)
            acts = np.stack([ds[i]["action"].numpy() for i in range(L)])
            gf = find_grasp_frame(acts)
            if gf is None:
                print(f"  WARN ep {ep} ({obj}): no grasp")
                continue
            win = acts[max(0, gf - 3):min(L, gf + 4)].mean(axis=0)
            ep_grasp_info[ep] = {"obj": obj, "grasp_frame": gf, "pose": win, "length": L}
    print(f"  collected GT for {len(ep_grasp_info)} episodes")

    # Step 2: inference at TEST_FRAME per ep per prompt
    print(f"\n[step2] inference at frame {TEST_FRAME} ({args.mode})")
    ep_predictions = {}
    ep_chunks = {}
    c1_info_per_ep = {}

    for ep, info in ep_grasp_info.items():
        if TEST_FRAME >= info["grasp_frame"]:
            continue
        ds = LeRobotDataset(DATASET_REPO, root=DATASET_ROOT, episodes=[ep])
        fi = min(TEST_FRAME, len(ds) - 51)
        raw_sample = ds[fi]
        ep_predictions[ep] = {}
        ep_chunks[ep] = {}
        c1_info_per_ep[ep] = {}

        for prompt_obj in OBJECTS:
            sample = {k: v for k, v in raw_sample.items() if k != "action"}
            if args.mode != "baseline":
                target_class = PROMPT_TO_YOLO[prompt_obj]
                sample, c1_info = apply_c1_to_sample(
                    sample, target_class, masker,
                    mode="top_only" if args.mode == "c1_top_only" else "all_cams",
                )
                c1_info_per_ep[ep][prompt_obj] = c1_info
            sample["task"] = f"give me {prompt_obj}"
            policy.reset()
            with torch.no_grad():
                processed = preprocessor(sample)
                chunk = policy.predict_action_chunk(processed)
                chunk = postprocessor(chunk)
            arr = chunk.cpu().numpy()
            if arr.ndim == 3: arr = arr.squeeze(0)
            ep_chunks[ep][prompt_obj] = arr
            ep_predictions[ep][prompt_obj] = arr[-10:].mean(axis=0)

    print(f"  inferred on {len(ep_predictions)} episodes × {len(OBJECTS)} prompts")

    # Step 3: Evaluation A (endpoint→grasp_pose)
    correct_A = 0
    per_obj_A = {o: [0, 0] for o in OBJECTS}
    for ep, preds in ep_predictions.items():
        own_grasp = ep_grasp_info[ep]["pose"]
        actual = ep_grasp_info[ep]["obj"]
        dists = {obj: np.linalg.norm(preds[obj] - own_grasp) for obj in OBJECTS}
        nearest = min(dists, key=dists.get)
        is_correct = (nearest == actual)
        correct_A += int(is_correct)
        per_obj_A[actual][0] += int(is_correct)
        per_obj_A[actual][1] += 1
    acc_A = correct_A / max(1, len(ep_predictions))

    # Confusion (A)
    N = len(OBJECTS)
    confusion = np.zeros((N, N), dtype=int)
    for ep, preds in ep_predictions.items():
        actual = ep_grasp_info[ep]["obj"]
        own_grasp = ep_grasp_info[ep]["pose"]
        dists = {obj: np.linalg.norm(preds[obj] - own_grasp) for obj in OBJECTS}
        nearest = min(dists, key=dists.get)
        confusion[OBJECTS.index(actual), OBJECTS.index(nearest)] += 1

    # Evaluation C (chunk→trajectory)
    correct_C = 0
    per_obj_C = {o: [0, 0] for o in OBJECTS}
    for ep, chunks in ep_chunks.items():
        ds = LeRobotDataset(DATASET_REPO, root=DATASET_ROOT, episodes=[ep])
        fi = min(TEST_FRAME, len(ds) - 51)
        actual = ep_grasp_info[ep]["obj"]
        actual_traj = np.stack([ds[fi + k]["action"].numpy() for k in range(50)])
        dists = {obj: np.linalg.norm(chunks[obj] - actual_traj) for obj in OBJECTS}
        nearest = min(dists, key=dists.get)
        correct_C += int(nearest == actual)
        per_obj_C[actual][0] += int(nearest == actual)
        per_obj_C[actual][1] += 1
    acc_C = correct_C / max(1, len(ep_chunks))

    # Report
    print(f"\n=== Eval A: endpoint→grasp pose === {correct_A}/{len(ep_predictions)} = {acc_A*100:.1f}%")
    for obj, (c, t) in per_obj_A.items():
        print(f"  {obj:<12}  {c}/{t}  ({c/t*100 if t else 0:.0f}%)")
    print(f"\n=== Eval C: chunk→trajectory === {correct_C}/{len(ep_chunks)} = {acc_C*100:.1f}%")
    for obj, (c, t) in per_obj_C.items():
        print(f"  {obj:<12}  {c}/{t}  ({c/t*100 if t else 0:.0f}%)")

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    im = axes[0].imshow(confusion, cmap="Blues")
    axes[0].set_xticks(range(N)); axes[0].set_yticks(range(N))
    axes[0].set_xticklabels(OBJECTS, rotation=45)
    axes[0].set_yticklabels(OBJECTS)
    axes[0].set_xlabel("Nearest prompt")
    axes[0].set_ylabel("Actual task")
    for i in range(N):
        for j in range(N):
            axes[0].text(j, i, str(confusion[i, j]), ha="center", va="center",
                         color="w" if confusion[i, j] > confusion.max()*0.5 else "k", fontsize=11)
    plt.colorbar(im, ax=axes[0])
    axes[0].set_title(f"[{args.mode}] Eval A confusion\n{correct_A}/{len(ep_predictions)} = {acc_A*100:.0f}%")
    xs = np.arange(N)
    vals_A = [per_obj_A[o][0]/per_obj_A[o][1]*100 if per_obj_A[o][1] else 0 for o in OBJECTS]
    vals_C = [per_obj_C[o][0]/per_obj_C[o][1]*100 if per_obj_C[o][1] else 0 for o in OBJECTS]
    axes[1].bar(xs - 0.2, vals_A, 0.4, label="A: endpoint→grasp")
    axes[1].bar(xs + 0.2, vals_C, 0.4, label="C: chunk→trajectory")
    axes[1].axhline(20, color="r", linestyle="--", label="random (20%)")
    axes[1].set_xticks(xs); axes[1].set_xticklabels(OBJECTS, rotation=45)
    axes[1].set_ylabel("Accuracy %")
    axes[1].set_title(f"[{args.mode}] Per-object accuracy")
    axes[1].legend()
    axes[1].set_ylim(0, 100)
    plt.tight_layout()
    out_png = out_dir / f"{args.mode}.png"
    plt.savefig(out_png, dpi=110)
    plt.close()

    # JSON summary
    summary = {
        "mode": args.mode, "policy": POLICY_REPO, "yolo": args.yolo,
        "mask_mode": args.mask_mode if args.mode != "baseline" else None,
        "n_episodes": len(ep_predictions),
        "accuracy_A": round(acc_A, 4),
        "accuracy_C": round(acc_C, 4),
        "per_object_A": {o: {"correct": c, "total": t,
                              "acc": round(c/t, 3) if t else 0} for o, (c, t) in per_obj_A.items()},
        "per_object_C": {o: {"correct": c, "total": t,
                              "acc": round(c/t, 3) if t else 0} for o, (c, t) in per_obj_C.items()},
        "confusion": confusion.tolist(),
    }
    (out_dir / f"{args.mode}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[done] {out_png}")
    print(f"[done] {out_dir / f'{args.mode}_summary.json'}")


if __name__ == "__main__":
    main()
