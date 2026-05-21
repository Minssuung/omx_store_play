"""Fine-tuned YOLOv8n grounding 검증.

verify_grounding_dino_v2.py와 동일한 30장(5 task × 2 frame × 3 camera)에서
YOLOv8n 정확도 측정. target>non-target 비율이 90%+ 되면 C1 진행 가능.

출력: docs/figures/yolov8_grounding_verification/<task>_<camera>_<frame>.png
       + _summary.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from lerobot.datasets.lerobot_dataset import LeRobotDataset

ITEMS = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
ITEM_COLORS = {
    "strawberry": "#e63946",
    "broccoli": "#2a9d8f",
    "grape": "#7209b7",
    "kiwi": "#90be6d",
    "pineapple": "#f9c74f",
}
TASKS = {
    "strawberry": "give me strawberry",
    "broccoli": "give me broccoli",
    "grape": "give me grapes",
    "kiwi": "give me kiwi",
    "pineapple": "give me pineapple",
}
CAMERAS = [
    "observation.images.top",
    "observation.images.wrist_left",
    "observation.images.wrist_right",
]


def chw_float_to_pil(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


def find_first_episode_per_task(ds: LeRobotDataset) -> dict[str, int]:
    ep = ds.meta.episodes.to_pandas()
    out: dict[str, int] = {}
    for short, task_str in TASKS.items():
        matches = ep[ep["tasks"].apply(lambda x: task_str in list(x))]
        out[short] = int(matches.iloc[0]["episode_index"])
    return out


def frame_global_index(ds: LeRobotDataset, ep_idx: int, frame_idx: int) -> int:
    row = ds.meta.episodes.to_pandas()
    row = row[row["episode_index"] == ep_idx].iloc[0]
    return int(row["dataset_from_index"]) + frame_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="trained YOLOv8 .pt path")
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v1_en")
    ap.add_argument("--repo-id", default="minssuung/store_play_v1_en")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/docs/figures/yolov8_grounding_verification")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--frame-fracs", type=float, nargs="+", default=[0.05, 0.5])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[init] loading model: {args.weights}")
    model = YOLO(args.weights)
    # 모델이 학습한 클래스 이름
    names = model.names  # {0: 'strawberry', ...}
    name_to_id = {v: k for k, v in names.items()}
    print(f"[init] model classes: {names}")
    assert all(it in name_to_id for it in ITEMS), \
        f"model missing classes: {set(ITEMS)-set(name_to_id)}"

    print(f"[init] loading dataset")
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root)
    episodes = find_first_episode_per_task(ds)

    ep_pd = ds.meta.episodes.to_pandas()
    summary_rows = []

    for target, ep_idx in episodes.items():
        ep_len = int(ep_pd[ep_pd["episode_index"] == ep_idx].iloc[0]["length"])
        for frac in args.frame_fracs:
            local_f = int(frac * ep_len)
            sample = ds[frame_global_index(ds, ep_idx, local_f)]
            for cam in CAMERAS:
                pil = chw_float_to_pil(sample[cam])
                cam_short = cam.split(".")[-1]
                tag = f"{target}_{cam_short}_ep{ep_idx}_f{local_f}"

                results = model.predict(pil, conf=args.conf, verbose=False)
                r = results[0]
                boxes_xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else []
                cls_ids = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else []
                scores = r.boxes.conf.cpu().numpy() if r.boxes is not None else []

                all_dets = {it: [] for it in ITEMS}
                for box, cid, sc in zip(boxes_xyxy, cls_ids, scores):
                    it = names[int(cid)]
                    if it in all_dets:
                        all_dets[it].append((box.tolist(), float(sc)))

                # 시각화
                fig, ax = plt.subplots(1, 1, figsize=(8, 6))
                ax.imshow(pil)
                for item in ITEMS:
                    for box, score in all_dets[item]:
                        x1, y1, x2, y2 = box
                        color = ITEM_COLORS[item]
                        rect = patches.Rectangle(
                            (x1, y1), x2 - x1, y2 - y1,
                            linewidth=2 if item == target else 1.2,
                            edgecolor=color, facecolor="none",
                            linestyle="-" if item == target else "--",
                        )
                        ax.add_patch(rect)
                        ax.text(x1, max(y1 - 4, 0), f"{item}:{score:.2f}",
                                color="white", fontsize=8,
                                bbox=dict(facecolor=color, alpha=0.85, pad=1, edgecolor="none"))
                ax.set_title(
                    f"target={target}  cam={cam_short}  ep{ep_idx} frame {local_f}/{ep_len}",
                    fontsize=10,
                )
                ax.axis("off")
                fig.tight_layout()
                fig.savefig(out_dir / f"{tag}.png", dpi=110, bbox_inches="tight")
                plt.close(fig)

                row = {"target": target, "camera": cam_short, "ep": ep_idx,
                       "frame": local_f, "ep_len": ep_len}
                for it in ITEMS:
                    dets = all_dets[it]
                    row[f"{it}_count"] = len(dets)
                    row[f"{it}_max_score"] = max((s for _, s in dets), default=0.0)
                summary_rows.append(row)

                tgt_max = max((s for _, s in all_dets[target]), default=0.0)
                non_target_max = max(
                    (s for it in ITEMS if it != target for _, s in all_dets[it]),
                    default=0.0,
                )
                print(f"  [{target}/{cam_short}] f{local_f}: "
                      f"target_max={tgt_max:.2f} non_target_max={non_target_max:.2f}")

    summary_path = out_dir / "_summary.md"
    lines = ["# Fine-tuned YOLOv8n grounding 검증", ""]
    lines.append(f"- weights: `{args.weights}`")
    lines.append(f"- conf threshold: {args.conf}")
    lines.append("")
    lines.append("## target 객체 max confidence")
    header = ["target", "camera", "ep", "frame"] + [f"{i} max" for i in ITEMS]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    tgt_win = 0
    for r in summary_rows:
        row_vals = [r["target"], r["camera"], str(r["ep"]), f"{r['frame']}/{r['ep_len']}"]
        for it in ITEMS:
            v = r[f"{it}_max_score"]
            cell = f"**{v:.2f}**" if it == r["target"] and v > 0 else (f"{v:.2f}" if v > 0 else "-")
            row_vals.append(cell)
        lines.append("| " + " | ".join(row_vals) + " |")
        tgt_max = r[f"{r['target']}_max_score"]
        non_tgt = max((r[f"{it}_max_score"] for it in ITEMS if it != r["target"]), default=0.0)
        if tgt_max > non_tgt and tgt_max > 0:
            tgt_win += 1

    lines.append("")
    lines.append(f"## 종합 — target > non-target: **{tgt_win}/{len(summary_rows)} "
                 f"({tgt_win*100/max(1,len(summary_rows)):.0f}%)**")
    summary_path.write_text("\n".join(lines))
    print(f"[done] {len(summary_rows)} images → {out_dir}")
    print(f"[done] target>non-target: {tgt_win}/{len(summary_rows)}")


if __name__ == "__main__":
    main()
