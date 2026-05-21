"""Grounding-DINO Step 0 검증 v2 — 객체별 따로 inference.

v1과의 차이:
  - v1: "strawberry. broccoli. grape. kiwi. pineapple." 한 prompt에 5개
        → "broccoli pineapple" 같은 라벨 섞임 발생
  - v2: 객체별로 prompt 따로 ("a strawberry."), 한 이미지당 5번 inference
        → 라벨 섞임 없음, 객체별 순수 detection 능력 확인 가능

출력: docs/figures/grounding_dino_verification_v2/<task>_<camera>_<frame_tag>.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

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
    arr = np.transpose(arr, (1, 2, 0))
    return Image.fromarray(arr)


def find_first_episode_per_task(ds: LeRobotDataset) -> dict[str, int]:
    ep = ds.meta.episodes.to_pandas()
    out: dict[str, int] = {}
    for short, task_str in TASKS.items():
        matches = ep[ep["tasks"].apply(lambda x: task_str in list(x))]
        if len(matches) == 0:
            raise RuntimeError(f"no episode found for task {task_str!r}")
        out[short] = int(matches.iloc[0]["episode_index"])
    return out


def frame_global_index(ds: LeRobotDataset, episode_index: int, frame_index: int) -> int:
    ep_pd = ds.meta.episodes.to_pandas()
    row = ep_pd[ep_pd["episode_index"] == episode_index].iloc[0]
    start = int(row["dataset_from_index"])
    return start + frame_index


def detect_one(processor, model, device, pil: Image.Image, item: str,
               box_thr: float, text_thr: float):
    """item 한 개에 대해서만 inference."""
    text = f"a {item}."
    inputs = processor(images=pil, text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids,
        threshold=box_thr, text_threshold=text_thr,
        target_sizes=[pil.size[::-1]],
    )[0]
    boxes = results["boxes"].cpu().tolist()
    scores = results["scores"].cpu().tolist()
    labels = results.get("text_labels") or results.get("labels")
    if isinstance(labels, torch.Tensor):
        labels = labels.tolist()
    return boxes, scores, [str(l) for l in labels]


def draw_panel(ax, pil, target, all_detections):
    """all_detections: dict[item] = [(box, score, label), ...]"""
    ax.imshow(pil)
    title_parts = [f"target={target}"]
    for item in ITEMS:
        dets = all_detections.get(item, [])
        if not dets:
            continue
        color = ITEM_COLORS[item]
        for box, score, label in dets:
            x1, y1, x2, y2 = box
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2 if item == target else 1.2,
                edgecolor=color,
                facecolor="none",
                linestyle="-" if item == target else "--",
            )
            ax.add_patch(rect)
            ax.text(
                x1, max(y1 - 4, 0),
                f"{item}:{score:.2f}",
                color="white", fontsize=8,
                bbox=dict(facecolor=color, alpha=0.85, pad=1, edgecolor="none"),
            )
    ax.set_title(" ".join(title_parts), fontsize=10)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v1_en")
    ap.add_argument("--repo-id", default="minssuung/store_play_v1_en")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/docs/figures/grounding_dino_verification_v2")
    ap.add_argument("--model-id", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--box-threshold", type=float, default=0.20)
    ap.add_argument("--text-threshold", type=float, default=0.15)
    ap.add_argument("--frame-fracs", type=float, nargs="+", default=[0.05, 0.5])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[init] device={device}, model={args.model_id}")
    print(f"[init] thresholds: box={args.box_threshold}, text={args.text_threshold}")
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model_id).to(device)
    model.eval()

    print("[init] loading dataset")
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root)
    episodes = find_first_episode_per_task(ds)
    print(f"[init] picked episodes: {episodes}")

    ep_pd = ds.meta.episodes.to_pandas()
    summary_rows = []

    for target, ep_idx in episodes.items():
        ep_len = int(ep_pd[ep_pd["episode_index"] == ep_idx].iloc[0]["length"])
        for frac in args.frame_fracs:
            local_f = int(frac * ep_len)
            global_idx = frame_global_index(ds, ep_idx, local_f)
            sample = ds[global_idx]
            for cam in CAMERAS:
                pil = chw_float_to_pil(sample[cam])
                cam_short = cam.split(".")[-1]
                tag = f"{target}_{cam_short}_ep{ep_idx}_f{local_f}"

                # 5개 객체 각각 inference
                all_dets = {}
                for item in ITEMS:
                    boxes, scores, labels = detect_one(
                        processor, model, device, pil, item,
                        args.box_threshold, args.text_threshold,
                    )
                    all_dets[item] = list(zip(boxes, scores, labels))

                # 시각화
                fig, ax = plt.subplots(1, 1, figsize=(8, 6))
                draw_panel(ax, pil, target, all_dets)
                fig.suptitle(
                    f"cam={cam_short}  ep{ep_idx} frame {local_f}/{ep_len}  "
                    f"(solid box = target, dashed = other items)",
                    fontsize=9, y=0.98,
                )
                fig.tight_layout()
                out_path = out_dir / f"{tag}.png"
                fig.savefig(out_path, dpi=110, bbox_inches="tight")
                plt.close(fig)

                # summary row
                row = {"target": target, "camera": cam_short, "ep": ep_idx,
                       "frame": local_f, "ep_len": ep_len}
                for item in ITEMS:
                    dets = all_dets[item]
                    row[f"{item}_count"] = len(dets)
                    row[f"{item}_max_score"] = max((s for _, s, _ in dets), default=0.0)
                summary_rows.append(row)

                tgt_n = len(all_dets[target])
                tgt_max = max((s for _, s, _ in all_dets[target]), default=0.0)
                non_target_max = max(
                    (s for it in ITEMS if it != target for _, s, _ in all_dets[it]),
                    default=0.0,
                )
                print(
                    f"  [{target}/{cam_short}] ep{ep_idx} f{local_f}: "
                    f"target_n={tgt_n} target_max={tgt_max:.2f} "
                    f"non_target_max={non_target_max:.2f}"
                )

    # summary markdown
    summary_path = out_dir / "_summary.md"
    lines = ["# Grounding-DINO Step 0 검증 v2 (객체별 inference)", ""]
    lines.append(f"- model: `{args.model_id}`")
    lines.append(f"- box_threshold={args.box_threshold}, text_threshold={args.text_threshold}")
    lines.append(f"- text prompt 형식: `\"a <item>.\"` (객체당 1번 inference)")
    lines.append("")
    lines.append("## target 객체 max confidence")
    header = ["target", "camera", "ep", "frame"] + [f"{i} max" for i in ITEMS]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in summary_rows:
        row_vals = [
            r["target"], r["camera"], str(r["ep"]),
            f"{r['frame']}/{r['ep_len']}",
        ]
        for it in ITEMS:
            v = r[f"{it}_max_score"]
            cell = f"**{v:.2f}**" if it == r["target"] and v > 0 else (f"{v:.2f}" if v > 0 else "-")
            row_vals.append(cell)
        lines.append("| " + " | ".join(row_vals) + " |")

    # aggregate: target detection rate per camera
    lines.append("")
    lines.append("## camera별 target 객체 detection 성공률 (max_score > 0)")
    lines.append("| camera | strawberry | broccoli | grape | kiwi | pineapple |")
    lines.append("|---|---|---|---|---|---|")
    for cam_short in ["top", "wrist_left", "wrist_right"]:
        cells = [cam_short]
        for tgt in ITEMS:
            sub = [r for r in summary_rows if r["target"] == tgt and r["camera"] == cam_short]
            hits = sum(1 for r in sub if r[f"{tgt}_max_score"] > 0)
            cells.append(f"{hits}/{len(sub)}")
        lines.append("| " + " | ".join(cells) + " |")

    summary_path.write_text("\n".join(lines))
    print(f"[done] {len(summary_rows)} images written to {out_dir}")
    print(f"[done] summary: {summary_path}")


if __name__ == "__main__":
    main()
