"""OWLv2 zero-shot detection 검증 (v4).

Grounding-DINO와 다른 아키텍처 (CLIP 기반 contrastive).
OWLv2는 텍스트 query를 list로 받음 → 객체별 따로 inference 안 해도 라벨 섞임 없음.

출력: docs/figures/grounding_dino_verification_v4_owlv2/<task>_<camera>_<frame_tag>.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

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
        out[short] = int(matches.iloc[0]["episode_index"])
    return out


def frame_global_index(ds: LeRobotDataset, episode_index: int, frame_index: int) -> int:
    ep_pd = ds.meta.episodes.to_pandas()
    row = ep_pd[ep_pd["episode_index"] == episode_index].iloc[0]
    return int(row["dataset_from_index"]) + frame_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v1_en")
    ap.add_argument("--repo-id", default="minssuung/store_play_v1_en")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/docs/figures/grounding_dino_verification_v4_owlv2")
    ap.add_argument("--model-id", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--threshold", type=float, default=0.10)
    ap.add_argument("--frame-fracs", type=float, nargs="+", default=[0.05, 0.5])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[init] device={device}, model={args.model_id}")
    processor = Owlv2Processor.from_pretrained(args.model_id)
    model = Owlv2ForObjectDetection.from_pretrained(args.model_id).to(device)
    model.eval()

    ds = LeRobotDataset(args.repo_id, root=args.dataset_root)
    episodes = find_first_episode_per_task(ds)
    print(f"[init] picked episodes: {episodes}")

    ep_pd = ds.meta.episodes.to_pandas()
    # OWLv2: 텍스트 query를 list of lists (batch dim). 단일 이미지: [["a photo of a strawberry", ...]]
    text_queries = [f"a photo of a {it}" for it in ITEMS]
    print(f"[init] text queries: {text_queries}")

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

                inputs = processor(
                    text=[text_queries], images=pil, return_tensors="pt"
                ).to(device)
                with torch.no_grad():
                    outputs = model(**inputs)

                target_sizes = torch.tensor([pil.size[::-1]]).to(device)
                results = processor.post_process_grounded_object_detection(
                    outputs=outputs, threshold=args.threshold,
                    target_sizes=target_sizes, text_labels=[text_queries],
                )[0]
                boxes = results["boxes"].cpu().tolist()
                scores = results["scores"].cpu().tolist()
                # OWLv2: results["labels"] = int indices into text_queries
                label_idx = results["labels"].cpu().tolist()
                labels = [text_queries[i] for i in label_idx]
                item_labels = [ITEMS[i] for i in label_idx]

                # group by item
                all_dets = {it: [] for it in ITEMS}
                for box, score, it in zip(boxes, scores, item_labels):
                    all_dets[it].append((box, score))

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
                        ax.text(
                            x1, max(y1 - 4, 0),
                            f"{item}:{score:.2f}",
                            color="white", fontsize=8,
                            bbox=dict(facecolor=color, alpha=0.85, pad=1, edgecolor="none"),
                        )
                ax.set_title(
                    f"target={target}  cam={cam_short}  ep{ep_idx} frame {local_f}/{ep_len} "
                    f"(solid=target, dashed=others)",
                    fontsize=9,
                )
                ax.axis("off")
                fig.tight_layout()
                fig.savefig(out_dir / f"{tag}.png", dpi=110, bbox_inches="tight")
                plt.close(fig)

                # summary row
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
                print(
                    f"  [{target}/{cam_short}] ep{ep_idx} f{local_f}: "
                    f"target_n={len(all_dets[target])} target_max={tgt_max:.2f} "
                    f"non_target_max={non_target_max:.2f}"
                )

    summary_path = out_dir / "_summary.md"
    lines = ["# OWLv2 검증 결과", ""]
    lines.append(f"- model: `{args.model_id}`")
    lines.append(f"- threshold={args.threshold}")
    lines.append(f"- queries: `{text_queries}`")
    lines.append("")
    lines.append("## target 객체 max confidence")
    header = ["target", "camera", "ep", "frame"] + [f"{i} max" for i in ITEMS]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in summary_rows:
        row_vals = [r["target"], r["camera"], str(r["ep"]), f"{r['frame']}/{r['ep_len']}"]
        for it in ITEMS:
            v = r[f"{it}_max_score"]
            cell = f"**{v:.2f}**" if it == r["target"] and v > 0 else (f"{v:.2f}" if v > 0 else "-")
            row_vals.append(cell)
        lines.append("| " + " | ".join(row_vals) + " |")

    lines.append("")
    lines.append("## camera별 target detection 성공률 (max_score > 0)")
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
    print(f"[done] {len(summary_rows)} images → {out_dir}")
    print(f"[done] summary: {summary_path}")


if __name__ == "__main__":
    main()
