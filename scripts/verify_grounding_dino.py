"""Grounding-DINO Step 0 검증.

목적: SmolVLA C1 전처리에 Grounding-DINO를 쓰기 전,
장난감 5종(strawberry, broccoli, grape, kiwi, pineapple)이 우리
데이터셋의 3개 카메라 뷰에서 제대로 detect 되는지 사용자가 눈으로
확인할 수 있게 시각화 이미지를 생성한다.

각 task(=한 객체에 집중된 episode)에서:
  - 시작/중간 프레임 2개를 뽑고
  - top / wrist_left / wrist_right 3개 카메라 각각에서
  - 5개 객체 텍스트를 동시에 prompt에 넣어서 detect
  - bbox + confidence를 컬러 코드로 그려 저장

출력: docs/figures/grounding_dino_verification/<task>_<camera>_<frame_tag>.png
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


def draw_detections(
    pil_img: Image.Image,
    boxes: torch.Tensor,
    labels: list[str],
    scores: torch.Tensor,
    out_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.imshow(pil_img)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    if boxes is not None and len(boxes):
        for box, lbl, sc in zip(boxes.tolist(), labels, scores.tolist()):
            x1, y1, x2, y2 = box
            color = ITEM_COLORS.get(lbl.strip().lower(), "#ffffff")
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor=color, facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                x1, max(y1 - 4, 0),
                f"{lbl}:{sc:.2f}",
                color="white", fontsize=9,
                bbox=dict(facecolor=color, alpha=0.85, pad=1, edgecolor="none"),
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v1_en")
    ap.add_argument("--repo-id", default="minssuung/store_play_v1_en")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/docs/figures/grounding_dino_verification")
    ap.add_argument("--model-id", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--box-threshold", type=float, default=0.25)
    ap.add_argument("--text-threshold", type=float, default=0.20)
    ap.add_argument("--frame-fracs", type=float, nargs="+", default=[0.05, 0.5])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[init] device={device}, model={args.model_id}")
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model_id).to(device)
    model.eval()

    print("[init] loading dataset")
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root)
    episodes = find_first_episode_per_task(ds)
    print(f"[init] picked episodes: {episodes}")

    # Grounding-DINO 텍스트 prompt: 객체들을 마침표로 구분
    text_prompt = ". ".join(ITEMS) + "."
    print(f"[init] text prompt: {text_prompt!r}")

    summary_rows = []
    ep_pd = ds.meta.episodes.to_pandas()

    for target, ep_idx in episodes.items():
        ep_len = int(ep_pd[ep_pd["episode_index"] == ep_idx].iloc[0]["length"])
        for frac in args.frame_fracs:
            local_f = int(frac * ep_len)
            global_idx = frame_global_index(ds, ep_idx, local_f)
            sample = ds[global_idx]
            for cam in CAMERAS:
                pil = chw_float_to_pil(sample[cam])
                inputs = processor(images=pil, text=text_prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                results = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=args.box_threshold,
                    text_threshold=args.text_threshold,
                    target_sizes=[pil.size[::-1]],  # (h, w)
                )[0]
                boxes = results["boxes"].cpu()
                scores = results["scores"].cpu()
                labels = results.get("text_labels") or results.get("labels")
                if isinstance(labels, torch.Tensor):
                    labels = labels.tolist()

                cam_short = cam.split(".")[-1]
                tag = f"{target}_{cam_short}_ep{ep_idx}_f{local_f}"
                title = f"target={target}  cam={cam_short}  ep{ep_idx} frame {local_f}/{ep_len}"
                out_path = out_dir / f"{tag}.png"
                draw_detections(pil, boxes, labels, scores, out_path, title)

                target_hits = [
                    (lbl, sc.item())
                    for lbl, sc in zip(labels, scores)
                    if target in str(lbl).strip().lower()
                ]
                summary_rows.append({
                    "target": target,
                    "camera": cam_short,
                    "ep": ep_idx,
                    "frame": local_f,
                    "ep_len": ep_len,
                    "num_detections": int(len(boxes)),
                    "target_hits": target_hits,
                    "all_labels": [str(l) for l in labels],
                })
                print(
                    f"  [{target}/{cam_short}] ep{ep_idx} f{local_f}: "
                    f"{len(boxes)} dets, target hits={target_hits}"
                )

    summary_path = out_dir / "_summary.md"
    lines = ["# Grounding-DINO Step 0 검증 결과", ""]
    lines.append(f"- model: `{args.model_id}`")
    lines.append(f"- box_threshold={args.box_threshold}, text_threshold={args.text_threshold}")
    lines.append(f"- text prompt: `{text_prompt}`")
    lines.append("")
    lines.append("| target | camera | ep | frame | #dets | target hits |")
    lines.append("|---|---|---|---|---|---|")
    for r in summary_rows:
        hits = ", ".join(f"{l}:{s:.2f}" for l, s in r["target_hits"]) or "(none)"
        lines.append(
            f"| {r['target']} | {r['camera']} | {r['ep']} | "
            f"{r['frame']}/{r['ep_len']} | {r['num_detections']} | {hits} |"
        )
    summary_path.write_text("\n".join(lines))
    print(f"[done] {len(summary_rows)} images written to {out_dir}")
    print(f"[done] summary: {summary_path}")


if __name__ == "__main__":
    main()
