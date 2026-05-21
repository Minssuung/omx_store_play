"""SAM3 텍스트 prompt 검증 — 5장 우선 테스트.

SAM2와 달리 SAM3는 텍스트 prompt를 직접 받아 모든 instance segment.
우리 5클래스 텍스트로 호출 → bbox + mask + 클래스 라벨까지 한 번에.

낙관적 시나리오: 라벨링 거의 자동 + C1 자체에 SAM3 사용 가능.

출력: docs/figures/sam3_verification/<task>_<camera>_<frame>.png + _summary.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from ultralytics.models.sam import SAM3SemanticPredictor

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
    ap.add_argument("--weights", default="/home/kyle/omx_store_play/SAM3/sam3/sam3.pt")
    ap.add_argument("--dataset-root", default="/home/kyle/omx_store_play/datasets/store_play_v1_en")
    ap.add_argument("--repo-id", default="minssuung/store_play_v1_en")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/docs/figures/sam3_verification")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--cameras", nargs="+", default=["observation.images.top"])
    ap.add_argument("--frame-frac", type=float, default=0.05)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir = out_dir / "tmp_images"
    workdir.mkdir(parents=True, exist_ok=True)

    print(f"[init] loading SAM3 from {args.weights}")
    overrides = dict(
        conf=args.conf, task="segment", mode="predict",
        model=args.weights, half=True, save=False, verbose=False,
    )
    predictor = SAM3SemanticPredictor(overrides=overrides)
    print(f"[init] SAM3 ready")

    print(f"[init] loading dataset")
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root)
    episodes = find_first_episode_per_task(ds)
    print(f"[init] picked episodes: {episodes}")
    ep_pd = ds.meta.episodes.to_pandas()

    summary_rows = []

    for target, ep_idx in episodes.items():
        ep_len = int(ep_pd[ep_pd["episode_index"] == ep_idx].iloc[0]["length"])
        local_f = int(args.frame_frac * ep_len)
        sample = ds[frame_global_index(ds, ep_idx, local_f)]

        for cam in args.cameras:
            pil = chw_float_to_pil(sample[cam])
            cam_short = cam.split(".")[-1]
            # SAM3SemanticPredictor expects image via set_image with path or numpy
            tmp_path = workdir / f"{target}_{cam_short}_ep{ep_idx}_f{local_f}.jpg"
            pil.save(tmp_path, quality=92)

            predictor.set_image(str(tmp_path))
            results = predictor(text=ITEMS)
            r = results[0]

            # results 추출 — boxes, masks, cls, conf
            if r.boxes is not None and len(r.boxes):
                boxes = r.boxes.xyxy.cpu().numpy()
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)
                scores = r.boxes.conf.cpu().numpy()
            else:
                boxes, cls_ids, scores = [], [], []

            # 모델이 반환하는 names: dict 또는 list 둘 다 대응
            names = r.names if hasattr(r, "names") else None

            def lookup_label(cid: int):
                if names is None:
                    return ITEMS[cid] if cid < len(ITEMS) else str(cid)
                if isinstance(names, dict):
                    return names.get(cid, str(cid))
                # list
                return names[cid] if cid < len(names) else str(cid)

            all_dets = {it: [] for it in ITEMS}
            for box, cid, sc in zip(boxes, cls_ids, scores):
                label = lookup_label(int(cid))
                # label은 "strawberry" 등이어야 함
                key = None
                for it in ITEMS:
                    if it in str(label).lower():
                        key = it
                        break
                if key:
                    all_dets[key].append((box.tolist(), float(sc)))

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
            ax.set_title(f"SAM3  target={target}  cam={cam_short}  ep{ep_idx} f{local_f}",
                         fontsize=10)
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / f"{target}_{cam_short}_ep{ep_idx}_f{local_f}.png",
                        dpi=110, bbox_inches="tight")
            plt.close(fig)

            row = {"target": target, "camera": cam_short, "ep": ep_idx, "frame": local_f}
            for it in ITEMS:
                row[f"{it}_count"] = len(all_dets[it])
                row[f"{it}_max_score"] = max((s for _, s in all_dets[it]), default=0.0)
            summary_rows.append(row)

            tgt_max = max((s for _, s in all_dets[target]), default=0.0)
            non_target_max = max(
                (s for it in ITEMS if it != target for _, s in all_dets[it]),
                default=0.0,
            )
            print(f"  [{target}/{cam_short}] f{local_f}: "
                  f"target_n={len(all_dets[target])} target_max={tgt_max:.2f} "
                  f"non_target_max={non_target_max:.2f}")

    # summary
    summary_path = out_dir / "_summary.md"
    lines = ["# SAM3 (text prompt) 검증 결과", ""]
    lines.append(f"- weights: `{args.weights}`")
    lines.append(f"- conf: {args.conf}, cameras: {args.cameras}")
    lines.append("")
    lines.append("## target 객체 max confidence")
    header = ["target", "camera", "ep", "frame"] + [f"{i} max" for i in ITEMS]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    tgt_win = 0
    for r in summary_rows:
        row_vals = [r["target"], r["camera"], str(r["ep"]), str(r["frame"])]
        for it in ITEMS:
            v = r[f"{it}_max_score"]
            cell = f"**{v:.2f}**" if it == r["target"] and v > 0 else (f"{v:.2f}" if v > 0 else "-")
            row_vals.append(cell)
        lines.append("| " + " | ".join(row_vals) + " |")
        non_tgt = max((r[f"{it}_max_score"] for it in ITEMS if it != r["target"]), default=0.0)
        if r[f"{r['target']}_max_score"] > non_tgt and r[f"{r['target']}_max_score"] > 0:
            tgt_win += 1

    lines.append("")
    lines.append(f"## 종합 — target > non-target: **{tgt_win}/{len(summary_rows)}**")
    summary_path.write_text("\n".join(lines))
    print(f"[done] {len(summary_rows)} images → {out_dir}")
    print(f"[done] target>non-target: {tgt_win}/{len(summary_rows)}")


if __name__ == "__main__":
    main()
