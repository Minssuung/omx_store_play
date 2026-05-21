"""사용자 라벨(ground truth) vs 모델 예측 비교 검증.

IoU 기반 매칭:
  - TP: 같은 클래스 + IoU >= 0.5
  - FP (모델만): 사용자 라벨에 매칭 없는 모델 박스
  - FN (사용자만): 모델 예측에 매칭 없는 사용자 박스
  - 클래스 mismatch: 위치 매칭되지만 클래스 다름

출력:
  - 종합 통계 (per class P/R + class confusion)
  - overlay PNG: 사용자(점선) + 모델(실선) 박스 비교
  - 큰 차이 있는 이미지 목록 (사용자 확인 우선순위)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
CLASS_COLORS = {
    "strawberry": "#e63946",
    "broccoli": "#2a9d8f",
    "grape": "#7209b7",
    "kiwi": "#90be6d",
    "pineapple": "#f9c74f",
}


def read_yolo(p: Path, W: int, H: int):
    out = []
    if not p.exists():
        return out
    for ln in p.read_text().splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = parts
        cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        out.append((int(cls), cx - w/2, cy - h/2, cx + w/2, cy + h/2))
    return out


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    aa = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    bb = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def match_boxes(user_boxes, model_boxes, iou_thr=0.5):
    """returns: list of (user_idx, model_idx) matched, unmatched_user, unmatched_model.

    Greedy matching by IoU regardless of class — 클래스 mismatch 검출 위해.
    """
    pairs = []
    for ui, ub in enumerate(user_boxes):
        for mi, mb in enumerate(model_boxes):
            iou_val = iou(ub[1:], mb[1:])
            if iou_val >= iou_thr:
                pairs.append((iou_val, ui, mi))
    pairs.sort(reverse=True)
    used_u, used_m = set(), set()
    matched = []
    for iou_val, ui, mi in pairs:
        if ui in used_u or mi in used_m:
            continue
        used_u.add(ui)
        used_m.add(mi)
        matched.append((ui, mi))
    unmatched_u = [i for i in range(len(user_boxes)) if i not in used_u]
    unmatched_m = [i for i in range(len(model_boxes)) if i not in used_m]
    return matched, unmatched_u, unmatched_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt")
    ap.add_argument("--images-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1/images")
    ap.add_argument("--user-labels-dir", default="/home/kyle/omx_store_play/datasets/labeling/yolo_v1/labels_round3_backup_user_gt")
    ap.add_argument("--out-dir", default="/home/kyle/omx_store_play/docs/figures/round4_user_vs_model")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--top-diff", type=int, default=20, help="가장 차이 큰 N장만 PNG 생성")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = Path(args.images_dir)
    user_dir = Path(args.user_labels_dir)

    print(f"[init] loading model: {args.weights}")
    model = YOLO(args.weights)
    img_paths = sorted(images_dir.glob("*.jpg"))
    print(f"[init] {len(img_paths)} images")

    # 통계 집계
    tp_per_cls = defaultdict(int)
    fp_per_cls = defaultdict(int)
    fn_per_cls = defaultdict(int)
    cls_confusion = defaultdict(int)  # (user_cls, model_cls) when class mismatch

    per_image_diff = []  # (n_diff, img_path, user_boxes, model_boxes, matched, fp_idx, fn_idx)

    for img_path in img_paths:
        with Image.open(img_path) as im:
            W, H = im.size
        user_boxes = read_yolo(user_dir / f"{img_path.stem}.txt", W, H)
        results = model.predict(str(img_path), conf=args.conf, iou=0.5, verbose=False)
        r = results[0]
        if r.boxes is not None and len(r.boxes):
            mb_xyxy = r.boxes.xyxy.cpu().numpy().tolist()
            mb_cls = r.boxes.cls.cpu().numpy().astype(int).tolist()
            model_boxes = [(c, *b) for c, b in zip(mb_cls, mb_xyxy)]
        else:
            model_boxes = []

        matched, unmatched_u, unmatched_m = match_boxes(user_boxes, model_boxes, args.iou_thr)

        for ui, mi in matched:
            ucls, mcls = user_boxes[ui][0], model_boxes[mi][0]
            if ucls == mcls:
                tp_per_cls[CLASSES[ucls]] += 1
            else:
                cls_confusion[(CLASSES[ucls], CLASSES[mcls])] += 1
                # 클래스 mismatch는 user 입장 FN, model 입장 FP로 카운트
                fn_per_cls[CLASSES[ucls]] += 1
                fp_per_cls[CLASSES[mcls]] += 1

        for ui in unmatched_u:
            fn_per_cls[CLASSES[user_boxes[ui][0]]] += 1
        for mi in unmatched_m:
            fp_per_cls[CLASSES[model_boxes[mi][0]]] += 1

        n_diff = len(unmatched_u) + len(unmatched_m) + sum(
            1 for ui, mi in matched if user_boxes[ui][0] != model_boxes[mi][0]
        )
        per_image_diff.append((n_diff, img_path, user_boxes, model_boxes,
                               matched, unmatched_m, unmatched_u))

    # 통계
    print("\n=== per-class P / R (사용자 라벨 = GT) ===")
    print(f"{'class':<12}  {'TP':>5} {'FP':>5} {'FN':>5}  {'P':>6}  {'R':>6}")
    overall_tp = overall_fp = overall_fn = 0
    for c in CLASSES:
        tp, fp, fn = tp_per_cls[c], fp_per_cls[c], fn_per_cls[c]
        overall_tp += tp; overall_fp += fp; overall_fn += fn
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        print(f"{c:<12}  {tp:>5} {fp:>5} {fn:>5}  {p:>6.3f}  {r:>6.3f}")
    p = overall_tp / (overall_tp + overall_fp) if (overall_tp + overall_fp) > 0 else 0
    r = overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) > 0 else 0
    print(f"{'OVERALL':<12}  {overall_tp:>5} {overall_fp:>5} {overall_fn:>5}  {p:>6.3f}  {r:>6.3f}")

    if cls_confusion:
        print("\n=== class confusion (사용자 GT → 모델 예측) ===")
        for (uc, mc), n in sorted(cls_confusion.items(), key=lambda x: -x[1]):
            print(f"  {uc} → {mc}: {n}")

    # 가장 차이 큰 이미지 TOP-N PNG
    per_image_diff.sort(reverse=True)
    print(f"\n=== TOP {args.top_diff} 차이 큰 이미지 PNG 생성 ===")
    for rank, (nd, img_path, ub, mb, matched, fp_idx, fn_idx) in enumerate(per_image_diff[: args.top_diff], 1):
        if nd == 0:
            break
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.imshow(Image.open(img_path))

        for ui, b in enumerate(ub):
            cls, x1, y1, x2, y2 = b
            cname = CLASSES[cls]
            color = CLASS_COLORS[cname]
            is_fn = ui in fn_idx
            ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                           linewidth=2.5 if is_fn else 1.5,
                                           edgecolor=color, facecolor="none",
                                           linestyle=":"))
            ax.text(x1, max(y1-3, 0), f"GT:{cname}" + (" *FN*" if is_fn else ""),
                    color="white", fontsize=8,
                    bbox=dict(facecolor=color, alpha=0.85, pad=1, edgecolor="none"))

        for mi, b in enumerate(mb):
            cls, x1, y1, x2, y2 = b
            cname = CLASSES[cls]
            color = CLASS_COLORS[cname]
            is_fp = mi in fp_idx
            ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                           linewidth=2.5 if is_fp else 1.5,
                                           edgecolor=color, facecolor="none",
                                           linestyle="-"))
            ax.text(x2 - 80, max(y1-3, 0), f"M:{cname}" + (" *FP*" if is_fp else ""),
                    color="white", fontsize=8,
                    bbox=dict(facecolor=color, alpha=0.85, pad=1, edgecolor="none"))

        ax.set_title(f"#{rank} diff={nd} — {img_path.name}\n"
                     f"dotted=user GT, solid=model, FN/FP 두꺼움",
                     fontsize=10)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"diff{nd:02d}_rank{rank:02d}_{img_path.stem}.png",
                    dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"  #{rank} ({nd} diffs): {img_path.name}")

    summary = {
        "model": str(args.weights),
        "conf": args.conf,
        "iou_thr": args.iou_thr,
        "overall": {"tp": overall_tp, "fp": overall_fp, "fn": overall_fn,
                     "precision": round(p, 4), "recall": round(r, 4)},
        "per_class": {c: {"tp": tp_per_cls[c], "fp": fp_per_cls[c], "fn": fn_per_cls[c]}
                      for c in CLASSES},
        "class_confusion": {f"{uc}->{mc}": n for (uc, mc), n in cls_confusion.items()},
        "n_images_with_diff": sum(1 for nd, *_ in per_image_diff if nd > 0),
    }
    (out_dir / "_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[done] summary → {out_dir / '_summary.json'}")
    print(f"[done] PNG → {out_dir}")


if __name__ == "__main__":
    main()
