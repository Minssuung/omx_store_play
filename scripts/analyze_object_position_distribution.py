"""객체 위치 분포 분석 — shortcut learning 가설 검증.

각 task별 객체 bbox center 분포가 좁으면 모델이 vision 안 보고
"task=strawberry → 보통 (x, y)에서 잡음"으로 학습했을 가능성 큼.

분포 좁음 (std 작음): shortcut learning 가능
분포 넓음: shortcut 불가, vision 활용 필수

측정:
1. 각 class별 bbox center (cx, cy) 분포
2. std (좁을수록 shortcut 가능)
3. class별 분포 overlap (서로 다른 class가 같은 위치면 vision 필요)
4. 시각화: scatter plot

Top + Wrist 둘 다.
"""

from __future__ import annotations
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["strawberry", "broccoli", "grape", "kiwi", "pineapple"]
COLORS = {"strawberry":"#e63946", "broccoli":"#2a9d8f", "grape":"#7209b7",
           "kiwi":"#90be6d", "pineapple":"#f9c74f"}
ANNO_TOP = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_top.parquet"
ANNO_WRIST = "/home/kyle/omx_store_play/datasets/store_play_v1_en/meta/auto_annotations_wrist_right.parquet"
OUT_DIR = Path("/home/kyle/omx_store_play/docs/figures/object_position_dist")


def analyze(df, view_name):
    """class별 bbox center 분포 통계."""
    print(f"\n{'='*60}\n[{view_name}]\n{'='*60}")
    centers = {}
    for cls in CLASSES:
        sub = df.filter(pl.col(f"bbox_{cls}").is_not_null())
        if sub.height == 0:
            centers[cls] = None
            continue
        bb = np.array(sub[f"bbox_{cls}"].to_list())  # (N, 4)
        cx = (bb[:, 0] + bb[:, 2]) / 2
        cy = (bb[:, 1] + bb[:, 3]) / 2
        w = bb[:, 2] - bb[:, 0]
        h = bb[:, 3] - bb[:, 1]
        centers[cls] = {"cx": cx, "cy": cy, "w": w, "h": h,
                        "n": len(cx),
                        "cx_mean": cx.mean(), "cx_std": cx.std(),
                        "cy_mean": cy.mean(), "cy_std": cy.std()}
        print(f"  {cls:<12} n={len(cx):>6}  "
              f"cx={cx.mean():.3f}±{cx.std():.3f}  "
              f"cy={cy.mean():.3f}±{cy.std():.3f}  "
              f"size={w.mean():.3f}×{h.mean():.3f}")
    return centers


def overlap_analysis(centers, view_name):
    """class 간 위치 overlap — 두 class의 1σ 영역이 얼마나 겹치나."""
    print(f"\n[overlap {view_name}] 1σ 영역 거리 (μ_A - μ_B의 정규화 distance)")
    print(f"{'A → B':<25}  {'norm dist':>10}  {'overlap?':>10}")
    for a in CLASSES:
        if centers[a] is None: continue
        for b in CLASSES:
            if b <= a or centers[b] is None: continue
            ca, cb = centers[a], centers[b]
            # Mahalanobis-like distance using means and stds
            dx = (ca["cx_mean"] - cb["cx_mean"])
            dy = (ca["cy_mean"] - cb["cy_mean"])
            sx = np.sqrt(ca["cx_std"]**2 + cb["cx_std"]**2) + 1e-6
            sy = np.sqrt(ca["cy_std"]**2 + cb["cy_std"]**2) + 1e-6
            d = np.sqrt((dx/sx)**2 + (dy/sy)**2)
            overlap = "겹침 큼" if d < 1 else "약간 겹침" if d < 2 else "분리"
            print(f"  {a:<10} ↔ {b:<10}  {d:>10.2f}  {overlap:>10}")


def shortcut_assessment(centers, view_name):
    """Shortcut learning 가능성 평가.

    조건:
    - std 작음 (각 class가 같은 위치)
    - class간 거리 큼 (다른 class와 잘 구분됨)
    → 둘 다 만족하면 vision 없이도 위치 stereotype으로 grounding 가능
    """
    print(f"\n[shortcut assessment {view_name}]")
    avg_std = np.mean([np.sqrt(centers[c]["cx_std"]**2 + centers[c]["cy_std"]**2)
                        for c in CLASSES if centers[c] is not None])

    # class간 평균 거리
    pairs = []
    for a in CLASSES:
        if centers[a] is None: continue
        for b in CLASSES:
            if b <= a or centers[b] is None: continue
            dx = centers[a]["cx_mean"] - centers[b]["cx_mean"]
            dy = centers[a]["cy_mean"] - centers[b]["cy_mean"]
            pairs.append(np.sqrt(dx**2 + dy**2))
    avg_pair_dist = np.mean(pairs)
    ratio = avg_pair_dist / (avg_std + 1e-6)

    print(f"  Class 내 평균 std: {avg_std:.3f}")
    print(f"  Class 간 평균 거리: {avg_pair_dist:.3f}")
    print(f"  ratio (class간 / class내): {ratio:.2f}")
    if ratio > 3:
        print(f"  → Shortcut 가능 큼: class간 거리가 class내 분산보다 {ratio:.1f}× 큼")
        print(f"     vision 없이도 task만 알면 위치 stereotype으로 60% 이상 가능")
    elif ratio > 1.5:
        print(f"  → Shortcut 일부 가능: ratio {ratio:.1f}. 위치 stereotype + vision 보조")
    else:
        print(f"  → Shortcut 어려움: ratio {ratio:.1f}. vision 필수 (위치 다양함)")
    return avg_std, avg_pair_dist, ratio


def visualize(centers, view_name, out_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for cls in CLASSES:
        c = centers[cls]
        if c is None: continue
        ax.scatter(c["cx"], c["cy"], s=4, alpha=0.2, c=COLORS[cls], label=cls)
        # mean as larger dot
        ax.scatter([c["cx_mean"]], [c["cy_mean"]], s=200, c=COLORS[cls],
                    edgecolor="black", lw=1.5, zorder=10)
        # 1σ ellipse approximation
        from matplotlib.patches import Ellipse
        ax.add_patch(Ellipse((c["cx_mean"], c["cy_mean"]),
                              2*c["cx_std"], 2*c["cy_std"],
                              fill=False, edgecolor=COLORS[cls], lw=2))
    ax.set_xlim(0, 1); ax.set_ylim(1, 0)  # image coord (y inverted)
    ax.set_xlabel("bbox center x (normalized)")
    ax.set_ylabel("bbox center y (normalized)")
    ax.set_title(f"Object position distribution — {view_name}\n"
                 "dots=samples, large dots=mean, ellipse=1σ")
    ax.legend(markerscale=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_top = pl.read_parquet(ANNO_TOP)
    df_wrist = pl.read_parquet(ANNO_WRIST)

    centers_top = analyze(df_top, "TOP view")
    overlap_analysis(centers_top, "TOP")
    shortcut_assessment(centers_top, "TOP")

    centers_wrist = analyze(df_wrist, "WRIST_RIGHT view")
    overlap_analysis(centers_wrist, "WRIST_RIGHT")
    shortcut_assessment(centers_wrist, "WRIST_RIGHT")

    visualize(centers_top, "TOP", OUT_DIR / "top.png")
    visualize(centers_wrist, "WRIST_RIGHT", OUT_DIR / "wrist_right.png")
    print(f"\n[viz] saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
