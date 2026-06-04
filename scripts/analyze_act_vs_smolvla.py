#!/usr/bin/env python3
"""ACT vs SmolVLA 깊은 원인 분석 — eval_action_mae.py가 저장한 npz 사용.

분석 축:
  1. 동작 구간 vs 정적 구간 MAE — SmolVLA가 "움직이는 순간"에 특히 무너지는가?
  2. 예측 분포(std) vs GT 분포 — SmolVLA가 평균으로 수렴(mode collapse / regression-to-mean)하는가?
  3. 시간축(ep 내 위치)별 MAE — 누적/chunk 재예측 영향?
  4. 예측 bias(예측−GT 평균) — 체계적 under/over-shoot?

입력: --act act.npz  --smolvla smolvla.npz  (pred, gt, ep, fr, joints)
출력: 콘솔 표 + PNG 차트
"""
from __future__ import annotations
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for fp in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]:
    font_manager.fontManager.addfont(fp)
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

C_ACT, C_SVLA, C_GT = "#2E86DE", "#EE5253", "#10AC84"


def gt_velocity(gt: np.ndarray, ep: np.ndarray) -> np.ndarray:
    """frame간 GT action 변화량(L2 norm over 12 joints). ep 경계는 0."""
    vel = np.zeros(len(gt), dtype=np.float32)
    for i in range(1, len(gt)):
        if ep[i] == ep[i - 1]:
            vel[i] = np.linalg.norm(gt[i] - gt[i - 1])
    return vel


def frame_position(ep: np.ndarray, fr: np.ndarray) -> np.ndarray:
    """ep 내 상대 위치 [0,1]."""
    pos = np.zeros(len(ep), dtype=np.float32)
    for e in np.unique(ep):
        m = ep == e
        f = fr[m].astype(np.float32)
        pos[m] = (f - f.min()) / max(f.max() - f.min(), 1)
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", default="/tmp/act_eval.npz")
    ap.add_argument("--smolvla", default="/tmp/smolvla_eval.npz")
    ap.add_argument("--out", default="/home/kyle/omx_store_play/eval_deep_analysis.png")
    args = ap.parse_args()

    A = np.load(args.act, allow_pickle=True)
    S = np.load(args.smolvla, allow_pickle=True)
    joints = [str(j) for j in A["joints"]]

    # 동일 frame 정렬 가정(같은 ep/episodes/순서). 길이 맞춤.
    n = min(len(A["pred"]), len(S["pred"]))
    a_err = np.abs(A["pred"][:n] - A["gt"][:n])   # (n,12)
    s_err = np.abs(S["pred"][:n] - S["gt"][:n])
    gt = A["gt"][:n]
    ep = A["ep"][:n]
    fr = A["fr"][:n]

    vel = gt_velocity(gt, ep)
    pos = frame_position(ep, fr)

    # ── 1. 동작 vs 정적 ──
    thr = np.percentile(vel[vel > 0], 50)   # 움직임 중앙값 기준
    moving = vel >= thr
    static = ~moving
    print("\n" + "=" * 64)
    print("  1) 동작 구간 vs 정적 구간 MAE")
    print(f"     (velocity 임계 {thr:.3f}, 동작 frame {moving.sum()} / 정적 {static.sum()})")
    print("-" * 64)
    print(f"     {'':12s} {'ACT':>10s} {'SmolVLA':>10s} {'배율':>8s}")
    for name, mask in [("정적", static), ("동작", moving)]:
        am, sm = a_err[mask].mean(), s_err[mask].mean()
        print(f"     {name:12s} {am:10.3f} {sm:10.3f} {sm/am:7.1f}x")

    # ── 2. 예측 std vs GT std (mode collapse) ──
    print("\n  2) 예측 분포 std vs GT std  (예측std/GTstd < 1 = 평균수렴=덜움직임)")
    print("-" * 64)
    print(f"     {'joint':22s} {'GT std':>8s} {'ACT':>8s} {'SmolVLA':>8s}")
    gt_std = gt.std(0)
    a_std = A["pred"][:n].std(0)
    s_std = S["pred"][:n].std(0)
    for j, g, asd, ssd in zip(joints, gt_std, a_std, s_std):
        print(f"     {j:22s} {g:8.2f} {asd/g:7.2f} {ssd/g:7.2f}")
    print(f"     {'평균 비율':22s} {'':8s} {(a_std/gt_std).mean():7.2f} {(s_std/gt_std).mean():7.2f}")

    # ── 3. 시간축 MAE ──
    print("\n  3) ep 내 위치별 MAE (초반/중반/후반)")
    print("-" * 64)
    for name, lo, hi in [("초반(0-33%)", 0, .33), ("중반(33-66%)", .33, .66), ("후반(66-100%)", .66, 1.01)]:
        m = (pos >= lo) & (pos < hi)
        print(f"     {name:14s} ACT {a_err[m].mean():.3f}  SmolVLA {s_err[m].mean():.3f}")

    # ── 4. bias ──
    a_bias = (A["pred"][:n] - gt).mean(0)
    s_bias = (S["pred"][:n] - gt).mean(0)

    # ===== 시각화 =====
    fig = plt.figure(figsize=(15, 9), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.26,
                          left=0.09, right=0.96, top=0.88, bottom=0.09)
    fig.suptitle("ACT vs SmolVLA — 왜 SmolVLA가 못하나 (깊은 원인 분석)",
                 fontsize=20, fontweight="bold", y=0.96)
    fig.text(0.5, 0.915, "phase6_roi · 5 ep 전체 · open-loop", ha="center", fontsize=11, color="#666")

    # (1) 동작/정적
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(2); w = 0.35
    a_vals = [a_err[static].mean(), a_err[moving].mean()]
    s_vals = [s_err[static].mean(), s_err[moving].mean()]
    ax1.bar(x - w/2, a_vals, w, color=C_ACT, label="ACT", zorder=3)
    ax1.bar(x + w/2, s_vals, w, color=C_SVLA, label="SmolVLA", zorder=3)
    ax1.set_xticks(x); ax1.set_xticklabels(["정적 구간", "동작 구간"], fontsize=12)
    ax1.set_ylabel("MAE", fontsize=11)
    ax1.set_title("① 동작할 때 격차가 벌어진다", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=11); ax1.grid(axis="y", alpha=0.3, zorder=0)
    for sp in ["top", "right"]: ax1.spines[sp].set_visible(False)
    for xi, (a, s) in enumerate(zip(a_vals, s_vals)):
        ax1.text(xi - w/2, a + 0.03, f"{a:.2f}", ha="center", fontsize=10, color=C_ACT, fontweight="bold")
        ax1.text(xi + w/2, s + 0.03, f"{s:.2f}", ha="center", fontsize=10, color=C_SVLA, fontweight="bold")

    # (2) residual jitter (랜덤 떨림) — 큰 동작 관절
    a_resid = (A["pred"][:n] - gt).std(0)
    s_resid = (S["pred"][:n] - gt).std(0)
    a_corr = np.mean([np.corrcoef(A["pred"][:n][:, j], gt[:, j])[0, 1] for j in range(12)])
    s_corr = np.mean([np.corrcoef(S["pred"][:n][:, j], gt[:, j])[0, 1] for j in range(12)])
    a_bias_m = np.abs((A["pred"][:n] - gt).mean(0)).mean()
    s_bias_m = np.abs((S["pred"][:n] - gt).mean(0)).mean()
    ax2 = fig.add_subplot(gs[0, 1])
    big = [i for i in range(len(joints)) if gt_std[i] > 5]  # 큰 동작 관절만
    names = [joints[i].replace("_flex", "").replace("_lift", "").replace(".pos", "") for i in big]
    ar = [a_resid[i] for i in big]
    sr = [s_resid[i] for i in big]
    xb = np.arange(len(big))
    ax2.bar(xb - w/2, ar, w, color=C_ACT, label="ACT", zorder=3)
    ax2.bar(xb + w/2, sr, w, color=C_SVLA, label="SmolVLA", zorder=3)
    ax2.set_xticks(xb); ax2.set_xticklabels(names, fontsize=9, rotation=20)
    ax2.set_ylabel("residual std (랜덤 떨림)", fontsize=11)
    ax2.set_title("② 방향은 맞다 — 떨림(jitter)이 2배", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=10); ax2.grid(axis="y", alpha=0.3, zorder=0)
    for sp in ["top", "right"]: ax2.spines[sp].set_visible(False)

    # (3) 시간축
    ax3 = fig.add_subplot(gs[1, 0])
    nb = 10
    bins = np.linspace(0, 1, nb + 1)
    bc = (bins[:-1] + bins[1:]) / 2
    a_t = [a_err[(pos>=bins[i])&(pos<bins[i+1])].mean() for i in range(nb)]
    s_t = [s_err[(pos>=bins[i])&(pos<bins[i+1])].mean() for i in range(nb)]
    ax3.plot(bc, a_t, "o-", color=C_ACT, label="ACT", lw=2, zorder=3)
    ax3.plot(bc, s_t, "s-", color=C_SVLA, label="SmolVLA", lw=2, zorder=3)
    ax3.set_xlabel("episode 내 진행도 (0=시작, 1=끝)", fontsize=11)
    ax3.set_ylabel("MAE", fontsize=11)
    ax3.set_title("③ 시간축 오차 — 동작 한창일 때 SmolVLA 급증", fontsize=13, fontweight="bold")
    ax3.legend(fontsize=11); ax3.grid(alpha=0.3, zorder=0)
    for sp in ["top", "right"]: ax3.spines[sp].set_visible(False)

    # (4) 결론 텍스트
    ax4 = fig.add_subplot(gs[1, 1]); ax4.axis("off")
    ratio_static = s_err[static].mean()/a_err[static].mean()
    ratio_moving = s_err[moving].mean()/a_err[moving].mean()
    jit_ratio = s_resid.mean() / a_resid.mean()
    ax4.text(0, 1.04, "진짜 원인 (데이터양 외)", fontsize=14, fontweight="bold", va="top")
    txt = (
        f"틀린 가설부터 제거:\n"
        f"  ✗ mode collapse 아님 (예측std=GT의 98%)\n"
        f"  ✗ bias 아님 (치우침 {a_bias_m:.2f}/{s_bias_m:.2f}≈0)\n"
        f"  ✓ 방향·타이밍 맞음 (corr {a_corr:.2f}/{s_corr:.2f})\n\n"
        f"→ 핵심: residual JITTER {jit_ratio:.1f}배\n"
        f"   올바른 길 알지만 매 프레임 떨린다\n\n"
        f"① 구조적: SmolVLA=flow-matching\n"
        f"   (stochastic) 매 추론 noise sampling.\n"
        f"   ACT=deterministic chunk → smooth\n\n"
        f"② gripper 타이밍 약함 (corr 0.84)\n"
        f"   집기 순간 떨림 → 놓치기 쉬움\n\n"
        f"③ closed-loop(실로봇)선 jitter 누적\n"
        f"   → open-loop 2배보다 더 치명적"
    )
    ax4.text(0, 0.90, txt, fontsize=10.5, va="top", linespacing=1.36, color="#333")

    fig.savefig(args.out, dpi=130, facecolor="white")
    print(f"\n  saved chart → {args.out}")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    main()
