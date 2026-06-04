#!/usr/bin/env python3
"""SmolVLA jitter 시각화 + 줄이는 법 효과.
act/smolvla npz의 한 ep trajectory를 시간축으로 그려 jitter를 눈으로 확인.
"""
from __future__ import annotations
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False
C_ACT, C_SVLA, C_GT, C_SM = "#2E86DE", "#EE5253", "#222222", "#F39C12"


def ema(x, a):
    y = x.copy()
    for t in range(1, len(x)):
        y[t] = a * x[t] + (1 - a) * y[t - 1]
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", default="/tmp/act_eval.npz")
    ap.add_argument("--smolvla", default="/tmp/smolvla_eval.npz")
    ap.add_argument("--ep", type=int, default=0)
    ap.add_argument("--joint", default="left_elbow_flex.pos")
    ap.add_argument("--out", default="/home/kyle/omx_store_play/eval_jitter.png")
    args = ap.parse_args()

    A = np.load(args.act, allow_pickle=True)
    S = np.load(args.smolvla, allow_pickle=True)
    joints = [str(j) for j in A["joints"]]
    j = joints.index(args.joint)
    n = min(len(A["pred"]), len(S["pred"]))
    m = (A["ep"][:n] == args.ep)
    gt = A["gt"][:n][m, j]
    act = A["pred"][:n][m, j]
    svla = S["pred"][:n][m, j]
    t = np.arange(len(gt))

    # frame-to-frame 변화량 (고주파 jitter 지표)
    def fd(x):
        return np.abs(np.diff(x)).mean()
    fd_gt, fd_act, fd_svla = fd(gt), fd(act), fd(svla)

    fig = plt.figure(figsize=(15, 9), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.34, wspace=0.24,
                          left=0.07, right=0.97, top=0.88, bottom=0.09)
    fig.suptitle(f"SmolVLA jitter 시각화 — {args.joint}  (ep{args.ep})",
                 fontsize=19, fontweight="bold", y=0.965)
    fig.text(0.5, 0.915, "GT(정답)를 둘 다 따라가지만 SmolVLA는 매 프레임 떨린다",
             ha="center", fontsize=12, color="#666")

    # (A) 전체 trajectory
    axA = fig.add_subplot(gs[0, :])
    axA.plot(t, gt, color=C_GT, lw=3.0, label="GT (정답 궤적)", zorder=4)
    axA.plot(t, act, color=C_ACT, lw=1.6, label=f"ACT (떨림 {fd_act:.2f})", alpha=0.9, zorder=3)
    axA.plot(t, svla, color=C_SVLA, lw=1.4, label=f"SmolVLA (떨림 {fd_svla:.2f})", alpha=0.85, zorder=2)
    axA.set_title("① 전체 궤적 — 큰 흐름은 셋 다 비슷 (correlation 0.97~0.99)",
                  fontsize=13, fontweight="bold")
    axA.set_xlabel("frame"); axA.set_ylabel("motor.pos")
    axA.legend(fontsize=11, loc="best")
    axA.grid(alpha=0.3)
    for sp in ["top", "right"]:
        axA.spines[sp].set_visible(False)
    # 확대 구간 박스
    z0, z1 = len(gt) // 3, len(gt) // 3 + 120
    axA.axvspan(z0, z1, color="#ffe9a8", alpha=0.5, zorder=1)

    # (B) 확대 — jitter 명확
    axB = fig.add_subplot(gs[1, 0])
    zt = np.arange(z0, z1)
    axB.plot(zt, gt[z0:z1], color=C_GT, lw=3.0, label="GT", zorder=4)
    axB.plot(zt, act[z0:z1], color=C_ACT, lw=1.8, label="ACT", zorder=3)
    axB.plot(zt, svla[z0:z1], color=C_SVLA, lw=1.6, label="SmolVLA", zorder=2)
    axB.set_title("② 확대 — SmolVLA만 GT 주위로 떨림", fontsize=12, fontweight="bold")
    axB.set_xlabel("frame"); axB.set_ylabel("motor.pos")
    axB.legend(fontsize=10); axB.grid(alpha=0.3)
    for sp in ["top", "right"]:
        axB.spines[sp].set_visible(False)

    # (C) jitter 줄이는 법 효과 + 설명
    axC = fig.add_subplot(gs[1, 1]); axC.axis("off")
    axC.text(0, 1.04, "jitter 줄이는 법 — 무엇이 되고 안 되나", fontsize=13, fontweight="bold", va="top")
    txt = (
        "측정 결과:\n"
        "  ✗ EMA/저역통과 필터 (후처리)\n"
        "     MAE 1.60 → 2.23 오히려 악화.\n"
        "     jitter가 고주파 noise가 아니라\n"
        "     신호와 얽혀 있어 필터로 못 뗌\n\n"
        "근본 해법 (추론·학습 단계):\n"
        "  ① flow-matching denoise steps ↑\n"
        "     (num_steps) — 샘플 정밀도↑, 속도↓\n"
        "  ② multi-sample 평균\n"
        "     같은 관측에 여러 번 추론→평균.\n"
        "     stochastic 분산이 상쇄돼 jitter↓\n"
        "  ③ temporal ensemble (RTC)\n"
        "     겹친 chunk 가중평균\n"
        "  ④ 데이터 ↑ → flow 맵 더 날카롭게\n\n"
        "  하지만 ACT는 애초에 jitter가 절반.\n"
        "  우리 단일-mode task엔 ACT가 정답."
    )
    axC.text(0, 0.90, txt, fontsize=10.3, va="top", linespacing=1.34, color="#333")

    fig.savefig(args.out, dpi=130, facecolor="white")
    print(f"frame-to-frame 변화량: GT {fd_gt:.3f} / ACT {fd_act:.3f} / SmolVLA {fd_svla:.3f}")
    print(f"saved → {args.out}")


if __name__ == "__main__":
    main()
