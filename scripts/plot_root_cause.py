#!/usr/bin/env python3
"""ACT vs SmolVLA MAE 진짜 원인 — chunk staleness 분해 종합 차트."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_manager.fontManager.addfont("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False
C_ACT, C_SVLA = "#2E86DE", "#EE5253"

# 5ep 전체 staleness sweep
nas = [1, 10, 30, 50, 100]
act = [0.534, 0.527, 0.578, 0.593, 0.709]
svla = [0.571, 0.833, 1.243, 1.619, 1.555]
# SmolVLA multi-sample (ep0,1 100f, n=1)
Ns = [1, 2, 4, 8]
ms_mae = [0.405, 0.380, 0.367, 0.357]
ms_jit = [0.287, 0.229, 0.182, 0.149]

fig = plt.figure(figsize=(15, 9.2), facecolor="white")
gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.26,
                      left=0.08, right=0.96, top=0.87, bottom=0.09)
fig.suptitle("MAE의 진짜 원인 — '모델이 못해서'가 아니라 'chunk가 썩어서'",
             fontsize=19, fontweight="bold", y=0.96)
fig.text(0.5, 0.915,
         "phase6_roi · 5 ep 전체 · open-loop · n_action_steps = 한 번 예측한 chunk를 몇 스텝 재사용하나",
         ha="center", fontsize=11, color="#666")

# (A) staleness 곡선 — 메인
axA = fig.add_subplot(gs[0, :])
axA.plot(nas, act, "o-", color=C_ACT, lw=2.5, ms=8, label="ACT", zorder=3)
axA.plot(nas, svla, "s-", color=C_SVLA, lw=2.5, ms=8, label="SmolVLA", zorder=3)
axA.set_xlabel("n_action_steps (chunk 재사용 스텝 — 클수록 오래된 관측 사용)", fontsize=12)
axA.set_ylabel("MAE (motor.pos)", fontsize=12)
axA.set_title("① chunk staleness 곡선 — ACT는 평평, SmolVLA는 급상승", fontsize=14, fontweight="bold")
axA.legend(fontsize=12, loc="upper left")
axA.grid(alpha=0.3, zorder=0)
for sp in ["top", "right"]:
    axA.spines[sp].set_visible(False)
# n=1 동등 지점 강조
axA.annotate("매 프레임 재추론(n=1)\n모델 본질 정확도 거의 동등\nACT 0.53 ≈ SmolVLA 0.57",
             xy=(1, 0.55), xytext=(13, 0.30),
             fontsize=10.5, color="#333",
             arrowprops=dict(arrowstyle="->", color="#333"))
axA.annotate("chunk 길어지면\nSmolVLA만 2.8배 폭증\n(flow-matching이 먼 미래\n action을 부정확 예측)",
             xy=(50, 1.619), xytext=(58, 1.0),
             fontsize=10.5, color=C_SVLA, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_SVLA))

# (B) MAE 분해
axB = fig.add_subplot(gs[1, 0])
# SmolVLA chunk MAE(n=50) = 본질 + staleness. ACT chunk(n=100) = 본질 + 작은 staleness
labels = ["ACT\n(n=100)", "SmolVLA\n(n=50)"]
base = [0.534, 0.571]            # 본질 정확도 (n=1)
stale = [0.709 - 0.534, 1.619 - 0.571]  # staleness 추가분
axB.bar(labels, base, color="#9CCC65", label="모델 본질 정확도 (n=1)", zorder=3)
axB.bar(labels, stale, bottom=base, color="#FFA726", label="chunk staleness 추가분", zorder=3)
axB.set_ylabel("MAE", fontsize=11)
axB.set_title("② 열위의 대부분은 staleness", fontsize=13, fontweight="bold")
axB.legend(fontsize=10, loc="upper left")
axB.grid(axis="y", alpha=0.3, zorder=0)
for sp in ["top", "right"]:
    axB.spines[sp].set_visible(False)
for i, (b, s) in enumerate(zip(base, stale)):
    axB.text(i, b/2, f"{b:.2f}", ha="center", fontsize=10, fontweight="bold")
    axB.text(i, b + s/2, f"+{s:.2f}", ha="center", fontsize=10, fontweight="bold", color="#7a4a00")

# (C) multi-sample (jitter)
axC = fig.add_subplot(gs[1, 1]); axC.axis("off")
axC.text(0, 1.05, "MAE 괜찮게 하는 법 (성분별)", fontsize=13, fontweight="bold", va="top")
txt = (
    "원인 1. chunk staleness  ← 가장 큼\n"
    "  → n_action_steps 줄이기\n"
    "     SmolVLA 1.62(n50) → 0.57(n1)\n"
    "     ACT      0.71      → 0.53\n\n"
    "원인 2. jitter (SmolVLA flow-matching)\n"
    "  → multi-sample 평균 (측정):\n"
    f"     N=1 {ms_mae[0]:.2f} → N=8 {ms_mae[3]:.2f} (MAE)\n"
    f"     jitter {ms_jit[0]:.2f} → {ms_jit[3]:.2f} (-48%)\n"
    "  → EMA 후처리는 악화(✗)\n\n"
    "원인 3. 모델 본질 정확도\n"
    "  → ACT≈SmolVLA. 데이터/학습↑로\n"
    "     둘 다 추가 개선 여지\n\n"
    "결론: SmolVLA도 n↓+multi-sample이면\n"
    "  ACT급 가능. 단 추론 N배 느림.\n"
    "  closed-loop 부드러움+속도는 ACT 우위."
)
axC.text(0, 0.92, txt, fontsize=10.3, va="top", linespacing=1.34, color="#333")

fig.text(0.5, 0.022,
         "※ open-loop 기준. closed-loop(실로봇)에선 잦은 재추론=느림, SmolVLA jitter 누적이라 trade-off 다름.",
         ha="center", fontsize=9.5, color="#888", style="italic")

out = "/home/kyle/omx_store_play/eval_root_cause.png"
fig.savefig(out, dpi=130, facecolor="white")
print("saved:", out)
