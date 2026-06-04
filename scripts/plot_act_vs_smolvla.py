#!/usr/bin/env python3
"""ACT vs SmolVLA offline action MAE 비교 시각화.
eval_action_mae.py 결과(phase6_roi, 5 ep × 300 frame, open-loop)를 정성스러운 차트로.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

# 한글 폰트
for fp in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
           "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"]:
    font_manager.fontManager.addfont(fp)
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LABELS = [f"L_{j}" for j in JOINTS] + [f"R_{j}" for j in JOINTS]

ACT = [0.4462, 1.2584, 1.5778, 0.9511, 0.7011, 0.0082,
       0.4792, 1.0387, 1.2188, 0.3600, 0.1435, 0.0693]
SVLA = [1.1740, 3.0286, 5.0051, 2.8756, 1.7858, 0.0594,
        1.1895, 2.3354, 3.4593, 1.0924, 0.7427, 0.1682]
ACT_TOTAL, SVLA_TOTAL = 0.6877, 1.9097
ACT_HZ, SVLA_HZ = 206.1, 130.5

C_ACT, C_SVLA = "#2E86DE", "#EE5253"

fig = plt.figure(figsize=(15, 9.5), facecolor="white")
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], width_ratios=[1.7, 1, 1],
                      hspace=0.32, wspace=0.38, left=0.10, right=0.96, top=0.86, bottom=0.10)

# 제목
fig.suptitle("ACT vs SmolVLA — Offline Action 예측 정확도 비교",
             fontsize=22, fontweight="bold", y=0.965)
fig.text(0.5, 0.905,
         "phase6_roi 데이터 · 동일 5 episode × 300 frame · open-loop replay · 낮을수록 정확 (motor.pos 단위)",
         ha="center", fontsize=12, color="#555")

# ── (좌, 세로 2칸 차지) joint별 가로 막대 ──
ax = fig.add_subplot(gs[:, 0])
y = np.arange(len(LABELS))
h = 0.38
ax.barh(y + h/2, ACT[::-1] if False else ACT, height=h, color=C_ACT, label="ACT 400K", zorder=3)
ax.barh(y - h/2, SVLA, height=h, color=C_SVLA, label="SmolVLA 500K", zorder=3)
ax.set_yticks(y)
ax.set_yticklabels(LABELS, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("Joint별 MAE (motor.pos)", fontsize=12, fontweight="bold")
ax.set_title("관절별 예측 오차", fontsize=14, fontweight="bold", pad=10)
ax.legend(loc="lower right", fontsize=12, framealpha=0.95)
ax.grid(axis="x", alpha=0.3, zorder=0)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
for yi, (a, s) in enumerate(zip(ACT, SVLA)):
    ax.text(a + 0.05, yi + h/2, f"{a:.2f}", va="center", fontsize=8, color=C_ACT)
    ax.text(s + 0.05, yi - h/2, f"{s:.2f}", va="center", fontsize=8, color=C_SVLA, fontweight="bold")

# ── (우상) TOTAL MAE 비교 ──
ax2 = fig.add_subplot(gs[0, 1])
bars = ax2.bar(["ACT", "SmolVLA"], [ACT_TOTAL, SVLA_TOTAL], color=[C_ACT, C_SVLA],
               width=0.6, zorder=3)
ax2.set_title("전체 평균 MAE", fontsize=14, fontweight="bold", pad=8)
ax2.set_ylim(0, SVLA_TOTAL * 1.25)
ax2.grid(axis="y", alpha=0.3, zorder=0)
for sp in ["top", "right"]:
    ax2.spines[sp].set_visible(False)
for b, v in zip(bars, [ACT_TOTAL, SVLA_TOTAL]):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.04, f"{v:.2f}",
             ha="center", fontsize=15, fontweight="bold")
ax2.annotate("", xy=(1, SVLA_TOTAL), xytext=(1, ACT_TOTAL),
             arrowprops=dict(arrowstyle="<->", color="#333", lw=1.5))
ax2.text(1.12, (ACT_TOTAL + SVLA_TOTAL)/2, f"×{SVLA_TOTAL/ACT_TOTAL:.1f}\n부정확",
         fontsize=13, fontweight="bold", color=C_SVLA, va="center")

# ── (우중) gripper MAE (둘 다 작음 강조) ──
ax3 = fig.add_subplot(gs[0, 2])
g_act = (ACT[5] + ACT[11]) / 2
g_svla = (SVLA[5] + SVLA[11]) / 2
bars3 = ax3.bar(["ACT", "SmolVLA"], [g_act, g_svla], color=[C_ACT, C_SVLA], width=0.6, zorder=3)
ax3.set_title("Gripper MAE\n(둘 다 작음 — 정적)", fontsize=12, fontweight="bold", pad=8)
ax3.grid(axis="y", alpha=0.3, zorder=0)
for sp in ["top", "right"]:
    ax3.spines[sp].set_visible(False)
for b, v in zip(bars3, [g_act, g_svla]):
    ax3.text(b.get_x() + b.get_width()/2, v + 0.002, f"{v:.3f}",
             ha="center", fontsize=12, fontweight="bold")

# ── (우하, 2칸) 추론 속도 + 결론 ──
ax4 = fig.add_subplot(gs[1, 1])
bars4 = ax4.bar(["ACT", "SmolVLA"], [ACT_HZ, SVLA_HZ], color=[C_ACT, C_SVLA], width=0.6, zorder=3)
ax4.set_title("추론 속도 (Hz, 높을수록 빠름)", fontsize=12, fontweight="bold", pad=8)
ax4.grid(axis="y", alpha=0.3, zorder=0)
for sp in ["top", "right"]:
    ax4.spines[sp].set_visible(False)
for b, v in zip(bars4, [ACT_HZ, SVLA_HZ]):
    ax4.text(b.get_x() + b.get_width()/2, v + 4, f"{v:.0f}Hz",
             ha="center", fontsize=13, fontweight="bold")

# 결론 박스
ax5 = fig.add_subplot(gs[1, 2])
ax5.axis("off")
ax5.text(0.0, 1.0,
         "결론",
         fontsize=15, fontweight="bold", va="top")
ax5.text(0.0, 0.82,
         "• 우리 task(pick_and_serve)엔\n  ACT가 명백히 우수\n\n"
         "• 큰 동작 관절(elbow·shoulder)\n  에서 SmolVLA 3배+ 부정확\n\n"
         "• train set인데도 SmolVLA가\n  못 맞춤 → underfit\n  (450M VLM엔 625ep 부족)",
         fontsize=11, va="top", linespacing=1.5, color="#333")

fig.text(0.5, 0.025,
         "※ open-loop 평가 — 누적오차 미반영. ep 0~4는 학습 데이터(held-out 아님).",
         ha="center", fontsize=9.5, color="#888", style="italic")

out = "/home/kyle/omx_store_play/eval_act_vs_smolvla.png"
fig.savefig(out, dpi=130, facecolor="white")
print("saved:", out)
