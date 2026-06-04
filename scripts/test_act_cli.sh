#!/usr/bin/env bash
# 가게놀이 ACT 추론 — CLI 직접 (UI 없이). 모델·하드웨어·ROI 자체 검증용.
#
# omx_store_play 의 검증된 roi_inference.py 를 phase6 + r13_v2 로 호출.
# UI(control_service) 가 띄우는 runner_entry 와 동일한 모델/ROI/closed-loop 흐름.
#
# 사용:
#   bash scripts/test_act_cli.sh                       # 디폴트 "give me strawberry"
#   bash scripts/test_act_cli.sh "give me kiwi"
#   bash scripts/test_act_cli.sh "bring me broccoli"
#   PROMPT="give me grape" bash scripts/test_act_cli.sh
#
# 중단: 터미널에서 키보드 (roi_inference 의 init_keyboard_listener) 또는 Ctrl+C.
# rerun 뷰어가 뜸 (모델 입력 3 cam ROI 시각화). 끄려면 --no_display 추가.
set -euo pipefail

VENV="${VENV:-/home/kyle/venv/store_play}"
PROJECT="${PROJECT:-/home/kyle/omx_store_play}"
PROMPT="${1:-${PROMPT:-give me strawberry}}"

# phase6 = HF 최신 (v2_en_phase6_roi step400k). 로컬 경로 쓰려면 REPO override.
REPO="${REPO:-minssuung/store_play_act_v2_en_phase6_roi_step400k}"
YOLO="${YOLO:-${PROJECT}/models/yolov8n_storeplay_r13_v2/weights/best.pt}"
N_ACTION_STEPS="${N_ACTION_STEPS:-30}"   # closed-loop 재추론 주기 (1초 @30fps)
YOLO_CONF="${YOLO_CONF:-0.25}"
ROI_PAD="${ROI_PAD:-20}"

echo "[test_act_cli] prompt = ${PROMPT}"
echo "[test_act_cli] model  = ${REPO}"
echo "[test_act_cli] yolo   = ${YOLO}"
echo "[test_act_cli] n_action_steps = ${N_ACTION_STEPS} (closed-loop)"
echo "[test_act_cli] ⚠️  '시작' 즉시 양팔 토크 ON + 이동. 주변 정리 / Ctrl+C 준비."

exec "${VENV}/bin/python" "${PROJECT}/scripts/roi_inference.py" \
  --policy_type act \
  --policy_repo "${REPO}" \
  --prompt "${PROMPT}" \
  --yolo_weights "${YOLO}" \
  --yolo_conf "${YOLO_CONF}" \
  --roi_pad "${ROI_PAD}" \
  --n_action_steps "${N_ACTION_STEPS}" \
  "${@:2}"
