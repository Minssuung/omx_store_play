#!/bin/bash
# Phase 2 SmolVLA 실로봇 추론 wrapper.
# 사용법:
#   bash scripts/run_phase2_inference.sh "give me strawberry"
#   bash scripts/run_phase2_inference.sh "pass me the broccoli" 180

set -e

PROMPT="${1:-give me strawberry}"
CONTROL_TIME_S="${2:-120}"

source /home/kyle/venv/store_play/bin/activate

echo "========================================"
echo "Phase 2 inference (with mask channel)"
echo "  prompt:        ${PROMPT}"
echo "  control_time:  ${CONTROL_TIME_S}s"
echo "  종료:          Esc 또는 Ctrl-C"
echo "========================================"

exec python /home/kyle/omx_store_play/scripts/phase2_inference.py \
  --prompt "${PROMPT}" \
  --control_time_s "${CONTROL_TIME_S}"
