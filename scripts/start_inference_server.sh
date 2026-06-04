#!/usr/bin/env bash
# 노트북에서 inference_server.py 데몬 실행 — 가게놀이 UI 가 HTTP 로 호출.
#
# 매끄러운 사용자 경험을 위해 control_service 보다 먼저 1회 띄워 두고 그대로 유지.
# 모델은 메모리/GPU 에 상주 — UI 클릭 → 즉시 추론. 매번 재로딩 안 함.
#
# 사용:
#   bash scripts/start_inference_server.sh                     # 디폴트 (phase1, localhost:8765)
#   REPO=models/store_play_smolvla_phase3_full bash scripts/start_inference_server.sh
#   PORT=9000 bash scripts/start_inference_server.sh
#
# foreground 실행 — Ctrl+C 또는 SIGTERM 으로 종료. nohup / systemd user service
# 로 백그라운드 띄우려면 아래 systemd user unit 참조 (scripts/inference-server.service.example).
set -euo pipefail

VENV="${VENV:-/home/kyle/venv/store_play}"
PROJECT="${PROJECT:-/home/kyle/omx_store_play}"
SERVER="${SERVER:-${PROJECT}/scripts/inference_server.py}"
# 기본 모델: phase1 (v1_en, 다중객체 학습). phase3_full 은 mask blind 버그 있어 보수적으로 phase1.
# v2_en 학습본이 준비되면 그것으로 교체.
REPO="${REPO:-${PROJECT}/models/store_play_smolvla_en_phase1}"
HOST="${HOST:-127.0.0.1}"   # 외부 노출 안 함. 다른 머신에서 접근 필요하면 0.0.0.0.
PORT="${PORT:-8765}"
DEVICE="${DEVICE:-cuda}"

if [[ ! -d "$VENV" ]]; then
  echo "ERROR: venv 없음: $VENV" >&2
  exit 1
fi
if [[ ! -f "$SERVER" ]]; then
  echo "ERROR: inference_server.py 없음: $SERVER" >&2
  exit 1
fi

echo "[start_inference_server] repo=${REPO}"
echo "[start_inference_server] host=${HOST} port=${PORT} device=${DEVICE}"
echo "[start_inference_server] PID=$$ — 모델 로드는 ~30~60s 소요"

exec "${VENV}/bin/python" "$SERVER" \
  --repo "$REPO" \
  --host "$HOST" \
  --port "$PORT" \
  --device "$DEVICE"
