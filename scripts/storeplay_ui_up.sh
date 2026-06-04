#!/usr/bin/env bash
# 가게놀이 UI 통합 스택 시작 — postgres + control_service + robot-web 한 번에.
#
# UI 에서 가게놀이 모드 → 시작 → 아이템 클릭 → 양팔 서빙 흐름 테스트용.
# runner subprocess 가 store_play venv(lerobot) 로 뜨도록 env 자동 설정.
#
# 사용:
#   bash scripts/storeplay_ui_up.sh           # 시작 (이미 떠있으면 skip)
#   bash scripts/storeplay_ui_down.sh         # 정지
#
# 시작 후 브라우저: https://localhost:5173/?robot=noriarm
# 로그: /tmp/control_service.log , /tmp/robot_web.log
set -euo pipefail

REPO2="${REPO2:-/home/kyle/physical-ai-repo-2}"
CONTROL_VENV="${CONTROL_VENV:-/home/kyle/venv/pingdergarten}"

# runner subprocess 가 lerobot/ultralytics 있는 venv 로 뜨게 — control_service venv 와 분리.
export NORIARM_STOREPLAY_PYTHON="${NORIARM_STOREPLAY_PYTHON:-/home/kyle/venv/store_play/bin/python}"
export NORIARM_STOREPLAY_PYTHONPATH="${NORIARM_STOREPLAY_PYTHONPATH:-${REPO2}/controller/noriarm-controller/src/noriarm_framework}"

log() { echo "[storeplay_ui_up] $*"; }

# 1) postgres (docker) — fastapi-users 의존.
if [[ "$(docker inspect --format '{{.State.Health.Status}}' pingdergarten-postgres 2>/dev/null)" == "healthy" ]]; then
  log "postgres 이미 healthy"
else
  log "postgres 시작..."
  (cd "$REPO2" && docker compose up -d postgres >/dev/null 2>&1)
  for _ in $(seq 1 15); do
    [[ "$(docker inspect --format '{{.State.Health.Status}}' pingdergarten-postgres 2>/dev/null)" == "healthy" ]] && break
    sleep 2
  done
  log "postgres healthy"
fi

# 2) control_service (8000) — 이미 떠있으면 skip.
if curl -s --max-time 2 http://localhost:8000/health >/dev/null 2>&1; then
  log "control_service 이미 떠있음 (8000)"
else
  log "control_service 시작 (로그: /tmp/control_service.log)..."
  ( cd "${REPO2}/service/control-service" && \
    "${CONTROL_VENV}/bin/uvicorn" control_service.main:app --host 0.0.0.0 --port 8000 \
    > /tmp/control_service.log 2>&1 & )
  for _ in $(seq 1 20); do
    curl -s --max-time 2 http://localhost:8000/health >/dev/null 2>&1 && break
    sleep 1
  done
  log "control_service OK"
fi

# 3) robot-web (5173) — 이미 떠있으면 skip.
if curl -sk --max-time 2 https://localhost:5173/ >/dev/null 2>&1; then
  log "robot-web 이미 떠있음 (5173)"
else
  log "robot-web 시작 (로그: /tmp/robot_web.log)..."
  ( cd "${REPO2}/service/web-service/robot-web" && \
    npm run dev > /tmp/robot_web.log 2>&1 & )
  for _ in $(seq 1 25); do
    curl -sk --max-time 2 https://localhost:5173/ >/dev/null 2>&1 && break
    sleep 1
  done
  log "robot-web OK"
fi

echo ""
log "✅ 준비 완료 — 브라우저: https://localhost:5173/?robot=noriarm"
log "   가게놀이 → 시작 → (loading ~20s) → 아이템 클릭"
log "   control 로그 보기: tail -f /tmp/control_service.log"
