#!/usr/bin/env bash
# 가게놀이 UI 스택 정지 — control_service + robot-web 종료. postgres 는 유지(데이터 보존).
#
# 사용:
#   bash scripts/storeplay_ui_down.sh             # control + robot-web 정지
#   STOP_PG=1 bash scripts/storeplay_ui_down.sh   # postgres 컨테이너도 정지
set -euo pipefail

log() { echo "[storeplay_ui_down] $*"; }

# control_service (uvicorn :8000)
pids=$(pgrep -f "uvicorn control_service.main:app" 2>/dev/null || true)
if [[ -n "$pids" ]]; then
  log "control_service 종료 (PID: $pids)"
  # SIGINT 으로 graceful — 진행 중 runner subprocess 도 정리되게.
  kill -INT $pids 2>/dev/null || true
  sleep 2
  kill -9 $pids 2>/dev/null || true
else
  log "control_service 안 떠있음"
fi

# 혹시 남은 runner subprocess (store_play.runner_entry) 정리 — follower torque OFF.
runner_pids=$(pgrep -f "noriarm_framework.games.store_play.runner_entry" 2>/dev/null || true)
if [[ -n "$runner_pids" ]]; then
  log "남은 runner subprocess 종료 (PID: $runner_pids) — SIGTERM (disconnect 트리거)"
  kill -TERM $runner_pids 2>/dev/null || true
fi

# robot-web (vite :5173) — 포트로 잡아야 다른 vite 프로젝트(portal-web 등) 안 건드림.
# pgrep -f "vite" 는 시스템의 모든 vite dev server 를 잡아서 위험 → lsof 로 5173 점유분만.
if command -v lsof >/dev/null 2>&1; then
  web_pids=$(lsof -ti:5173 2>/dev/null || true)
else
  # lsof 없으면 fallback — robot-web 경로까지 매칭해 범위 제한 (vite 단독 매칭 금지).
  web_pids=$(pgrep -f "web-service/robot-web" 2>/dev/null || true)
fi
if [[ -n "$web_pids" ]]; then
  log "robot-web 종료 (:5173 PID: $web_pids)"
  kill $web_pids 2>/dev/null || true
else
  log "robot-web 안 떠있음 (:5173)"
fi

if [[ "${STOP_PG:-0}" == "1" ]]; then
  log "postgres 컨테이너 정지"
  (cd /home/kyle/physical-ai-repo-2 && docker compose stop postgres >/dev/null 2>&1) || true
else
  log "postgres 는 유지 (STOP_PG=1 로 정지 가능)"
fi

log "✅ 정지 완료"
