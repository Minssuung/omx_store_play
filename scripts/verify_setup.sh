#!/usr/bin/env bash
# 환경 + 하드웨어 체크리스트
set -e

echo "════════════════════════════════════════"
echo "  omx_store_play 환경 점검"
echo "════════════════════════════════════════"

VENV="/home/kyle/venv/store_play"

# Python / venv
echo ""
echo "[1/5] Python 환경"
python3 --version
if [ -x "$VENV/bin/python" ]; then
    echo "  venv: $VENV OK ($($VENV/bin/python --version))"
else
    echo "  ERROR: venv not found at $VENV"
fi

# LeRobot
echo ""
echo "[2/5] LeRobot (upstream v0.5.1 + bi_omx port)"
if "$VENV/bin/python" -c "import lerobot; print(f'  lerobot {lerobot.__version__} @ {lerobot.__file__}')" 2>/dev/null; then
    "$VENV/bin/python" -c "from lerobot.robots.bi_omx_follower import BiOmxFollower" 2>/dev/null \
        && echo "  bi_omx_follower import OK" \
        || echo "  WARN: bi_omx_follower import 실패 (커스텀 포트 확인 필요)"
else
    echo "  ERROR: lerobot import 실패 (venv 활성화 또는 pip install 확인)"
fi

# OMX 포트
echo ""
echo "[3/5] OMX 로봇 포트"
for port in /dev/omx_left_follower /dev/omx_right_follower /dev/omx_left_leader /dev/omx_right_leader; do
    if [ -e "$port" ]; then
        echo "  OK $port"
    else
        echo "  MISSING $port"
    fi
done

# 카메라
echo ""
echo "[4/5] 카메라"
for cam in /dev/cam_top /dev/cam_wrist_left /dev/cam_wrist_right; do
    if [ -e "$cam" ]; then
        echo "  OK $cam"
    else
        echo "  MISSING $cam"
    fi
done

# GPU
echo ""
echo "[5/5] GPU"
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "  nvidia-smi not found"
fi

echo ""
echo "════════════════════════════════════════"
echo "  점검 완료"
echo "════════════════════════════════════════"
