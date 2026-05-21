#!/usr/bin/env bash
# 세션 시작 시 프로젝트 상태 표시
cd "$(dirname "$0")/../.." 2>/dev/null || exit 0

echo "════════════════════════════════════════"
echo "🏪 가게놀이 로봇 프로젝트 현황"
echo "════════════════════════════════════════"

# Git 상태
echo ""
echo "📝 Git 상태:"
git status --short 2>/dev/null | head -10

# 에피소드 수 (LeRobot v3.0 형식: meta/info.json의 total_episodes 읽음)
echo ""
DATASET_DIR="datasets/store_play_v1"
GOAL="250개 (1차: pick_and_serve 5종 × 50)"
if [ -f "$DATASET_DIR/meta/info.json" ]; then
    TOTAL=$(grep -oE '"total_episodes":[[:space:]]*[0-9]+' "$DATASET_DIR/meta/info.json" | grep -oE '[0-9]+$')
    TOTAL=${TOTAL:-0}
    echo "🎬 수집된 에피소드: $TOTAL 개 (목표: $GOAL)"
else
    echo "🎬 수집된 에피소드: 0 개 (목표: $GOAL)"
fi

# 모델
echo ""
echo "🧠 학습된 모델:"
ls models/ 2>/dev/null | grep -v ".gitkeep" || echo "  (없음)"

# 하드웨어
echo ""
echo "🔌 하드웨어:"
for port in /dev/omx_left_follower /dev/omx_right_follower; do
    if [ -e "$port" ]; then
        echo "  ✅ $port 연결됨"
    else
        echo "  ❌ $port 없음"
    fi
done
CAM_COUNT=$(ls /dev/cam_* 2>/dev/null | wc -l)
echo "  📷 카메라 ${CAM_COUNT}개 감지"

echo ""
echo "════════════════════════════════════════"
