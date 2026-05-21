#!/bin/bash
# omx_store_play 환경 setup — 다른 노트북에서 record 가능하게.
# 메인 노트북 (Ubuntu 24.04, Python 3.12)과 동일 환경 재현.
#
# 사용:
#   ./install.sh [venv_dir]
#
# venv_dir: venv 생성 위치 (default: ~/venv/store_play)

set -e

VENV_DIR="${1:-$HOME/venv/store_play}"
LEROBOT_DIR="$HOME/lerobot-upstream"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== omx_store_play install ==="
echo "REPO_DIR  = $REPO_DIR"
echo "VENV_DIR  = $VENV_DIR"
echo "LEROBOT_DIR = $LEROBOT_DIR"
echo

# 1. lerobot v0.5.1 clone
if [ ! -d "$LEROBOT_DIR" ]; then
    echo "[1/5] lerobot v0.5.1 clone..."
    git clone https://github.com/huggingface/lerobot "$LEROBOT_DIR"
    cd "$LEROBOT_DIR"
    git checkout v0.5.1
    cd "$REPO_DIR"
else
    echo "[1/5] lerobot 이미 존재: $LEROBOT_DIR (skip)"
fi

# 2. bi_omx wrapper 복사
echo "[2/5] bi_omx wrapper 복사..."
cp -r "$REPO_DIR/vendor/lerobot/robots/bi_omx_follower" "$LEROBOT_DIR/src/lerobot/robots/"
cp -r "$REPO_DIR/vendor/lerobot/teleoperators/bi_omx_leader" "$LEROBOT_DIR/src/lerobot/teleoperators/"

# 3. GR00T policy 주석 처리 (Python 3.12 호환)
echo "[3/5] GR00T policy import 주석 처리..."
GR00T_FILE="$LEROBOT_DIR/src/lerobot/policies/__init__.py"
if grep -q "from .gr00t" "$GR00T_FILE"; then
    sed -i 's/^from .gr00t/# from .gr00t/' "$GR00T_FILE"
    echo "  GR00T import 주석 처리 완료"
else
    echo "  GR00T import 이미 처리됨 또는 없음"
fi

# 4. venv 생성 + editable install
if [ ! -d "$VENV_DIR" ]; then
    echo "[4/5] venv 생성 ($VENV_DIR)..."
    python3 -m venv "$VENV_DIR"
fi
echo "[4/5] lerobot editable install..."
source "$VENV_DIR/bin/activate"
pip install --upgrade pip
pip install -e "$LEROBOT_DIR"

# 5. udev rules 안내 (수동 설치 — 노트북별 USB 시리얼 다름)
echo
echo "[5/5] udev rules 설치 안내"
echo "  ⚠️ udev rules은 노트북별 USB 시리얼이 다르므로 자동 설치 X."
echo "  현재 메인 노트북 reference: $REPO_DIR/config/udev/"
echo "  새 노트북에서 직접 시리얼 확인 후 rules 작성:"
echo "    ls -la /dev/serial/by-id/   # OMX 4암 시리얼"
echo "    lsusb | grep -iE 'innomaker|usb 2.0 camera'  # 카메라 USB"
echo "  rules 작성 후:"
echo "    sudo cp <new-rules> /etc/udev/rules.d/"
echo "    sudo udevadm control --reload-rules && sudo udevadm trigger"
echo

echo "=== install 완료 ==="
echo
echo "venv 활성화:"
echo "  source $VENV_DIR/bin/activate"
echo
echo "데이터 수집 예 (record):"
echo "  cd $REPO_DIR"
echo "  python scripts/record_episodes_single_object.py \\"
echo "    --item strawberry --episodes_per_prompt 10 --num_prompts 1 \\"
echo "    --dataset_root ./datasets/store_play_new_round \\"
echo "    --repo_id minssuung/store_play_new_round"
