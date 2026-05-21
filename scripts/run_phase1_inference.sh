#!/bin/bash
# Phase 1 (paraphrase) 모델 실로봇 추론.
# Usage:
#   bash scripts/run_phase1_inference.sh "give me strawberry"
#   bash scripts/run_phase1_inference.sh "pass me the broccoli" 3
# 인자: 1=task prompt, 2=episode 수 (기본 5)

set -e

PROMPT="${1:-give me strawberry}"
NUM_EP="${2:-1}"

# 안전한 prompt 기반 path
SLUG=$(echo "${PROMPT}" | tr ' ' '_' | tr -dc '[:alnum:]_')
DATA_ROOT="/home/kyle/omx_store_play/datasets/phase1_eval_${SLUG}"

source /home/kyle/venv/store_play/bin/activate

echo "================================"
echo "Phase 1 inference"
echo "  prompt:  ${PROMPT}"
echo "  episodes: ${NUM_EP}"
echo "  output:  ${DATA_ROOT}"
echo "================================"

lerobot-record \
  --robot.type=bi_omx_follower \
  --robot.left_arm_port=/dev/omx_left_follower \
  --robot.right_arm_port=/dev/omx_right_follower \
  --robot.id=store_play_bimanual \
  "--robot.cameras={camera1: {type: opencv, index_or_path: /dev/cam_top, width: 640, height: 480, fps: 30, fourcc: MJPG, warmup_s: 15}, camera2: {type: opencv, index_or_path: /dev/cam_wrist_left, width: 640, height: 480, fps: 30, fourcc: MJPG, warmup_s: 15}, camera3: {type: opencv, index_or_path: /dev/cam_wrist_right, width: 640, height: 480, fps: 30, fourcc: MJPG, warmup_s: 15}}" \
  --policy.path=/home/kyle/omx_store_play/models/store_play_smolvla_en_phase1 \
  --dataset.repo_id="minssuung/eval_phase1_${SLUG}" \
  --dataset.root="${DATA_ROOT}" \
  --dataset.push_to_hub=false \
  --dataset.num_episodes="${NUM_EP}" \
  --dataset.episode_time_s=1000 \
  --dataset.reset_time_s=5 \
  --dataset.single_task="${PROMPT}" \
  --display_data=true
