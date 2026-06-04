#!/usr/bin/env python3
"""가게놀이 "깨어나는" wake 모션 trajectory 녹화 — 리더 텔레오퍼레이션.

리더 암 2개를 손으로 움직이면 팔로워가 따라하고, 그 commanded pose 를 30Hz 로 녹화.
저장된 npz 를 runner_entry 가 부팅(모델 로드) 동안 백그라운드로 루프 재생한다.

LeRobot 라이브러리(make/teleop API) 의 building block 만 사용 — 자체 드라이버 아님.
(LeRobot 에 "부팅 애니메이션 trajectory 녹화" 기능이 없어 경량 recorder 를 둠. 데이터셋
recorder(lerobot-record)는 카메라·비디오까지 만드는 무거운 도구라 부적합.)

사용:
  source /home/kyle/venv/store_play/bin/activate
  python scripts/record_wake_trajectory.py --out data/wake_trajectory.npz --fps 30
  # 리더 암을 천천히 움직여 원하는 동작 시연 → 끝에 '홈 자세'에서 멈추고 Ctrl+C
  # (홈은 game.yaml wake_motion.home_pose 로 별도 지정되므로 마지막 자세는 자유)

저장 형식: npz {poses: (N,12) float32 (MOTOR_ORDER 순서), fps: int}
"""
from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

import numpy as np

# runner_entry.MOTOR_ORDER 와 동일 — 재생 시 _action_vec_to_dict 가 같은 순서로 복원.
MOTOR_ORDER: tuple[str, ...] = (
    "left_shoulder_pan.pos", "left_shoulder_lift.pos", "left_elbow_flex.pos",
    "left_wrist_flex.pos", "left_wrist_roll.pos", "left_gripper.pos",
    "right_shoulder_pan.pos", "right_shoulder_lift.pos", "right_elbow_flex.pos",
    "right_wrist_flex.pos", "right_wrist_roll.pos", "right_gripper.pos",
)

_STOP = {"flag": False}


def _handle_sigint(signum, frame):  # noqa: ARG001
    _STOP["flag"] = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="wake 모션 trajectory 녹화 (리더 텔레오퍼레이션)")
    parser.add_argument("--out", default="data/wake_trajectory.npz", help="저장 경로 (.npz)")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max_s", type=float, default=60.0, help="최대 녹화 시간(s) — 안전 cut")
    args = parser.parse_args(argv)

    from lerobot.robots.bi_omx_follower import BiOmxFollower
    from lerobot.robots.bi_omx_follower.config_bi_omx_follower import BiOmxFollowerConfig
    from lerobot.teleoperators.bi_omx_leader import BiOmxLeader
    from lerobot.teleoperators.bi_omx_leader.config_bi_omx_leader import BiOmxLeaderConfig

    # 팔로워 — 카메라 불필요(관절만 녹화)라 cameras={} 로 빠르게.
    follower = BiOmxFollower(BiOmxFollowerConfig(
        left_arm_port="/dev/omx_left_follower",
        right_arm_port="/dev/omx_right_follower",
        id="store_play_bimanual",
        cameras={},
    ))
    leader = BiOmxLeader(BiOmxLeaderConfig(
        left_arm_port="/dev/omx_left_leader",
        right_arm_port="/dev/omx_right_leader",
        id="store_play_leader_bimanual",
    ))

    print("[record_wake] 연결 중 (팔로워 + 리더)...", flush=True)
    follower.connect()
    leader.connect()
    print(f"[record_wake] 연결됨. 리더 암을 움직여 동작 시연 → 끝나면 Ctrl+C (최대 {args.max_s}s)", flush=True)

    signal.signal(signal.SIGINT, _handle_sigint)
    dt = 1.0 / max(1, args.fps)
    poses: list[list[float]] = []
    t_start = time.perf_counter()
    try:
        while not _STOP["flag"]:
            t0 = time.perf_counter()
            action = leader.get_action()          # 리더 → 팔로워 목표 pose
            follower.send_action(action)           # 팔로워 미러링
            poses.append([float(action[k]) for k in MOTOR_ORDER])
            if time.perf_counter() - t_start > args.max_s:
                print("[record_wake] max_s 도달 — 녹화 종료", flush=True)
                break
            el = time.perf_counter() - t0
            if el < dt:
                time.sleep(dt - el)
    finally:
        try:
            leader.disconnect()
            follower.disconnect()  # 팔로워 torque OFF
        except Exception as e:
            print(f"[record_wake] disconnect 예외(무시): {e}", flush=True)

    if not poses:
        print("[record_wake] 녹화된 frame 0개 — 저장 안 함", flush=True)
        return 1
    arr = np.asarray(poses, dtype=np.float32)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, poses=arr, fps=args.fps)
    print(f"[record_wake] 저장: {out} ({len(arr)} frame, {len(arr)/args.fps:.1f}s @ {args.fps}Hz)", flush=True)
    print(f"[record_wake] game.yaml wake_motion.trajectory_path 를 {out.resolve()} 로 설정하세요.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
