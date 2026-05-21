#!/usr/bin/env python3
"""
원격 SmolVLA 추론 클라이언트 (노트북에서 실행).

설계 원칙 (LeRobot 무수정):
  - robot/카메라: BiOmxFollower + OpenCVCameraConfig 표준 객체
  - get_observation() / send_action() 표준 API
  - 정책 호출만 HTTP로 분리. queue는 client side에서 chunk 단위로 관리

실행 (5090에서 inference_server.py 먼저 띄운 뒤):
  source /home/kyle/venv/store_play/bin/activate
  python scripts/run_remote_inference.py \
      --server http://<5090-IP>:8765 \
      --task "딸기 줘" \
      --episode_time_s 70
"""
from __future__ import annotations

import argparse
import base64
import io
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.bi_omx_follower import BiOmxFollower
from lerobot.robots.bi_omx_follower.config_bi_omx_follower import BiOmxFollowerConfig


MOTOR_ORDER = [
    "left_shoulder_pan.pos", "left_shoulder_lift.pos", "left_elbow_flex.pos",
    "left_wrist_flex.pos", "left_wrist_roll.pos", "left_gripper.pos",
    "right_shoulder_pan.pos", "right_shoulder_lift.pos", "right_elbow_flex.pos",
    "right_wrist_flex.pos", "right_wrist_roll.pos", "right_gripper.pos",
]


def encode_image_b64(arr: np.ndarray, quality: int = 85) -> str:
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def build_robot(args: argparse.Namespace) -> BiOmxFollower:
    cameras = {
        "camera1": OpenCVCameraConfig(
            index_or_path=Path("/dev/cam_top"), width=640, height=480, fps=30, fourcc="MJPG", warmup_s=5,
        ),
        "camera2": OpenCVCameraConfig(
            index_or_path=Path("/dev/cam_wrist_left"), width=640, height=480, fps=30, fourcc="MJPG", warmup_s=5,
        ),
        "camera3": OpenCVCameraConfig(
            index_or_path=Path("/dev/cam_wrist_right"), width=640, height=480, fps=30, fourcc="MJPG", warmup_s=5,
        ),
    }
    cfg = BiOmxFollowerConfig(
        left_arm_port="/dev/omx_left_follower",
        right_arm_port="/dev/omx_right_follower",
        id="store_play_bimanual",
        cameras=cameras,
    )
    return BiOmxFollower(cfg)


def obs_to_state_vector(obs: dict) -> list[float]:
    return [float(obs[k]) for k in MOTOR_ORDER]


def action_vector_to_dict(action: list[float]) -> dict:
    return {k: float(v) for k, v in zip(MOTOR_ORDER, action, strict=True)}


def fetch_chunk(server: str, state: list[float], images_b64: dict[str, str], task: str, timeout: float = 30.0) -> tuple[list[list[float]], float]:
    r = requests.post(
        f"{server}/chunk",
        json={"state": state, "images": images_b64, "task": task},
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    return data["actions"], float(data["inference_ms"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--server", required=True, help="예: http://192.168.1.100:8765")
    p.add_argument("--task", required=True, help='5종 중 1개: "딸기 줘" / "브로콜리 줘" / "포도 줘" / "키위 줘" / "파인애플 줘"')
    p.add_argument("--episode_time_s", type=int, default=70)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--output_dir", default="datasets/eval_remote")
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    health = requests.get(f"{args.server}/health", timeout=10).json()
    print(f"server health: {health}")
    if not health.get("loaded"):
        raise SystemExit("server has no policy loaded")

    robot = build_robot(args)
    robot.connect()
    print("robot connected (12 motors + 3 cameras)")

    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_task = args.task.replace(" ", "_")
    mp4_path = out / f"eval_{ts}_{safe_task}.mp4"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (640, 480))
    print(f"recording top camera → {mp4_path}")

    queue: deque[list[float]] = deque()
    dt = 1.0 / args.fps
    n_frames = args.episode_time_s * args.fps
    inference_count = 0
    last_log = time.perf_counter()
    loop_times: list[float] = []

    try:
        for i in range(n_frames):
            t0 = time.perf_counter()
            obs = robot.get_observation()

            if not queue:
                state_vec = obs_to_state_vector(obs)
                images_b64 = {cam: encode_image_b64(obs[cam]) for cam in ("camera1", "camera2", "camera3")}
                chunk, inf_ms = fetch_chunk(args.server, state_vec, images_b64, args.task)
                queue.extend(chunk)
                inference_count += 1
                print(f"  [chunk #{inference_count}] server inference {inf_ms:.0f}ms, queue={len(queue)}")

            action_vec = queue.popleft()
            robot.send_action(action_vector_to_dict(action_vec))

            top_img = obs["camera1"]
            if top_img.dtype != np.uint8:
                top_img = (np.clip(top_img, 0, 1) * 255).astype(np.uint8) if top_img.max() <= 1.0 else top_img.astype(np.uint8)
            writer.write(cv2.cvtColor(top_img, cv2.COLOR_RGB2BGR))

            loop_dt = time.perf_counter() - t0
            loop_times.append(loop_dt)
            if loop_dt < dt:
                time.sleep(dt - loop_dt)

            now = time.perf_counter()
            if now - last_log >= 2.0:
                recent = loop_times[-args.fps:] if len(loop_times) >= args.fps else loop_times
                avg_ms = (sum(recent) / len(recent)) * 1e3
                print(f"  step {i+1}/{n_frames}  avg loop {avg_ms:.1f}ms (target {dt*1e3:.1f}ms)  queue={len(queue)}")
                last_log = now

    except KeyboardInterrupt:
        print("\ninterrupted by user")
    finally:
        writer.release()
        try:
            robot.disconnect()
            print("robot disconnected (follower torque OFF)")
        except Exception as e:
            print(f"warning: disconnect raised: {e}")
        print(f"\nvideo saved: {mp4_path}")
        if loop_times:
            avg_ms = (sum(loop_times) / len(loop_times)) * 1e3
            print(f"avg loop time: {avg_ms:.1f}ms (target {dt*1e3:.1f}ms) → ~{1000/avg_ms:.1f}Hz")
            print(f"total chunks fetched: {inference_count}")


if __name__ == "__main__":
    main()
