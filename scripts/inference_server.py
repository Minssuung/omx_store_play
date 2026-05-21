#!/usr/bin/env python3
"""
원격 SmolVLA 추론 서버 (5090 머신에서 실행).

LeRobot 표준 추론 흐름을 그대로 사용 (라이브러리 무수정):
  - SmolVLAPolicy.from_pretrained
  - make_pre_post_processors (정규화 + tokenize + device 이동 자동)
  - predict_action (preprocessor → select_action → postprocessor 일괄)

엔드포인트:
  GET  /health
  POST /chunk  obs → chunk

실행:
  source ~/venv/store_play_train/bin/activate
  python ~/inference_server.py --host 0.0.0.0 --port 8765
"""
from __future__ import annotations

import argparse
import base64
import io
import time
from typing import Any

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.control_utils import predict_action


MOTOR_ORDER = [
    "left_shoulder_pan.pos", "left_shoulder_lift.pos", "left_elbow_flex.pos",
    "left_wrist_flex.pos", "left_wrist_roll.pos", "left_gripper.pos",
    "right_shoulder_pan.pos", "right_shoulder_lift.pos", "right_elbow_flex.pos",
    "right_wrist_flex.pos", "right_wrist_roll.pos", "right_gripper.pos",
]


class ChunkRequest(BaseModel):
    state: list[float]
    images: dict[str, str]
    task: str


class ChunkResponse(BaseModel):
    actions: list[list[float]]
    inference_ms: float
    chunk_size: int


app = FastAPI(title="SmolVLA remote inference")
state: dict[str, Any] = {
    "policy": None,
    "preprocessor": None,
    "postprocessor": None,
    "device": None,
    "repo": None,
}


def _decode_image_to_numpy(b64: str) -> np.ndarray:
    """base64 JPEG → HWC uint8 RGB numpy."""
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return np.array(img, dtype=np.uint8)


@app.get("/health")
def health() -> dict[str, Any]:
    p = state["policy"]
    return {
        "loaded": p is not None,
        "device": state["device"],
        "repo": state["repo"],
        "chunk_size": p.config.n_action_steps if p is not None else None,
        "expected_image_keys": ["camera1", "camera2", "camera3"],
        "motor_order": MOTOR_ORDER,
    }


@app.post("/chunk", response_model=ChunkResponse)
def predict_chunk(req: ChunkRequest) -> ChunkResponse:
    policy = state["policy"]
    preprocessor = state["preprocessor"]
    postprocessor = state["postprocessor"]
    if policy is None:
        raise HTTPException(503, "policy not loaded")
    if len(req.state) != len(MOTOR_ORDER):
        raise HTTPException(400, f"state must be {len(MOTOR_ORDER)}-dim, got {len(req.state)}")
    missing = [k for k in ("camera1", "camera2", "camera3") if k not in req.images]
    if missing:
        raise HTTPException(400, f"missing images: {missing}")

    device = torch.device(state["device"])

    # observation은 LeRobot 표준 dataset frame 형식: numpy arrays
    # observation.state: (12,) float32, observation.images.cameraN: (H, W, 3) uint8
    observation: dict[str, Any] = {
        "observation.state": np.asarray(req.state, dtype=np.float32),
    }
    for cam_key in ("camera1", "camera2", "camera3"):
        observation[f"observation.images.{cam_key}"] = _decode_image_to_numpy(req.images[cam_key])

    t0 = time.perf_counter()
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()
    chunk: list[list[float]] = []
    for _ in range(policy.config.n_action_steps):
        action = predict_action(
            observation,
            policy,
            device,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            use_amp=False,
            task=req.task,
        )
        arr = action.detach().cpu().numpy().reshape(-1)
        chunk.append(arr.tolist())
    dt_ms = (time.perf_counter() - t0) * 1e3

    return ChunkResponse(actions=chunk, inference_ms=dt_ms, chunk_size=len(chunk))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="minssuung/store_play_smolvla")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    print(f"loading {args.repo} on {args.device} ...")
    policy = SmolVLAPolicy.from_pretrained(args.repo).to(args.device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=args.repo,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    n_params = sum(x.numel() for x in policy.parameters()) / 1e6
    print(f"loaded: {n_params:.1f}M params, chunk_size={policy.config.n_action_steps}")
    print("pre/post processors loaded")

    state["policy"] = policy
    state["preprocessor"] = preprocessor
    state["postprocessor"] = postprocessor
    state["device"] = args.device
    state["repo"] = args.repo

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
