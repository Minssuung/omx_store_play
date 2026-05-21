#!/usr/bin/env python3
"""
SmolVLA 추론 테스트 — 하드웨어 없이 모델 로드 + 프롬프트 동작 확인

사용법:
    python scripts/test_inference.py --model_path lerobot/smolvla
    python scripts/test_inference.py --model_path models/store_play_smolvla
"""

import argparse
from pathlib import Path

import torch
import yaml


def load_items_config():
    config_path = Path(__file__).parent.parent / "config" / "items.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="SmolVLA 추론 테스트")
    parser.add_argument("--model_path", default="lerobot/smolvla",
                        help="모델 경로 (HF repo ID 또는 로컬 경로)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"모델: {args.model_path}")
    print(f"디바이스: {args.device}")
    print()

    # 모델 로드
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    print("모델 로딩 중...")
    policy = SmolVLAPolicy.from_pretrained(args.model_path)
    policy.to(args.device)
    policy.eval()
    print(f"모델 로드 완료. 파라미터: {sum(p.numel() for p in policy.parameters()) / 1e6:.1f}M")
    print()

    # items.yaml에서 프롬프트 로드
    config = load_items_config()
    prompts = [item["prompt"] for item in config["items"].values()]

    print("프롬프트별 추론 테스트:")
    print("-" * 50)

    for prompt in prompts:
        print(f"  프롬프트: {prompt}")
        # 실제 추론은 이미지 입력이 필요하므로 여기서는 모델 로드 확인만
        print(f"  → 모델 준비 OK")

    print()
    print("하드웨어 연결 후 실제 추론 테스트는 run_policy.py로 진행하세요.")


if __name__ == "__main__":
    main()
