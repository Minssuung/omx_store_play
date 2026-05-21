#!/usr/bin/env python3
"""
가게놀이 시연 수집 스크립트

사용법 1 — 인자 없이 실행하면 순차로 묻습니다:
    python scripts/record_episodes.py

사용법 2 — 인자로 한 번에 지정:
    python scripts/record_episodes.py --task pick_and_serve --item strawberry --num_episodes 20
    python scripts/record_episodes.py --task pour_tea --num_episodes 30

items.yaml에서 프롬프트를 자동으로 로드합니다.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

TASK_CHOICES = ["pick_and_serve", "pour_tea", "hand_cup"]


def load_items_config():
    config_path = Path(__file__).parent.parent / "config" / "items.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_prompt(config, item_key):
    items = config["items"]
    if item_key not in items:
        print(f"ERROR: '{item_key}' not in items.yaml")
        print(f"사용 가능한 물건: {', '.join(items.keys())}")
        sys.exit(1)
    return items[item_key]["prompt"]


def prompt_choice(label: str, options: list[tuple[str, str]], default_idx: int = 1) -> str:
    """options: [(key, description), ...]. 1-base 선택. 빈 입력은 default_idx."""
    print(f"\n{label}:")
    for i, (key, desc) in enumerate(options, 1):
        marker = "  ←" if i == default_idx else ""
        print(f"  [{i}] {key}{marker}  {desc}")
    while True:
        try:
            s = input(f"선택 [{default_idx}]: ").strip() or str(default_idx)
        except EOFError:
            sys.exit(
                "\n비대화 환경(stdin 닫힘)에서 실행됨. "
                "--task / --item / --num_episodes / --episode_time_s 인자를 명시해서 다시 실행하세요."
            )
        try:
            idx = int(s)
            if 1 <= idx <= len(options):
                return options[idx - 1][0]
        except ValueError:
            pass
        print(f"  → 1-{len(options)} 사이 숫자로 입력하세요.")


def prompt_int(label: str, default: int) -> int:
    while True:
        try:
            s = input(f"{label} [{default}]: ").strip()
        except EOFError:
            sys.exit(
                "\n비대화 환경(stdin 닫힘)에서 실행됨. "
                "--task / --item / --num_episodes / --episode_time_s 인자를 명시해서 다시 실행하세요."
            )
        if not s:
            return default
        try:
            return int(s)
        except ValueError:
            print("  → 정수로 입력하세요.")


def main():
    parser = argparse.ArgumentParser(description="가게놀이 시연 수집 (인자 없이 실행하면 인터랙티브)")
    parser.add_argument("--task", default=None, choices=TASK_CHOICES, help="태스크 유형")
    parser.add_argument("--item", default=None, help="물건 키 (pick_and_serve 시 필수, items.yaml 참고)")
    parser.add_argument("--num_episodes", type=int, default=None, help="수집할 에피소드 수")
    parser.add_argument("--episode_time_s", type=int, default=None, help="에피소드당 최대 시간(초)")
    parser.add_argument("--reset_time_s", type=int, default=5,
                        help="에피소드 사이 리셋 시간(초). 기본 5초 (LeRobot default 60초보다 짧음)")
    parser.add_argument("--no-display", action="store_true",
                        help="rerun GUI 끄기 (디버깅용 — 카메라 부하 낮춤, 데이터 저장은 정상)")
    parser.add_argument("--repo_id", default="minssuung/store_play_v1",
                        help="HuggingFace 데이터셋 repo ID (수집 시점엔 로컬 경로 식별용, push는 별도 단계)")
    parser.add_argument("--dataset_root",
                        default=str(Path(__file__).parent.parent / "datasets" / "store_play_v1"),
                        help="LeRobot 데이터셋 로컬 저장 루트 (기본: ./datasets/store_play_v1)")
    parser.add_argument("--resume", action="store_true",
                        help="기존 데이터셋에 이어붙이기 (--dataset_root에 이미 데이터가 있을 때 사용). "
                             "--num_episodes는 이번 세션에서 추가로 모을 수.")
    args = parser.parse_args()

    config = load_items_config()

    # task — 미지정 시 인터랙티브
    if args.task is None:
        task_opts = [(t, config["task_types"].get(t, "")) for t in TASK_CHOICES]
        args.task = prompt_choice("태스크 유형 선택", task_opts)

    # item — pick_and_serve일 때만 필요
    if args.task == "pick_and_serve":
        if args.item is None:
            matching = {k: v for k, v in config["items"].items() if v.get("task_type") == "pick_and_serve"}
            item_opts = [(k, f"{v['name_ko']} (목표 {v['demos_target']}개)") for k, v in matching.items()]
            args.item = prompt_choice("물건 선택", item_opts)
        prompt = get_prompt(config, args.item)
    elif args.task == "pour_tea":
        prompt = config["items"]["teapot"]["prompt"]
    elif args.task == "hand_cup":
        prompt = config["items"]["teacup"]["prompt"]

    # num_episodes / episode_time_s — 미지정 시 인터랙티브
    if args.num_episodes is None:
        args.num_episodes = prompt_int("에피소드 수", 20)
    if args.episode_time_s is None:
        args.episode_time_s = prompt_int("에피소드당 최대 시간(초)", 30)

    print(f"\n태스크: {args.task}")
    print(f"프롬프트: {prompt}")
    print(f"에피소드 수: {args.num_episodes}")
    print(f"에피소드당 시간: {args.episode_time_s}초")
    print(f"리셋 시간: {args.reset_time_s}초")
    print(f"resume: {args.resume}")
    print()

    cmd = [
        "lerobot-record",
        "--robot.type=bi_omx_follower",
        "--robot.left_arm_port=/dev/omx_left_follower",
        "--robot.right_arm_port=/dev/omx_right_follower",
        "--robot.id=store_play_bimanual",
        "--robot.cameras={"
            "top: {type: opencv, index_or_path: /dev/cam_top, width: 640, height: 480, fps: 30, fourcc: MJPG, warmup_s: 5}, "
            "wrist_left: {type: opencv, index_or_path: /dev/cam_wrist_left, width: 640, height: 480, fps: 30, fourcc: MJPG, warmup_s: 5}, "
            "wrist_right: {type: opencv, index_or_path: /dev/cam_wrist_right, width: 640, height: 480, fps: 30, fourcc: MJPG, warmup_s: 5}"
        "}",
        "--teleop.type=bi_omx_leader",
        "--teleop.left_arm_port=/dev/omx_left_leader",
        "--teleop.right_arm_port=/dev/omx_right_leader",
        "--teleop.id=store_play_leader_bimanual",
        f"--dataset.repo_id={args.repo_id}",
        f"--dataset.root={args.dataset_root}",
        "--dataset.push_to_hub=false",
        f"--dataset.num_episodes={args.num_episodes}",
        f"--dataset.episode_time_s={args.episode_time_s}",
        f"--dataset.reset_time_s={args.reset_time_s}",
        f"--dataset.single_task={prompt}",
        f"--display_data={'false' if args.no_display else 'true'}",
    ]
    if args.resume:
        cmd.append("--resume=true")

    print("실행할 명령:")
    print(" \\\n  ".join(cmd))
    print()

    try:
        input("Enter를 눌러 수집을 시작하세요...")
    except EOFError:
        print("(비대화 환경 — 자동 시작)")

    subprocess.run(cmd)


if __name__ == "__main__":
    main()
