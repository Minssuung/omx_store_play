#!/usr/bin/env python3
"""
단일 객체 시연 수집 (task_type별 자동 데이터셋 분기).

설계:
- 트레이 위에 target 1종만 두고 위치/조명/각도를 다양화하며 수집.
- paraphrase를 세션으로 순환 (lerobot-record는 1세션당 prompt 1개만 받음).
- --resume=true로 같은 로컬 데이터셋 루트에 누적.
- task_type에 따라 데이터셋 루트/HF repo 자동 결정 (DATASET_BY_TASK_TYPE 참고).

사용법:
    python scripts/record_episodes_single_object.py --item strawberry
    python scripts/record_episodes_single_object.py --item teapot --episodes_per_prompt 15
    python scripts/record_episodes_single_object.py            # 인터랙티브

인자:
    --item                 broccoli|grape|kiwi|strawberry|pineapple|teapot
    --episodes_per_prompt  세션당 ep 수 (기본 5; pour_tea는 15 권장)
    --num_prompts          paraphrase 몇 개 쓸지 (기본 4 = items.yaml 전체)
    --episode_time_s       ep당 최대 시간(초)
    --reset_time_s         ep 사이 리셋 시간(초)
    --dataset_root         로컬 데이터셋 루트 (미지정 시 task_type별 자동)
    --repo_id              HF repo id (미지정 시 task_type별 자동, 푸시는 별도 단계)
    --no-display           rerun GUI 끄기
    --start_session        몇 번째 세션부터 (1~4, 중단/재개용)
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

PICK_ITEMS = ["broccoli", "grape", "kiwi", "strawberry", "pineapple"]
POUR_ITEMS = ["teapot"]
ALL_ITEMS = PICK_ITEMS + POUR_ITEMS

# task_type → (로컬 데이터셋 폴더명, HF repo_id)
DATASET_BY_TASK_TYPE = {
    "pick_and_serve": ("store_play_v2_en", "minssuung/store_play_v2_en"),
    "pour_tea": ("store_play_pour_tea_en", "minssuung/store_play_pour_tea_en"),
}


def load_items_config() -> dict:
    config_path = Path(__file__).parent.parent / "config" / "items.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_paraphrases(config: dict, item: str) -> list[str]:
    if item not in config["items"]:
        sys.exit(f"ERROR: '{item}' not in items.yaml")
    info = config["items"][item]
    if "paraphrases_en" not in info:
        sys.exit(f"ERROR: '{item}' has no paraphrases_en in items.yaml")
    return list(info["paraphrases_en"])


def prompt_choice(label: str, options: list[tuple[str, str]], default_idx: int = 1) -> str:
    print(f"\n{label}:")
    for i, (key, desc) in enumerate(options, 1):
        marker = "  ←" if i == default_idx else ""
        print(f"  [{i}] {key}{marker}  {desc}")
    while True:
        try:
            s = input(f"선택 [{default_idx}]: ").strip() or str(default_idx)
        except EOFError:
            sys.exit("\n비대화 환경(stdin 닫힘). --item 인자를 명시하세요.")
        try:
            idx = int(s)
            if 1 <= idx <= len(options):
                return options[idx - 1][0]
        except ValueError:
            pass
        print(f"  → 1-{len(options)} 사이 숫자로 입력하세요.")


def build_record_cmd(
    prompt: str,
    num_episodes: int,
    episode_time_s: int,
    reset_time_s: int,
    dataset_root: str,
    repo_id: str,
    resume: bool,
    no_display: bool,
) -> list[str]:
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
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={dataset_root}",
        "--dataset.push_to_hub=false",
        f"--dataset.num_episodes={num_episodes}",
        f"--dataset.episode_time_s={episode_time_s}",
        f"--dataset.reset_time_s={reset_time_s}",
        f"--dataset.single_task={prompt}",
        f"--display_data={'false' if no_display else 'true'}",
    ]
    if resume:
        cmd.append("--resume=true")
    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="단일 객체 시연 수집 (paraphrase 순환, --resume 누적)"
    )
    parser.add_argument("--item", default=None, choices=ALL_ITEMS, help="물건 키")
    parser.add_argument(
        "--scene",
        default="single",
        choices=["single", "multi"],
        help="pick_and_serve 전용. single: target 1종만. multi: 5종 모두. pour_tea에선 무시됨",
    )
    parser.add_argument("--episodes_per_prompt", type=int, default=5, help="세션당 ep 수")
    parser.add_argument("--num_prompts", type=int, default=4, help="paraphrase 개수 (1~4)")
    parser.add_argument("--episode_time_s", type=int, default=90, help="ep당 최대 시간(초)")
    parser.add_argument("--reset_time_s", type=int, default=5, help="ep 사이 리셋 시간(초)")
    parser.add_argument(
        "--dataset_root",
        default=None,
        help="LeRobot 데이터셋 로컬 저장 루트 (미지정 시 task_type에 따라 자동 결정)",
    )
    parser.add_argument(
        "--repo_id",
        default=None,
        help="HF repo id (식별용, 미지정 시 task_type에 따라 자동 결정)",
    )
    parser.add_argument("--no-display", action="store_true", help="rerun GUI 끄기")
    parser.add_argument(
        "--start_session",
        type=int,
        default=1,
        help="몇 번째 세션부터 시작할지 (1=첫 paraphrase, 중단/재개용)",
    )
    args = parser.parse_args()

    config = load_items_config()

    if args.item is None:
        item_opts = [(k, config["items"][k]["name_ko"]) for k in ALL_ITEMS]
        args.item = prompt_choice("물건 선택 (단일 객체)", item_opts)

    item_info = config["items"][args.item]
    task_type = item_info.get("task_type")
    if task_type not in DATASET_BY_TASK_TYPE:
        sys.exit(
            f"ERROR: task_type '{task_type}'에 대한 데이터셋 매핑 없음 (item={args.item}). "
            f"DATASET_BY_TASK_TYPE에 추가하세요."
        )
    default_folder, default_repo = DATASET_BY_TASK_TYPE[task_type]
    if args.dataset_root is None:
        args.dataset_root = str(Path(__file__).parent.parent / "datasets" / default_folder)
    if args.repo_id is None:
        args.repo_id = default_repo

    # pour_tea 안전장치: 정밀 제어 task라 ep가 더 필요. default=5로 실수 호출 방지.
    # 임계값은 권장값 15와 동일 — 권장 미만은 모두 경고 (예: 13ep 호출 시 52ep로 목표 미달이면 명시 컨펌)
    if task_type == "pour_tea":
        if args.episodes_per_prompt < 15:
            total_planned = args.episodes_per_prompt * args.num_prompts
            print(f"⚠️  pour_tea는 정밀 제어 task — 권장 episode 수 미달.")
            print(f"    현재 --episodes_per_prompt={args.episodes_per_prompt} → 총 {total_planned}ep")
            print(f"    권장: --episodes_per_prompt=15 (4 paraphrase × 15ep = 60ep)")
            try:
                ans = input("그래도 계속할까요? [y/N]: ").strip().lower()
            except EOFError:
                ans = ""
            if ans != "y":
                sys.exit("중단. --episodes_per_prompt 늘려서 다시 실행하세요.")
        if args.scene != "single":
            print(f"⚠️  pour_tea에선 --scene 인자가 무시됩니다 (입력값: {args.scene}).")
            print(f"    pour_tea는 항상 주전자+찻잔 배치라 single/multi 구분이 무의미합니다.")

    paraphrases = get_paraphrases(config, args.item)
    if args.num_prompts < 1:
        sys.exit(f"ERROR: --num_prompts는 1 이상이어야 함 (현재 {args.num_prompts}).")
    if args.num_prompts > len(paraphrases):
        sys.exit(
            f"ERROR: --num_prompts={args.num_prompts}인데 items.yaml에 paraphrase는 {len(paraphrases)}개뿐."
        )
    paraphrases = paraphrases[: args.num_prompts]

    total_ep = args.episodes_per_prompt * args.num_prompts
    dataset_root_path = Path(args.dataset_root)
    # meta/info.json 존재 여부로 "정상 초기화된 데이터셋"을 판정.
    # 단순히 폴더 안 파일 존재로 판정하면 비정상 종료로 남은 빈 폴더/부산물에 속을 수 있음.
    meta_info_path = dataset_root_path / "meta" / "info.json"
    dataset_exists = meta_info_path.is_file()

    if dataset_root_path.exists() and not dataset_exists:
        print(f"⚠️  {dataset_root_path}가 존재하지만 meta/info.json이 없습니다.")
        print("    이전 세션이 첫 ep 저장 전에 비정상 종료된 흔적일 수 있습니다.")
        print(f"    안전하게 진행하려면 한 번 정리하세요: rm -rf {dataset_root_path}")
        try:
            ans = input("그래도 계속할까요? [y/N]: ").strip().lower()
        except EOFError:
            ans = ""
        if ans != "y":
            sys.exit("중단. 위 안내대로 정리 후 다시 실행하세요.")

    print("=" * 60)
    if task_type == "pour_tea":
        scene_label = "pour_tea 시연"
    else:
        scene_label = "단일 객체" if args.scene == "single" else "다중 객체 (5종)"
    print(f"{scene_label} 수집: target={args.item} ({item_info['name_ko']})")
    print(f"  task_type:   {task_type}")
    print(f"  paraphrases: {args.num_prompts}개")
    for i, p in enumerate(paraphrases, 1):
        print(f"    [{i}] {p}")
    print(f"  세션당 ep:   {args.episodes_per_prompt}")
    print(f"  총 ep:       {total_ep}")
    print(f"  ep 시간:     {args.episode_time_s}s")
    print(f"  리셋 시간:   {args.reset_time_s}s")
    print(f"  데이터셋:    {dataset_root_path}")
    print(f"  기존 존재:   {dataset_exists}")
    print(f"  시작 세션:   {args.start_session}/{args.num_prompts}")
    print("=" * 60)
    print()
    if task_type == "pour_tea":
        print("ℹ️  트레이에 주전자와 찻잔 배치. 매 ep마다 위치/각도 다양화.")
        print("    bimanual: 한 팔로 찻잔 잡거나 고정, 다른 팔로 주전자 들어 기울이기.")
        print("    물 따르는 동작은 일관된 협응 패턴 유지 (튀거나 쏟지 않게 천천히).")
    elif args.scene == "single":
        print("ℹ️  트레이에 target 1종만 두고 위치/조명/각도를 다양화.")
        print("    한 ep마다 위치 살짝 옮기는 것도 권장.")
    else:
        print(f"ℹ️  트레이에 5종(딸기/브로콜리/포도/키위/파인애플) 모두 두고 target={args.item} 시연.")
        print("    매 ep마다 5종 위치 섞기 (target을 다양한 위치에 배치, distractor 위치도 변경).")
        print("    target과 distractor의 시각적 구분이 모호하지 않게 충분한 간격 권장.")
    print()
    if not dataset_exists:
        print("⚠️  첫 세션 주의 (메타 초기화):")
        print("    - 세션 1은 반드시 최소 1 ep는 완주한 뒤 종료해야 다음 세션 resume이 동작합니다.")
        print("    - 카메라 init 단계나 첫 ep 도중 SIGINT로 죽이면 meta/info.json이 만들어지지 않아")
        print(f"      다음 실행 시 메타 충돌이 납니다. 그럴 땐 'rm -rf {dataset_root_path}' 후 --start_session=1 로 재시작.")
        print()

    try:
        input("Enter를 눌러 시작...")
    except EOFError:
        print("(비대화 환경 — 자동 시작)")

    for session_idx, prompt in enumerate(paraphrases, 1):
        if session_idx < args.start_session:
            print(f"\n[세션 {session_idx}/{args.num_prompts}] 스킵 (--start_session={args.start_session})")
            continue

        # 첫 세션이고 데이터셋이 비어있으면 resume=false, 그 외엔 resume=true
        resume = dataset_exists or session_idx > 1

        print()
        print("=" * 60)
        print(f"세션 {session_idx}/{args.num_prompts}")
        print(f"  prompt:  {prompt}")
        print(f"  resume:  {resume}")
        print(f"  ep:      {args.episodes_per_prompt}")
        print("=" * 60)

        try:
            input(f"트레이 세팅 후 Enter (세션 {session_idx} 시작)...")
        except EOFError:
            print("(비대화 환경 — 자동 진행)")

        cmd = build_record_cmd(
            prompt=prompt,
            num_episodes=args.episodes_per_prompt,
            episode_time_s=args.episode_time_s,
            reset_time_s=args.reset_time_s,
            dataset_root=str(dataset_root_path),
            repo_id=args.repo_id,
            resume=resume,
            no_display=args.no_display,
        )

        print("\n실행:")
        print(" \\\n  ".join(cmd))
        print()

        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"\n⚠️  세션 {session_idx} 비정상 종료 (returncode={result.returncode}).")
            print(f"    재개하려면: --start_session={session_idx} 로 다시 실행.")
            sys.exit(result.returncode)

        # 다음 세션부터는 반드시 resume=true
        dataset_exists = True

    print()
    print("=" * 60)
    print(f"✅ {args.item} 수집 완료 ({total_ep} ep, {args.num_prompts} paraphrase)")
    print(f"   데이터셋: {dataset_root_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
