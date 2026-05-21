#!/usr/bin/env python3
"""
가게놀이 데이터셋 자동 검증.

세션(예: 딸기 25개) 끝날 때마다 한 줄 실행해서 데이터 품질을 체크.

사용법:
    python scripts/verify_dataset.py --root datasets/store_play_v1 --expect 25
    python scripts/verify_dataset.py --root datasets/store_play_v1                  # 기대 episode 수 미지정
    python scripts/verify_dataset.py --root datasets/store_play_v1 --expect-task "딸기 줘"

LeRobotDataset(root=...) 그대로 로드 — 직접 parquet 파싱 안 함.
이상 발견 시 exit code 1, 정상이면 0.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset


@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str
    flags: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)


def _fmt_flag(passed: bool) -> str:
    return "OK  " if passed else "FAIL"


def check_episode_count(ds: LeRobotDataset, expect: int | None) -> CheckResult:
    n = ds.meta.total_episodes
    if expect is None:
        return CheckResult("에피소드 수", True, f"{n} (기대값 미지정)", details={"count": n})
    passed = n == expect
    return CheckResult(
        "에피소드 수",
        passed,
        f"{n}/{expect}",
        flags=[] if passed else [f"기대 {expect} != 실제 {n}"],
        details={"count": n, "expect": expect},
    )


def check_episode_lengths(ds: LeRobotDataset, target_s: float | None) -> CheckResult:
    fps = ds.meta.fps
    eps_df = ds.meta.episodes
    lengths = np.asarray(eps_df["length"], dtype=np.int64)
    if lengths.size == 0:
        return CheckResult("에피소드 길이", False, "에피소드 없음", flags=["episode 0개"])

    durations = lengths / fps
    mean_s = float(durations.mean())
    min_s = float(durations.min())
    max_s = float(durations.max())

    flags: list[str] = []
    short_thresh = max(1.0, mean_s * 0.5)
    long_thresh = mean_s * 1.7
    short_eps = np.where(durations < short_thresh)[0].tolist()
    long_eps = np.where(durations > long_thresh)[0].tolist()
    if short_eps:
        flags.append(f"{len(short_eps)}개 episode가 평균의 50% 미만 (idx: {short_eps[:5]})")
    if long_eps:
        flags.append(f"{len(long_eps)}개 episode가 평균의 170% 초과 (idx: {long_eps[:5]})")

    if target_s is not None:
        diff_pct = abs(mean_s - target_s) / target_s * 100
        if diff_pct > 30:
            flags.append(f"평균 길이 {mean_s:.1f}s가 목표 {target_s:.1f}s에서 ±30% 벗어남")

    summary = f"평균 {mean_s:.1f}s, 범위 [{min_s:.1f}, {max_s:.1f}]s"
    return CheckResult(
        "에피소드 길이",
        not flags,
        summary,
        flags=flags,
        details={"mean_s": mean_s, "min_s": min_s, "max_s": max_s, "fps": fps},
    )


def check_video_integrity(ds: LeRobotDataset) -> CheckResult:
    """ffprobe header + ffmpeg packet decode 두 단계 검증.

    핵심: ffprobe만 보면 ep74-89 file-007.mp4 같은 손상 케이스 못 잡음 (2026-05-12 인시던트).
    `ffmpeg -v error -f null -`로 실제 패킷 디코드까지 통과해야 안전.
    """
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        return CheckResult(
            "비디오 무결성",
            True,
            "skip (ffmpeg/ffprobe 미설치)",
            flags=["ffmpeg/ffprobe 미설치 — apt install ffmpeg 권장"],
        )

    video_keys = ds.meta.video_keys
    if not video_keys:
        return CheckResult("비디오 무결성", True, "비디오 없음 (이미지 데이터셋)")

    # 비디오 파일은 multi-episode 공유 — 같은 mp4 중복 검사 피하기 위해 set
    file_paths: set[Path] = set()
    missing: list[str] = []
    for ep_idx in range(ds.meta.total_episodes):
        for vkey in video_keys:
            try:
                vpath = ds.root / ds.meta.get_video_file_path(ep_idx, vkey)
            except Exception as e:  # noqa: BLE001
                missing.append(f"ep{ep_idx}/{vkey}: path 계산 실패 ({e})")
                continue
            if not vpath.exists() or vpath.stat().st_size == 0:
                missing.append(f"ep{ep_idx}/{vkey}: {vpath.name} 없음/0바이트")
                continue
            file_paths.add(vpath)

    expected_files = len(file_paths)
    header_bad: list[str] = []
    decode_bad: list[str] = []

    for vpath in sorted(file_paths):
        # 1) ffprobe header
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames,duration,codec_name",
             "-of", "csv=p=0", str(vpath)],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode != 0:
            header_bad.append(f"{vpath.name}: ffprobe 에러")
            continue

        # 2) ffmpeg packet decode (header 통과해도 안 잡히는 손상 잡힘)
        r2 = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(vpath), "-f", "null", "-"],
            capture_output=True, text=True, timeout=180,
        )
        if r2.returncode != 0 or r2.stderr.strip():
            short = (r2.stderr.strip().split("\n")[0])[:120] if r2.stderr.strip() else "non-zero exit"
            decode_bad.append(f"{vpath.parent.name}/{vpath.name}: {short}")

    flags: list[str] = []
    if missing:
        flags.append(f"누락/빈 파일 {len(missing)}개 (예: {missing[:3]})")
    if header_bad:
        flags.append(f"ffprobe header 에러 {len(header_bad)}개")
    if decode_bad:
        flags.append(f"⚠ ffmpeg 패킷 디코드 실패 {len(decode_bad)}개 (예: {decode_bad[:3]})")

    ok_count = expected_files - len(header_bad) - len(decode_bad)
    return CheckResult(
        "비디오 무결성",
        not flags,
        f"{ok_count}/{expected_files} mp4 OK (header+decode 양쪽 통과)",
        flags=flags,
        details={
            "expected_files": expected_files,
            "missing": len(missing),
            "header_bad": len(header_bad),
            "decode_bad": len(decode_bad),
            "decode_bad_examples": decode_bad[:10],
        },
    )


def check_task_uniqueness(ds: LeRobotDataset, expect_task: str | None) -> CheckResult:
    tasks_df = ds.meta.tasks
    task_strs = list(tasks_df.index) if hasattr(tasks_df, "index") else list(tasks_df["task"])
    n_tasks = len(task_strs)
    flags: list[str] = []

    if n_tasks != 1:
        flags.append(f"task 문자열이 {n_tasks}개 — record CLI는 한 세션 1 task가 정상 ({task_strs[:5]})")

    if expect_task is not None and expect_task not in task_strs:
        flags.append(f"기대 task '{expect_task}' 없음 — 실제: {task_strs}")

    summary = f"{n_tasks}개 task: {task_strs[:3]}"
    return CheckResult(
        "task 문자열",
        not flags,
        summary,
        flags=flags,
        details={"tasks": task_strs},
    )


def _stack_array_column(hf, key: str) -> np.ndarray:
    col = hf[key]
    return np.asarray(col, dtype=np.float32)


def check_action_state_stats(ds: LeRobotDataset) -> CheckResult:
    hf = ds.hf_dataset
    if "action" not in hf.column_names or "observation.state" not in hf.column_names:
        return CheckResult(
            "액션/상태 통계", False, "action 또는 observation.state 컬럼 없음",
            flags=["LeRobot 표준 컬럼 누락"],
        )

    action = _stack_array_column(hf, "action")
    state = _stack_array_column(hf, "observation.state")

    if action.shape != state.shape:
        return CheckResult(
            "액션/상태 통계", False, f"shape 불일치 action {action.shape} vs state {state.shape}",
            flags=["action/state 차원 불일치"],
        )

    n_dims = action.shape[1]
    names = ds.meta.features.get("action", {}).get("names")
    if isinstance(names, dict):
        # LeRobot uses {"motors": [...]} for arms
        names = names.get("motors") or list(names.values())[0]
    if not names or len(names) != n_dims:
        names = [f"dim_{i}" for i in range(n_dims)]

    a_min = action.min(axis=0)
    a_max = action.max(axis=0)
    a_std = action.std(axis=0)
    a_p5 = np.percentile(action, 5, axis=0)
    a_p95 = np.percentile(action, 95, axis=0)

    drift = np.mean(np.abs(action - state))
    drift_per_dim = np.mean(np.abs(action - state), axis=0)

    flags: list[str] = []
    near_constant: list[str] = []
    extreme_pegged: list[str] = []
    high_drift: list[str] = []

    span = a_max - a_min
    median_span = float(np.median(span)) if span.size else 0.0

    for i, name in enumerate(names):
        if a_std[i] < 1e-3:
            near_constant.append(name)
        if median_span > 1e-3 and span[i] < median_span * 0.05:
            near_constant.append(f"{name}(span)")
        if drift_per_dim[i] > max(0.05, span[i] * 0.2):
            high_drift.append(f"{name}({drift_per_dim[i]:.3f})")

    if near_constant:
        flags.append(f"움직임 거의 없음: {sorted(set(near_constant))[:6]}")
    if extreme_pegged:
        flags.append(f"한쪽 끝 saturation: {extreme_pegged[:6]}")
    if drift > max(0.1, median_span * 0.25):
        flags.append(f"전체 state-action drift 평균 {drift:.3f} 큼 (leader-follower 추적 불량 의심)")
    if high_drift:
        flags.append(f"dim별 drift 큼: {high_drift[:6]}")

    per_dim = []
    for i, name in enumerate(names):
        per_dim.append({
            "dim": name,
            "min": float(a_min[i]), "max": float(a_max[i]),
            "p5": float(a_p5[i]), "p95": float(a_p95[i]),
            "std": float(a_std[i]),
            "drift": float(drift_per_dim[i]),
        })

    summary = f"{n_dims}-dim, 평균 drift {drift:.4f}, 평균 span {median_span:.3f}"
    return CheckResult(
        "액션/상태 통계",
        not flags,
        summary,
        flags=flags,
        details={"per_dim": per_dim, "drift_total": float(drift)},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="LeRobot 데이터셋 품질 자동 검증")
    parser.add_argument("--root", type=str,
                        default=str(Path(__file__).parent.parent / "datasets" / "store_play_v1"),
                        help="LeRobot 데이터셋 로컬 루트 (기본: ./datasets/store_play_v1, record_episodes.py와 일치)")
    parser.add_argument("--repo-id", type=str, default="minssuung/store_play_v1",
                        help="repo_id (로컬 로드 식별용)")
    parser.add_argument("--expect", type=int, default=None,
                        help="기대 에피소드 수 (예: 25). 미지정 시 단순 보고만")
    parser.add_argument("--expect-task", type=str, default=None,
                        help="기대 task 문자열 (예: '딸기 줘')")
    parser.add_argument("--target-s", type=float, default=None,
                        help="에피소드당 목표 길이(초). 평균이 이 값에서 ±30%% 벗어나면 flag")
    parser.add_argument("--report", type=str, default=None,
                        help="JSON 리포트 출력 경로 (미지정 시 stdout 요약만)")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not root.exists():
        print(f"ERROR: root 경로 없음: {root}", file=sys.stderr)
        return 2
    info_json = root / "meta" / "info.json"
    if not info_json.exists():
        print(
            f"ERROR: {info_json} 없음 — 아직 record가 안 된 빈 디렉토리로 보임.\n"
            "       이 상태로 LeRobotDataset를 열면 HF Hub에서 다운로드를 시도함.\n"
            "       record 한 번 돌린 후 다시 실행하세요.",
            file=sys.stderr,
        )
        return 2

    print(f"데이터셋 로드: {root}")
    ds = LeRobotDataset(args.repo_id, root=root)
    print(f"  fps={ds.meta.fps}, episodes={ds.meta.total_episodes}, frames={ds.meta.total_frames}")
    print(f"  video_keys={ds.meta.video_keys}")
    print()

    results = [
        check_episode_count(ds, args.expect),
        check_episode_lengths(ds, args.target_s),
        check_video_integrity(ds),
        check_task_uniqueness(ds, args.expect_task),
        check_action_state_stats(ds),
    ]

    print("=" * 60)
    for i, r in enumerate(results, 1):
        print(f"[{i}/{len(results)}] {_fmt_flag(r.passed)}  {r.name}: {r.summary}")
        for flag in r.flags:
            print(f"        ⚠ {flag}")
    print("=" * 60)

    n_fail = sum(1 for r in results if not r.passed)
    if n_fail == 0:
        print("==> PASS (모든 체크 통과)")
    else:
        print(f"==> FAIL ({n_fail}개 체크 실패) — 다음 세션 진행 전 원인 확인")

    if args.report:
        report_path = Path(args.report).expanduser().resolve()
        report_path.write_text(json.dumps(
            {"passed": n_fail == 0,
             "checks": [{"name": r.name, "passed": r.passed, "summary": r.summary,
                         "flags": r.flags, "details": r.details} for r in results]},
            indent=2, ensure_ascii=False,
        ))
        print(f"리포트: {report_path}")

    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
