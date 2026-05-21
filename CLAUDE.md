# 유치원 가게놀이 로봇 프로젝트

## 프로젝트 개요

유치원에서 아이와 가게놀이를 하는 로봇.
아이가 "딸기 줘", "차 줘" 등 요청하면 OMX 로봇이 해당 물건을 서빙한다.

**핵심 기술**: SmolVLA (450M) — language-conditioned VLA 모델.
하나의 모델이 언어 프롬프트에 따라 다른 물건/동작을 수행.

**일정**: 1주일

## 하드웨어

### 듀얼 암 구성 (Bimanual)
- **Follower Left**: OpenManipulator-X (OMX), 4-DOF + 그리퍼
  - 포트: `/dev/omx_left_follower` (serial: C69AD0E0)
  - 모터 IDs: 11-16
- **Follower Right**: OpenManipulator-X (OMX), 4-DOF + 그리퍼
  - 포트: `/dev/omx_right_follower` (serial: 2C9AE974)
  - 모터 IDs: 11-16
- **Leader Left**: OMX leader arm (텔레오퍼레이션용)
  - 포트: `/dev/omx_left_leader` (serial: F9180CB9)
  - 모터 IDs: 1-6
- **Leader Right**: OMX leader arm (텔레오퍼레이션용)
  - 포트: `/dev/omx_right_leader` (serial: 19E9DF25)
  - 모터 IDs: 1-6

### 카메라 (3대)
- **탑뷰**: `/dev/cam_top` (USB 2.0 Camera), 640x480 @ 30fps
- **Wrist Left**: `/dev/cam_wrist_left` (Innomaker-U20CAM-720P), 640x480 @ 30fps
- **Wrist Right**: `/dev/cam_wrist_right` (Innomaker-U20CAM-720P), 640x480 @ 30fps

### udev symlink
- `/etc/udev/rules.d/99-omx.rules` — 암 4개 시리얼 매핑
- `/etc/udev/rules.d/99-omx-cameras.rules` — 카메라 USB 포트 매핑

### 소품
- 장난감 과일: 브로콜리, 포도, 키위, 딸기
- 장난감 음식: 파인애플
- 찻잔, 주전자 (장난감)
- 접시, 미끄럼 방지 매트

## 소프트웨어 스택

- **OS**: Ubuntu 24.04
- **ROS2**: Jazzy Jalopy
- **LeRobot**: **원본 HuggingFace LeRobot v0.5.1** (기본)
  - 경로: `/home/kyle/lerobot-upstream` (editable install)
  - venv: `/home/kyle/venv/store_play`
  - bimanual OMX: 커스텀 bi_omx wrapper 추가 (4파일, 원본에 없음)
  - **폴백 정책 — ROBOTIS fork 전환 조건**:
    원본 v0.5.1 + bi_omx 포팅으로 다음 중 하나가 검증되면 ROBOTIS fork(venv `/home/kyle/venv/il`)로 전환:
    1. OMX teleop / record / 학습 / 추론 중 하나가 원본에서 동작 불가로 확인됨
    2. 위 차단 요인이 bi_omx 포팅 코드 수정만으로는 반나절(≈4시간) 내 못 풀림
    3. ROBOTIS fork에서 동일 기능이 동작함이 확인됨
    전환 시 이 줄 갱신 + 메모리 갱신 + DO/DON'T 섹션 갱신.
- **Python**: 3.12
- **PyTorch**: 2.10.0+cu128
- **Transformers**: v5.8.0
- **학습 모델**: SmolVLA (VLM 기반, language conditioning 내장)
  - Backbone: SmolVLM2-500M-Video-Instruct
  - 전체 ~450M 파라미터
- **추론 머신 (노트북)**: MSI Pulse 16 AI C1VGKG
  - CPU: Intel Core Ultra 9 185H (22 thread), RAM 32GB
  - GPU: NVIDIA GeForce RTX 4070 Laptop (8GB VRAM, Compute 8.9 / Ada Lovelace)
  - 드라이버 595.58.03, CUDA 13.2
  - 역할: 데이터 수집(teleop), SmolVLA 추론 (bf16 ~0.9GB → 충분)
  - 하드웨어(OMX 4암 + 카메라 3대)는 이 머신에 직결
- **학습 머신 (데스크탑)**: NVIDIA GeForce RTX 5090 (24GB VRAM)
  - 역할: SmolVLA fine-tuning (전체 파라미터 학습 가능)
  - 데이터셋은 HuggingFace Hub (`minssuung/store_play_v2_en`, 현재 단일객체 수집중) 경유로 노트북 → 데스크탑 전송
  - 학습된 체크포인트는 동일 경로로 노트북에 다시 가져와 추론
- **ROS2 사용 시**: `source /opt/ros/jazzy/setup.bash` 먼저 실행 필요

### bi_omx 포팅 관련 주의
- `bi_omx_follower`, `bi_omx_leader`는 원본에 없는 커스텀 코드
- `lerobot-upstream/src/lerobot/robots/bi_omx_follower/` 에 수동 복사됨
- 원본 업데이트 시 다시 복사해야 함
- GR00T 정책에 Python 3.12 호환 버그 있어서 `policies/__init__.py`에서 주석 처리함 (우리는 GR00T 안 씀)

### OMX 캘리브레이션 — 별도 절차 불필요
- OMX는 **pre-calibrated** 모터(절대 인코더). 별도 캘리브레이션 절차/`lerobot-calibrate` 사전 실행 **불필요**.
- 코드 근거: `omx_follower.py:88-101` docstring — "If no calibration file exists, use factory default values (homing_offset=0, range_min=0, range_max=4095)"
- 첫 `connect()`에서 캘리브레이션 파일 없으면 `calibrate()`가 자동 호출되어 팩토리 기본값을 모터에 쓰고 저장 (인터랙티브 진입 X, 사용자 입력 대기 X)
- 따라서 `~/.cache/huggingface/lerobot/calibration/...`에 JSON 0개여도 정상. 첫 record 실행 후 자동 생성됨.
- 만약 모터 값이 의심스러우면(드물지만) `lerobot-calibrate`로 재실행 가능 — 평소엔 건드리지 말 것.

## 태스크 정의

### 서빙 물건 (config/items.yaml에서 관리, 확장 가능)
| 물건 | 한국어 | 태스크 유형 | 프롬프트 |
|------|--------|-----------|---------|
| broccoli | 브로콜리 | pick_and_serve | "give me broccoli" |
| grape | 포도 | pick_and_serve | "give me grape" |
| kiwi | 키위 | pick_and_serve | "give me kiwi" |
| strawberry | 딸기 | pick_and_serve | "give me strawberry" |
| pineapple | 파인애플 | pick_and_serve | "give me pineapple" |
| teacup | 찻잔 | hand_cup | "찻잔 줘" (보류, items.yaml 영어화 미진행) |
| teapot | 주전자 | pour_tea | "give me some tea" |

> prompt 컬럼은 대표 prompt 한 개만 표시. 실제 학습/추론에는 `config/items.yaml`의 `paraphrases_en` 4종을 순환 사용 (예: teapot은 tea/juice/milk/please tea). grape 단/복수 규칙은 아래 "v2_en — 단일 객체 시연" 섹션 주석 참고.

### 태스크 유형
| 유형 | 설명 | 난이도 |
|------|------|--------|
| pick_and_serve | 물건 집어서 접시에 놓기 | 낮음 |
| hand_cup | 찻잔 집어서 건네기 | 낮음 |
| pour_tea | 주전자로 찻잔에 차 따르기 | 높음 (정밀 제어) |

## 프로젝트 구조

```
omx_store_play/
├── CLAUDE.md                    # 이 파일
├── .gitignore
├── config/
│   ├── camera_calibration.yaml  # 카메라 설정
│   ├── items.yaml               # 물건 목록 + 프롬프트 (확장 가능)
│   └── target_positions.yaml    # 서빙 위치 좌표
├── scripts/
│   ├── record_episodes.py                # v1_en 시연 수집 (다중 객체, 보존용)
│   ├── record_episodes_single_object.py  # v2_en 시연 수집 (단일 객체 + paraphrase 순환)
│   ├── view_cameras.py                   # 카메라 실시간 뷰어
│   ├── verify_setup.sh                   # 환경 체크
│   └── test_inference.py                 # SmolVLA 추론 테스트
├── datasets/
│   ├── store_play_v1_en/             # 다중 객체 (250ep, 보존, 학습 미사용)
│   ├── store_play_v2_en/             # pick_and_serve 단일 객체 (수집 중)
│   └── store_play_pour_tea_en/       # pour_tea 단일 객체 (4 paraphrase × 15ep = 60ep, 수집 단계 진입)
├── models/
│   └── store_play_smolvla_en_phase1/  # v1_en에서 finetune된 체크포인트
└── .claude/
    ├── settings.json
    └── hooks/
        └── session_brief.sh
```

## 전체 파이프라인

```
[아이 음성] → [STT (나중에 추가)] → [텍스트 명령]
                                         ↓
                                  [프롬프트 매핑]
                                    items.yaml 참조
                                         ↓
                                    [SmolVLA 추론]
                                   language-conditioned
                                         ↓
                                  [OMX bimanual 실행]
                                         ↓
                                    [서빙 완료]
```

### 실행 진입점 (코드 예시 의도적 제외)
- 데이터 수집 (v1_en, 보존): `lerobot-record` CLI (`scripts/record_episodes.py`가 wrapping)
- 데이터 수집 (v2_en, 단일 객체 + paraphrase 순환): `scripts/record_episodes_single_object.py`가 `lerobot-record`를 paraphrase별 세션으로 분할 wrapping
- 학습: `lerobot-train` CLI (아래 "모델 학습" 섹션)
- 추론: `lerobot.scripts.eval` 또는 `SmolVLAPolicy.from_pretrained(...).select_action(batch)` — observation/언어 토크나이즈는 LeRobot 내부에서 처리 (직접 batch 키 조립 금지, 라이브러리 헬퍼 사용)
- 코드 예시는 의도적으로 두지 않음: Claude가 변형/간소화한 예시로 위장 사실을 만드는 것을 방지 (코딩 규칙 > LeRobot 라이브러리 우선 사용 참고). 실제 사용법은 `lerobot-<cmd> --help` 또는 LeRobot 소스 직접 참조.

## 모델 학습

### SmolVLA Fine-tuning (데스크탑 RTX 5090 24GB 기준)

```bash
# 현재 단계: v2_en (단일 객체 + paraphrase) 학습
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --dataset.repo_id=minssuung/store_play_v2_en \
  --batch_size=16 \
  --steps=20000
```

> v1_en 재학습이 필요한 경우에만 `--dataset.repo_id`를 `minssuung/store_play_v1_en`으로 바꿔 사용.

### Fine-tuning 설정

| 설정 | 기본값 (24GB) | 이유 |
|------|--------|------|
| `freeze_vision_encoder` | **False** | 장난감 외형(브로콜리·찻잔 등)이 실세계 사전학습 분포와 달라서 비전도 적응 필요 |
| `train_expert_only` | **False** | 24GB면 action expert + VLM 백본 동시 학습 가능 |
| `batch_size` | 16 | 24GB 한도, OOM 발생 시 8로 낮추고 `--steps` 비례 증가 |
| `steps` | 20000 | 250 episode 기준 적정. 부족하면 30000까지 |
| precision | bf16 | Ada/Blackwell 지원, 안정적 학습 |

> **노트북(8GB)에서 학습 시도하는 경우(비상용)**: `--policy.freeze_vision_encoder=true --policy.train_expert_only=true --batch_size=4`로 변경. 비전은 SmolVLM 사전학습 가중치 고정, action expert (~100M)만 학습 — 학습 머신 다운 시 폴백.

### 데이터셋·체크포인트 흐름 (현재 단계: v2_en)

```
[노트북: teleop 수집]   ← record 단계는 로컬만 (push_to_hub=false)
   └─ datasets/store_play_v2_en/  (LeRobot 형식, 로컬, --dataset.root로 명시)
        ↓ 1종 수집 끝날 때마다 또는 하루 단위로 수동 업로드 (별도 단계)
        └─ hf upload minssuung/store_play_v2_en datasets/store_play_v2_en --repo-type dataset
            ↓
            HF Hub: minssuung/store_play_v2_en
                                         ↓
                                  [데스크탑 5090: 학습]
                                  └─ models/store_play_smolvla_en_phase2/
                                       └─ HF Hub 또는 scp로 노트북 전송
                                              ↓
                                       [노트북: 추론]
```

**왜 record와 upload를 분리?**
- record 도중 네트워크 끊김/HF 401로 수집 세션 망치는 사고 방지 (장시간 텔레오퍼레이션 작업이라 비용 큼)
- HF 토큰 미설정 상태에서도 데이터 수집 시작 가능
- 업로드는 일과 마치고 한 번에 — 실패해도 수집한 데이터는 로컬에 안전 보존

**HF 로그인 (업로드 전 1회)**: `hf auth login` (현재 상태: Not logged in)

### 데이터 수집 목표

**현재 진행 단계: v2_en (단일 객체)**.
v1_en (250ep, 다중 객체 장면)은 보존만 — 다음 학습엔 사용하지 않음.

#### v2_en — 단일 객체 시연 (현재 수집 중)
트레이 위에 target 1종만 두고 위치/각도/조명을 다양화. 각 episode마다 트레이 내 물건 위치 변경.
영어 paraphrase 4종을 수집 단계에서부터 라벨로 순환 (1종당 4세션 × 5ep = 20ep).

| 태스크 | 물건 | 시연 수 | paraphrase | 비고 |
|--------|------|--------|------------|------|
| pick_and_serve | 딸기 | 20 | 4종 × 5ep | 단일 객체 |
| pick_and_serve | 브로콜리 | 20 | 4종 × 5ep | 단일 객체 |
| pick_and_serve | 포도 | 20 | 4종 × 5ep | 단일 객체 |
| pick_and_serve | 키위 | 20 | 4종 × 5ep | 단일 객체 |
| pick_and_serve | 파인애플 | 20 | 4종 × 5ep | 단일 객체 |
| **v2_en 합계** | | **100개** | | |

- 수집 도구: `scripts/record_episodes_single_object.py --item <item>` (paraphrase 순환, resume=true로 누적)
- 데이터셋 루트: `datasets/store_play_v2_en/`
- HF repo: `minssuung/store_play_v2_en`
- paraphrase는 `config/items.yaml`의 `paraphrases_en` 리스트에서 로드

**grape 단수/복수 — 학습-추론 prompt 일치 규칙**:
- `store_play_smolvla_en_phase1` (v1_en 학습) 추론 시 → grape는 **복수** `"give me grapes"` 유지
- v2_en 학습 모델 추론 시 → grape는 **단수** `"give me grape"` (items.yaml 갱신됨)
- 이유: v1_en `tasks.parquet`에 `"give me grapes"`로 기록됨. items.yaml의 grape `prompt`만 단수로 바뀌었으므로, 기존 phase1 추론에 자동으로 가져다 쓰면 distribution shift.

#### v1_en (보존, 학습 미사용)
| 태스크 | 물건 | 시연 수 | 비고 |
|--------|------|--------|------|
| pick_and_serve | 5종 | 50 × 5 = 250 | 다중 객체 장면, 영어 단일 prompt |

#### pour_tea — 별도 데이터셋 (`store_play_pour_tea_en`, 수집 단계 진입)
| 태스크 | 물건 | 시연 수 | paraphrase | 비고 |
|--------|------|--------|------------|------|
| pour_tea | 주전자→찻잔 | 60 (4 × 15ep) | tea/juice/milk/please tea | 주전자 1종, 시각 동일·프롬프트만 다양. bimanual(한 팔=찻잔, 다른 팔=주전자). 학습 시 v2_en과 `lerobot-edit-dataset merge`로 합쳐 phase3 ckpt에서 continual fine-tune 예정 |

수집 도구: `scripts/record_episodes_single_object.py --item teapot --episodes_per_prompt 15` (task_type 보고 `store_play_pour_tea_en` 자동 분기).

#### hand_cup — 보류
1차 학습 후 결정. 진행 시:
1. `config/items.yaml`의 teacup 항목에 `paraphrases_en` 추가 + prompt 영어화
2. `scripts/record_episodes_single_object.py`에 `HAND_CUP_ITEMS = ["teacup"]` 분류 추가 + `ALL_ITEMS`에 합치기 + `DATASET_BY_TASK_TYPE`에 `hand_cup` 매핑 (예: `("store_play_hand_cup_en", "minssuung/store_play_hand_cup_en")`) 추가

`config/items.yaml`의 `demos_target`은 v1_en 기준값(50) 유지. v2_en 규모는 래퍼 스크립트의 `--episodes_per_prompt × --num_prompts`로 결정.

## 코딩 규칙

### LeRobot 라이브러리 우선 사용 (학습/추론 코드 작성 규칙)
**원칙**: 학습 / 추론 / 데이터 수집 / 데이터셋 처리 코드는 **항상 LeRobot 라이브러리의 기존 API·CLI·entry point를 직접 호출**한다. Claude는 **자체 구현하거나 간소화한 대체 코드를 제시하지 말 것**.

**구체 적용**:
- 학습: `lerobot-train` CLI 또는 `lerobot.scripts.train` 모듈을 그대로 호출. 자체 학습 루프 작성 금지.
- 데이터 수집: `lerobot-record` CLI 또는 `lerobot.scripts.record` 모듈 그대로. 자체 record 루프 작성 금지.
- 데이터셋 로딩: `LeRobotDataset` 클래스 그대로. 직접 parquet/video 파싱 금지.
- 추론: `policy.select_action(observation)` 표준 API 그대로. 토크나이저·이미지 전처리·액션 후처리를 손으로 다시 짜지 말 것 — `policy` 객체가 이미 처리함.
- 정책 로딩: `<Policy>.from_pretrained(...)` 그대로. state_dict 직접 조작 금지.
- 카메라/로봇 추상화: `make_robot_from_config`, `make_cameras_from_configs` 그대로 사용.

**금지 패턴 (Claude가 흔히 빠지는 함정)**:
- "예시용으로 간단히 쓴 학습 루프" — 진짜 학습이 그 코드로 돌면 분포가 어긋남. 절대 제시 금지.
- "데모용 추론 함수" — 실제 정책 호출과 미세하게 달라 디버깅이 산으로 감. `select_action`만 호출.
- LeRobot 내부 클래스를 우회해서 "더 단순한" 버전을 새로 만드는 것 — 유지보수 부채.

**커스텀이 정당화되는 경우 (필요 시만)**:
1. LeRobot에 해당 기능이 없음을 코드 검색으로 확인 (`grep`/Explore 후 보고)
2. 그 기능이 이 프로젝트에 실제로 필요함을 사용자에게 설명하고 승인받음
3. 가능한 한 LeRobot 패턴을 따라 확장(예: `bi_omx_*` wrapper처럼) — 평행 구현이 아니라 보강
4. 커스텀 파일 위치와 이유를 CLAUDE.md "bi_omx 포팅" 섹션처럼 명시 등록

**보고 방식**:
- 사용자가 "추론 코드 짜줘" 요청 시 → 먼저 `lerobot-train --help` / `policy.select_action` 시그니처 확인 → 라이브러리 호출 코드만 제시
- "직접 구현" 의사가 들면 멈추고 사용자에게 "라이브러리에 X가 없는 듯한데 직접 짤까요?"로 확인 받기

### 스타일
- Python 3.12, 공개 API는 타입 힌트 필수
- ROS2 노드: `rclpy` 사용, 가능한 비동기 콜백
- 로깅: 노드에선 `self.get_logger().info(...)`, CLI 외 `print` 금지

### 네이밍
- 물건 ID: 영어 snake_case (`strawberry`, `pineapple`)
- 한국어 이름은 `items.yaml`에서만 관리
- 태스크 유형: `pick_and_serve`, `pour_tea`, `hand_cup`

### 좌표계
- 카메라 프레임: 이미지 좌표 (px), 원점 좌상단
- 로봇 프레임: OMX 베이스, x-앞, y-왼쪽, z-위 (ROS REP-103)

## 에이전트 작업 가드 (모든 Claude 세션 적용)

이 프로젝트에서 Claude는 **환경 / 배포 / 설정** 카테고리 변경 시 `fact-checker` 서브에이전트를 적극 호출해야 합니다. 사용자 합의 사항이며 모든 세션에 적용됩니다.

### fact-checker 호출 트리거 (변경 직후 필수)
다음 파일/디렉토리 중 하나라도 Edit/Write 한 경우, 해당 변경의 영향도와 회귀 위험을 fact-checker로 독립 검증:
- `CLAUDE.md`
- `.claude/settings*.json`, `.claude/hooks/*`, `.claude/agents/*`
- `config/*.yaml`, `config/*.yml`
- `scripts/verify_*`, `scripts/record_*`, `scripts/*.sh`
- 의존성/환경: `pyproject.toml`, `requirements*.txt`, `.env*`
- 배포: `Dockerfile*`, `docker-compose*`, `deploy/*`
- bi_omx 포팅 코드: `/home/kyle/lerobot-upstream/src/lerobot/{robots,teleoperators}/bi_omx_*`

### 호출 방식
- 메인 에이전트가 "OK / 동작함 / 준비 완료"라고 보고하려는 흐름이면, **그 보고 전에** fact-checker로 검증
- 검증 프롬프트에는 (a) 변경 내용, (b) 메인 에이전트의 결론, (c) "그 결론이 틀릴 수 있는 지점"을 명시해서 반증을 유도
- fact-checker가 critical 이슈를 찾으면 사용자에게 그대로 보고 (메인이 마사지하지 말 것)

### 예외 — 검증 스킵 가능
변경이 trivial(주석/공백/오타)이고 외부 영향이 없으면, 답변에 "fact-check 스킵: 사유 — XX" 한 줄 적고 진행. 단 트리거 파일 자체의 의미 있는 변경은 절대 스킵 금지.

### 강제 메커니즘
- 이 규칙: CLAUDE.md (모든 세션 자동 로드)
- 사용자별 합의: memory의 feedback `fact_checker_active_usage.md`
- 자동 reminder: `.claude/hooks/factcheck_guard.sh` PostToolUse hook이 위 트리거 파일 Edit/Write 시 `additionalContext`로 호출 지시 주입

## DO / DON'T

### DO
- **원본 LeRobot v0.5.1** 사용 (venv: `/home/kyle/venv/store_play`)
- `source /home/kyle/venv/store_play/bin/activate` 후 작업
- pretrained SmolVLA에서 fine-tuning (from scratch 금지)
- 학습은 데스크탑 RTX 5090 (24GB)에서 — 전체 fine-tuning (`freeze_vision_encoder=False`, `train_expert_only=False`)
- 추론은 노트북 RTX 4070 (8GB)에서 — 학습 머신과 분리
- 물건 추가 시 `config/items.yaml`만 수정
- Leader-follower teleop으로 시연 수집
- **학습/추론/데이터 코드는 LeRobot 라이브러리(CLI/API)를 직접 호출** (`lerobot-train`, `lerobot-record`, `LeRobotDataset`, `policy.select_action` 등)
- 안전 최우선 — 유치원 환경, 아이 근처에서 동작

### DON'T
- 폴백 조건 충족 전에는 ROBOTIS fork venv(`/home/kyle/venv/il`)로 전환 금지 — 기본은 원본 v0.5.1 (전환 조건은 위 LeRobot 섹션 참고)
- 커스텀 Dynamixel 드라이버 작성 금지
- 물건 위치 하드코딩 금지 — 비전으로 파악
- ROS2 콜백에서 `time.sleep()` 금지 — 타이머 사용
- **학습 루프/추론 함수/데이터 로더를 Claude가 자체 구현하거나 "예시용으로 간소화" 해서 제시 금지** — LeRobot 라이브러리 호출만. 라이브러리에 없는 게 확인된 경우만 사용자 승인 후 커스텀 (코딩 규칙 > LeRobot 라이브러리 우선 사용 참고)
- OMX 캘리브레이션 사전 절차 강제 금지 — pre-calibrated 모터, 첫 connect에서 자동 처리 (위 OMX 캘리브레이션 섹션 참고)
- 프롬프트 하드코딩 금지 — items.yaml에서 로드
- `lerobot-record` 로컬 viewer 사용 시 `--display_compressed_images=true` 금지 — episode 시작마다 카메라 뷰 freeze. 자세한 원인/검증은 `docs/rerun_camera_freeze.md`

## Git / 커밋 규칙

- 커밋 메시지는 **영어 한 줄**, prefix 필수
- 허용 prefix: `feat`, `fix`, `chore`, `refactor`, `docs`, `test`, `style`, `perf`
- 예시:
  - `feat: add interactive prompts to record_episodes`
  - `fix: pass MJPG fourcc to all wrist cameras`
  - `chore: ignore .claude/settings.local.json`
- Claude attribution (`Co-Authored-By: Claude ...`) 절대 추가하지 말 것 — 푸시한 흔적 남기지 않음
- 사용자가 명시 요청하기 전엔 `git commit` / `git push` 금지 (시스템 룰 유지)
- `--no-verify`, `git commit --amend` 등은 사용자 명시 승인 시에만

## 참고 자료

- SmolVLA 블로그: https://huggingface.co/blog/smolvla
- SmolVLA 논문: https://arxiv.org/abs/2506.01844
- LeRobot OMX 문서: https://ai.robotis.com/omx/setup_guide_lerobot.html
- OMX 매뉴얼: https://emanual.robotis.com/docs/en/platform/openmanipulator_x/

### 도메인 노트 (이 저장소 안)
- `docs/imitation_learning_practices.md` — 모방학습/VLA 데이터 수집 현업 관행 (한 에피소드 = 한 task가 디폴트, paraphrase 증강, sub-task 사후 라벨링). 학습/프롬프트 설계 방향 잡을 때 참고.

## 진행 로그

### Day 1 (날짜: ____)
- [ ] 환경 세팅 (LeRobot 원본 v0.5.1 + bi_omx 포팅, SmolVLA 확인)
- [ ] 하드웨어 점검 (verify_setup.sh)
- [ ] 작업대 세팅 (물건 배치, 접시 위치)
- [ ] 카메라 캘리브레이션

### Day 2-3 (날짜: ____)
- [ ] pick_and_serve 시연 수집 (5종 × 50개 = 250개) — pour_tea / hand_cup은 1차 학습 후 결정

### Day 4 (날짜: ____)
- [ ] 데이터 품질 체크
- [ ] HF Hub에 데이터셋 업로드 (`minssuung/store_play_v2_en`, `minssuung/store_play_pour_tea_en`)
- [ ] 데스크탑 RTX 5090에서 SmolVLA fine-tuning (전체 파라미터, batch=16, steps=20000)
- [ ] 학습된 체크포인트 노트북에 다운로드 → `models/store_play_smolvla_en_phase2/`

### Day 5-6 (날짜: ____)
- [ ] 추론 테스트 (물건별 성공률 측정)
- [ ] 부족한 태스크 추가 수집 + 재학습

### Day 7 (날짜: ____)
- [ ] 전체 시나리오 테스트
- [ ] 데모 영상 촬영
- [ ] STT 통합 검토
