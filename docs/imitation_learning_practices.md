# 모방학습 / VLA 데이터 수집 — 현업 관행 노트

> **출처와 한계**: 이 문서는 Claude가 학습한 내용 기반의 정리이며, 직전 fact-check 세션에서 WebSearch 권한이 막혀 SmolVLA 논문(arxiv 2506.01844) / OXE 데이터셋 카드 / svla_so100 등 공개 데이터셋의 instruction 통계를 직접 확인하지는 못했습니다. 단정한 표현(특히 "표준", "압도적", "현업 디폴트")은 추정일 수 있으니, WebSearch 권한이 풀리거나 사용자가 직접 출처를 본 후 보강 권장. 코드 동작 관련 사실(LeRobot 라이브러리 부분)은 별도로 코드로 확정됨 — 출처 명시.

## 1. 시연 수집 단계 — 한 에피소드 = 한 task 라벨이 디폴트

대부분의 공개 모방학습/VLA 데이터셋은 시연 시점에 자연어 instruction을 **에피소드당 1개**만 부여합니다. frame별/구간별로 라벨을 갈아붙이는 방식은 일반적이지 않습니다.

| 데이터셋/연구 | 시연 단위 라벨링 |
|--------------|----------------|
| RT-1, RT-2, RT-X | 한 에피소드 = 한 자연어 instruction |
| OpenVLA / OXE (Open X-Embodiment) | 동일 |
| ALOHA / Mobile ALOHA | 동일 |
| DROID (Stanford 76K demos) | 동일 |
| BC-Z (Berkeley) | 동일, 사후 다양화 별도 |
| LeRobot 공식 데이터셋 (svla_so100 등) | 동일 (lerobot-record CLI도 single_task 1개만 받음 — 코드 확정: `lerobot_record.py:466`) |

**왜 그렇게 하나** (추정): 시연 속도가 매번 다르고 작업자에게 라벨 전환 부담을 추가하면 시연 자체의 품질이 떨어집니다. 현업 직관상 라벨 정확도보다 **시연의 자연스러움/다양성**이 학습 성능에 더 큰 영향을 준다고 봅니다.

## 2. Sub-task 분해는 보통 "사후 처리"

한 시연 안에서 단계 분해(예: "집기" → "이동" → "놓기" → "home 복귀")가 필요해도, 시연 시점이 아니라 **시연 이후 단계**에서 처리하는 게 디폴트입니다.

| 방식 | 설명 | 어디서 자주 봄 |
|------|------|--------------|
| **사후 라벨링 (LLM/VLM 자동)** | 영상을 GPT-4V / Gemini 같은 VLM에 넣어 "각 구간의 sub-task 설명해줘" → 자동 분해 | 최근 2-3년 트렌드. SayCan, RoboFlamingo 계열 |
| **사후 라벨링 (사람 annotation)** | 데모 영상을 사람이 보고 시간 구간별 라벨 추가 (보통 crowdsourcing 또는 인턴) | 대규모 데이터셋 |
| **계층적 정책** | sub-task 라벨 없이 시연하되 모델 자체를 **high-level planner + low-level policy** 두 단계로 | SayCan, Code as Policies, RT-H, π0 |
| **자동 trajectory segmentation** | 그리퍼 상태/접촉 센서/속도 변화로 구간 자동 분할 | MimicGen, waypoint 기반 BC 연구 |

## 3. Prompt 다양화는 "paraphrase 증강"이 표준

같은 task에 대해 자연어 표현 변형을 **사후에** 5–20개 생성하고, 학습 시 frame당 paraphrase 중 하나를 sampling합니다.

```
"pick up the strawberry"
   ↓ (GPT/T5로 자동 paraphrase)
   ├─ "grab the strawberry"
   ├─ "lift the red berry"
   ├─ "pick the strawberry up"
   ├─ "take the strawberry"
   └─ ...
```

→ 시연 단계는 단일 instruction으로 깔끔하게, 다양화는 학습 데이터 가공 단계에서.

## 4. "시연 중 라벨 전환" 트리거 — 가능은 하지만 현업에선 드묾

| 옵션 | 현업 빈도 | 평가 |
|------|----------|------|
| 시간 기반 분할 (0~5초 = 집기, 5~10초 = 놓기) | ❌ 거의 안 봄 | 시연 속도 변동성으로 라벨 부정확 |
| 작업자 키보드/페달 트리거 | ❌ 거의 안 봄 | 시연자 인지 부담, 한두 lab 내부 도구로만 |
| 그리퍼 상태 자동 (닫힘=집기, 열림=놓기) | 🟡 일부 있음 | trajectory segmentation 목적이지 라벨링은 드묾 |
| 사후 처리 (LLM/사람) | ✅ 디폴트 | 위 1, 2 참고 |

## 5. 가장 일반적인 워크플로

```
1. 시연 수집      : 한 에피소드 = 한 task instruction (단순)
       ↓
2. Paraphrase 증강 : 한 instruction을 GPT/T5로 5-20개 변형. 학습 시 sampling
       ↓
3. (선택) 사후 sub-task 라벨링 : VLM 자동 분해 또는 사람 annotation. task가 길거나 hierarchical 필요할 때만
       ↓
4. 학습          : 단일 task or 계층적 정책
```

대부분의 lab은 1+2까지만 하고, 3은 task가 정말 길 때(1분+)만 추가.

## 6. 우리 프로젝트(omx_store_play) 적용

가게놀이 task는 짧음 (5–15초). 1+2면 충분합니다.

- **1차 수집**: 단일 task per episode (표준 `lerobot-record`, `scripts/record_episodes.py` 그대로)
- **2차 (학습 후 평가에서 paraphrase 약하면)**: `config/items.yaml`에 `prompts: [...]` 리스트 추가 + `record_episodes.py`에서 세션 분할 호출. 같은 물건 20개를 3-5개 paraphrase로 분산 수집.
- **3차 (필요 시점 도달하면)**: sub-task 라벨링 — 사후 LLM 자동 분해 검토

→ 시간 기반 / 키 트리거 / 그리퍼 자동 라벨링은 우리 프로젝트엔 어울리지 않습니다.

## 7. 코드 확정 사실 (출처 명시)

이 부분은 fact-checker가 LeRobot v0.5.1 소스로 확정한 사실입니다 (web 의존성 없음).

- **lerobot-record CLI는 한 record 세션 동안 task 문자열을 변경할 수 없음**: `lerobot_record.py:466` `frame = {..., "task": single_task}` — `single_task`는 record 함수 인자로 고정 주입(L307, L606), 루프 내 변경 경로 없음.
- **LeRobotDataset.add_frame은 frame dict의 "task" 키를 그대로 받음**: `dataset_writer.py:183` `self.episode_buffer["task"].append(frame.pop("task"))`. 이론상 frame별 다른 task 저장은 가능하나 CLI는 안 씀.
- **SmolVLA는 (image + state + language) → action chunk**: `modeling_smolvla.py:285-291` `_get_action_chunk`가 image/state/language를 batch로 함께 받음. 즉 같은 instruction이라도 observation이 다르면 다른 액션 학습 가능.
- **SmolVLA에 손/세그멘테이션 별도 처리 없음**: SigLIP+SmolVLM2가 raw image를 그대로 embed. → 손이 등장하는 데이터를 일관되게 모아주면 모델이 자연스럽게 패턴 학습.

## 8. 자주 빠지는 함정

- ❌ "프롬프트가 같으면 학습이 같은 매핑만 학습해서 다양성이 없다" — **틀림**. 입력에 observation이 있어 같은 prompt + 다른 obs → 다른 action 학습 가능 (위 7번 SmolVLA 구조 참고).
- ❌ "프롬프트 다양화를 시연 단계에서 키 트리거로 해야 한다" — **틀림**. 사후 paraphrase 증강이 디폴트.
- ❌ "Sub-task 라벨이 학습 정확도에 직결된다" — 부정확. 짧은 task엔 보통 효과 미미. hierarchical 모델 구조 자체가 더 중요.
- ✅ **진짜 다양성은 observation 차원**: 물건 위치 / 자세 / 시작 손 위치 / 방해물 / 조명 / 시연 스타일. 같은 prompt 20개라도 이런 차원이 다양하면 학습이 풍부해짐.

## 부록: 검증되지 않은 단정 표현 — WebSearch 권한이 풀리면 보강할 항목

- "RT-2/OpenVLA/SmolVLA 등 한 instruction당 수십~수백 시연이 표준" — 검증 못 함. 데이터셋 카드 통계로 확정 필요
- "사후 라벨링이 현업 디폴트" — 일반 직관, 정량 통계 미확보
- 위 표의 빈도 라벨 (✅/🟡/❌)은 정성적 인상 — 정량 출처 없음
