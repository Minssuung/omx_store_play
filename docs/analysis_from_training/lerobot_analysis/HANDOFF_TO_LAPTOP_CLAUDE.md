# 노트북 Claude에게 — 핸드오프 문서

작성: 학습 머신(`192.168.0.132`)의 Claude
날짜: 2026-05-13
사용자: minsung (c20751651@gmail.com)

---

## 한 줄 요약

SmolVLA 모델을 학습하고 grounding 검증까지 끝낸 상태. 이제 **노트북에서 해야 할 작업이 2가지**: (1) C1 — 추론 시 Grounding-DINO 전처리, (2) A2 — 단일 객체 episode 데이터 추가 수집. B1(재학습)은 학습 머신 담당.

---

## 컨텍스트 (지금까지 한 것)

### 1. 학습 완료된 모델
- **모델 repo:** [`minssuung/store_play_smolvla_en`](https://huggingface.co/minssuung/store_play_smolvla_en) (Hub에 push 완료)
- **베이스:** `lerobot/smolvla_base` (SmolVLM2-500M + flow-matching action expert)
- **데이터셋:** [`minssuung/store_play_v1_en`](https://huggingface.co/datasets/minssuung/store_play_v1_en) — 250 episode, 5 task 균등, 영어 prompt
  - tasks: `give me strawberry / broccoli / grapes / kiwi / pineapple`
  - 카메라 3대: `top`, `wrist_left`, `wrist_right`
  - 로봇: `bi_omx_follower` (양팔, 12-dim action: 왼팔 6 + 오른팔 6)
  - 데이터 수집 시 객체 **위치는 무작위화됨** (좋은 점)
- **학습 설정:** 60K step, batch 16, lr 1e-4 cosine decay → 2.5e-6, 약 6시간
- **최종 loss:** 0.048 (안정 수렴)

### 2. 발견된 문제 — Grounding 약함

검증 결과(`lerobot_analysis.zip` 참고):
- **Grounding accuracy: 60%** (random 20% 대비 3배, 이상치 90% 대비 30%p 부족)
- 모델이 객체를 **2 그룹**으로만 분류:
  - Group A: strawberry, kiwi, pineapple
  - Group B: broccoli, grapes
- **kiwi가 가장 약함** — V3-A 평가에서 0% (모두 broccoli/grapes로 헷갈림)
- 실기 예상 성공률 **50~60%**

검증 자료는 zip 안에 정리되어 있음:
- `01_summary_slides/` — 발표용 슬라이드 3장
- `02_action_analysis/` — prompt별 action chunk 비교
- `03_attention_analysis/` — VLM/expert attention 시각화
- `04_grounding_validation/` — V1/V2/V3 수치 검증
- `05_misc/` — 보조 자료


### 3. 합의된 해결책 (A2 + B1 + C1)

| 해결책 | 단계 | 어디서 | 우선순위 |
|---|---|---|---|
| **C1** | 추론 시 Grounding-DINO 전처리 | **노트북** | ⭐ 가장 빠름 — 먼저 |
| **A2** | 단일 객체 episode 추가 수집 | **노트북 + 로봇** | 근본 해결 |
| **B1** | bbox aux loss + 재학습 | **학습 머신** | 근본 해결 |

---

## 노트북에서 해야 할 일

### 작업 1: C1 — Grounding-DINO 추론 전처리 (먼저 진행)

**목적:** SmolVLA에 카메라 이미지를 그대로 주는 대신, **prompt 객체 위치를 먼저 detect해서 crop/mask** 후 입력. 모델이 산만하게 5개 객체 모두 보지 않도록 grounding을 외부 모델로 보강.

**구현 흐름:**
```python
# 의사 코드
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
det_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
det_model = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny")

policy = SmolVLAPolicy.from_pretrained("minssuung/store_play_smolvla_en")

def predict(images, state, prompt):  # prompt = "give me strawberry"
    target = prompt.replace("give me ", "")  # "strawberry"
    for cam_name in ["top", "wrist_left", "wrist_right"]:
        # 1) Grounding-DINO로 target 위치 검출
        boxes = run_dino(images[cam_name], text=target)
        # 2) Mask non-target regions (또는 crop + resize)
        images[cam_name] = mask_outside_boxes(images[cam_name], boxes)
    # 3) 마스킹된 이미지로 SmolVLA 추론
    return policy.predict_action_chunk(images, state, prompt)
```

**옵션 비교:**
- Crop: bbox만 잘라서 resize → 해상도 손실 작음, 다만 SmolVLA 학습 분포와 다른 형태 (위험)
- Mask: bbox 외부를 검은색/회색으로 → 학습 분포 변화 작음 (권장)
- Highlight: bbox 외부를 어둡게 (50% alpha) → 가장 안전, 정보 다 보존하면서 attention 유도

**검증 방법:** 학습 머신에서 만든 `grounding_validation_v3.py` 같은 스크립트를 노트북에서 다시 실행하되 C1 전처리를 적용. 정확도가 60%에서 얼마나 오르는지 측정. 학습 머신에 결과 공유.

**필요한 패키지:**
```bash
pip install transformers groundingdino-py  # 또는 owl-vit
```

### 작업 2: A2 — 단일 객체 episode 데이터 수집

**목적:** 현재 데이터셋은 모든 episode에 5개 객체가 다 있음. 단일 객체만 있는 episode를 추가해서 "이 객체 = strawberry"라는 grounding을 picking 행동과 분리해서 학습 가능하게 함.

**수집 프로토콜 (제안):**
- 객체당 **50 episode**, 5종 = 250 episode 추가
- 트레이에 그 객체만 단독 배치 (위치는 무작위)
- 같은 prompt 표현 사용: `"give me strawberry"`, etc.
- 카메라 setup, robot, fps 등은 기존 데이터셋과 동일하게
- 새 데이터셋 repo로 push (예: `minssuung/store_play_v2_single_object`) 또는 기존 repo에 append

**중요:** 데이터 수집 후 Hub에 push되면 학습 머신에 알려주세요. 학습 머신에서:
1. 새 데이터셋과 기존 데이터셋을 합쳐서 다시 학습
2. 또는 B1(bbox aux loss)과 함께 같이 fine-tune

---

## 책임 분담 — 작업이 겹치지 않도록

**중요한 메모리:** 사용자는 머신 간 작업 분담을 명확히 합니다. **다른 머신이 이미 한 작업은 임의로 또 하지 마세요.** 항상 사용자에게 확인.

| 작업 | 노트북 Claude (당신) | 학습 머신 Claude (나) |
|---|---|---|
| HF Hub 모델/데이터셋 관리 (tag, push, repo 생성) | ✅ 담당 | ❌ 하지 않음 |
| 데이터 수집 (A2) | ✅ 담당 | ❌ |
| 추론 파이프라인 (C1) | ✅ 담당 | (검증용 inference만) |
| 모델 학습 (B1 포함) | ❌ | ✅ 담당 |
| Grounding 검증 스크립트 | (재실행만) | ✅ 작성 |

겹치는 작업이 있으면 **사용자에게 먼저 확인**.

---

## 학습 머신에 있는 자료 가져가기

학습 머신에 분석 결과 + 스크립트가 있습니다. 노트북에서:

```bash
# 분석 그림 + README 패키지 (14MB)
scp minsung@192.168.0.132:/tmp/lerobot_analysis.zip ~/Downloads/

# 또는 브라우저: http://192.168.0.132:8888/lerobot_analysis.zip
# (학습 머신에 http.server PID 3781910 가동 중)

# 검증 스크립트들 (C1 검증에 참고)
scp minsung@192.168.0.132:/tmp/grounding_validation_v3.py ~/lerobot/
scp minsung@192.168.0.132:/tmp/attention_viz_all_visible.py ~/lerobot/
```

학습 머신의 분석 자료 위치:
- `/tmp/grounding_validation_v3.py` — 정확도 검증 (V3, n=75) — C1 검증에 재사용
- `/tmp/attention_viz_all_visible.py` — Expert cross-attention 추출
- `/tmp/compare_prompts_v2.py` — Prompt별 action chunk 비교
- `/tmp/lerobot_analysis/` — 그림 + README

---

## 모델/데이터 위치 빠른 참조

| 자원 | 위치 |
|---|---|
| 학습된 모델 (영어) | https://huggingface.co/minssuung/store_play_smolvla_en |
| 학습된 모델 (한국어, 234 ep만) | https://huggingface.co/minssuung/store_play_smolvla |
| 데이터셋 (영어, 250 ep) | https://huggingface.co/datasets/minssuung/store_play_v1_en |
| 데이터셋 (한국어, 250 ep, 일부 손상 있음) | https://huggingface.co/datasets/minssuung/store_play_v1 |
| wandb (영어 학습) | https://wandb.ai/a20751651-edinedu/store_play_smolvla_en |

**한국어 v1 데이터셋은 wrist_left/file-007.mp4가 손상.** 그래서 ep 74-89 (브로콜리 16개) 사용 불가. 영어 v1_en은 깨끗함.

---

## 사용자 정보

- 이메일: c20751651@gmail.com
- 로봇/데이터 setup은 노트북 측에서 운용 (사용자가 직접 데이터 수집)
- 한국어 사용자 — 응답은 한국어로
- 머신 분담을 중시 (위 책임 분담 표 준수)

---

## 시작할 때 사용자에게 확인할 것

1. "C1 (Grounding-DINO 전처리)부터 prototype 시작할까요, 아니면 A2 (데이터 수집) 먼저 계획 잡을까요?"
2. C1 진행 시: Grounding-DINO 모델 크기 (tiny/base/large), GPU 메모리 여유 확인
3. A2 진행 시: 수집할 episode 수, push 경로 결정

