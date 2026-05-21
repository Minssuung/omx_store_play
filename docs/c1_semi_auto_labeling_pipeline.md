# C1 — Semi-auto 라벨링 파이프라인 설계

작성: 2026-05-13 (노트북 Claude)
배경: zero-shot detector 3종(grounding-dino-tiny/base, owlv2)이 우리 장난감을 grounding 못 함 (top view target>non-target: 0~2/10). C1을 위해 **detector 자체를 우리 도메인에 fine-tune** 필요.

## 한 줄 요약

우리 데이터셋의 task 정보(어떤 객체를 픽업하는지)와 robot state(그리퍼 위치)를 weak supervision으로 활용하여, **라벨링 시간을 1-2시간으로 압축** → fine-tuned YOLO/Grounding-DINO로 C1 전처리 가능하게 함.

## 파이프라인 단계

```
[Step 1] Sampling — 데이터셋에서 라벨링용 프레임 추출
    - 각 task × N프레임 = 총 5N장
    - 무작위 추출 + 그리퍼 close-up 직전 프레임 포함
        ↓
[Step 2] Auto seed — best detector(gd-base)로 후보 bbox 생성
    - 5객체 각각 top-K bbox + confidence
    - 추가: task hint (이 frame의 task = strawberry → strawberry bbox 우선순위)
        ↓
[Step 3] Gripper proximity hint — 그리퍼 위치 근처 객체 = target 후보
    - observation.state에서 그리퍼 좌표 추출 (forward kinematics)
    - 좌표를 카메라 평면에 projection (extrinsic calibration 필요)
    - 그리퍼 근처 bbox는 신뢰도 높게 표시
        ↓
[Step 4] 사람 교정 (labelImg)
    - 자동 시드 bbox를 미리 로드
    - 사용자는 잘못된 것 수정 + 누락된 것 추가
    - YOLO 포맷으로 저장
        ↓
[Step 5] Detector fine-tuning
    - 옵션 A: YOLOv8n (closed-set, 5클래스, 가볍고 빠름)
    - 옵션 B: Grounding-DINO fine-tune (open-vocab 유지)
    - 학습 데스크탑 RTX 5090에서 30-60분
        ↓
[Step 6] 검증 — verify_grounding_dino_v2.py 재실행
    - target > non-target 비율 측정
    - 90%+ 되면 C1 진행
```

## 결정해야 할 항목

| 항목 | 옵션 | 권장 | 이유 |
|------|------|------|------|
| **라벨 장수/객체** | 30 / 50 / 100 | **50** (총 250장) | 1-2h 안에 가능, fine-tune 충분 |
| **샘플링 전략** | 무작위 / task별 / pick 직전 frame | task별 + pick 직전 혼합 | 다양한 위치 + 핵심 시점 |
| **라벨링 도구** | labelImg / CVAT / 자체 streamlit | **labelImg** | 가장 가볍고 빠른 설치, YOLO 포맷 출력 |
| **fine-tune 대상** | YOLOv8n / Grounding-DINO / RT-DETR | **YOLOv8n** | 5클래스 고정, 추론 빠르고 정확. 새 객체 추가 시 재학습 |
| **gripper hint 사용** | yes / no | **나중에** | extrinsic calibration 필요 → 1차에선 detector 시드만 |

## 1차 진행안 (단순화)

complexity 최소화한 1차 안:
1. 각 task의 첫 episode에서 **균등 간격으로 50 frame 추출** × 5 task = 250장
2. 각 frame의 **top 카메라**만 (wrist는 단일 객체 클로즈업이라 라벨링 의미 작음)
3. **gd-base 시드** bbox를 labelImg에 미리 로드
4. 사용자가 교정 → YOLO 포맷 저장
5. YOLOv8n fine-tune (5090 30분)
6. 검증 → C1 진행

gripper proximity hint, 다양한 episode 샘플링 등은 1차 결과 본 뒤 결정.

## 위험 / 대안

- **장난감 외형이 episode별로 같음 (위치만 달라짐)** → 50장이면 overfitting 위험 적음. 다양한 episode에서 뽑으면 안전
- **labelImg 시드 자동 로드 가능?** → labelImg는 YOLO `.txt` 파일을 미리 두면 로드함. 가능
- **gd-base 시드 정확도가 낮음** → top view에서 target>non-target 2/10이라 시드가 노이즈 많음. 사용자가 시드 무시하고 빈 캔버스에서 시작하는 게 더 빠를 수도 있음. → **대안**: SAM2로 모든 객체 mask 자동 추출 후 사람이 클래스만 지정 (mask는 정확함)

## 다음 액션

사용자 결정 필요:
1. 라벨 장수 (제안 50/객체)
2. 라벨링 도구 (제안 labelImg)
3. 시드 전략 (gd-base bbox / SAM2 mask / 빈 캔버스)
4. fine-tune 대상 (제안 YOLOv8n)

확인 후 Step 1(샘플링 스크립트)부터 시작.
