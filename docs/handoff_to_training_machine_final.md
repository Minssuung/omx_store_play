# 학습 머신 핸드오프 — Final (Phase 1: Paraphrase, Phase 2: Mask-as-4th-view)

작성: 노트북 Claude (2026-05-14)
이전 문서: `docs/handoff_to_training_machine_d1_a1.md` (D1+A1) — **폐기. 진단이 잘못된 가설 위에 만들어짐**.

---

## 0. 솔직한 출발점

이 핸드오프는 학계 검증된 처방이 아니라 **시도해보는 실험 묶음**.

- "Brittle Grounding" 논문 (arxiv 2602.24143)이 **SmolVLA grounding을 unsolved 문제로 진단**
- 어떤 fix도 published validation 없음
- 본 plan = 노트북 측 진단 + 가용 evidence 조합한 best-effort
- **70%+ 같은 정량 약속 없음**. 측정 후 평가.

---

## 1. 진단 (검증 완료)

노트북 측에서 7번 PoC + 5번 fact-check 거친 결과:

### 측정값
- **SmolVLA grounding 52%** (matched metric, n=75)
  - 학습 머신 보고 60%와 95% CI 겹침 (CI [40.7%, 63.3%])
  - 같은 측정 방법으로 reproduce됨
- Vision feature **grounded** (probe ridge regression IoU **0.46**, baseline 0.31, shuffled 0.04)
- Action expert **vision under-use** (view ablation: black image vs normal action MSE 0.04% of norm)
- Position shortcut **불가** (5종 객체 bbox 분포 동일 트레이 영역, class간 거리 << class내 std)

### 진단 결론
**Vision shortcut**: vision feature는 grounded한데 action expert가 task identification에 활용 안 함.
"Brittle Grounding" 논문의 SmolVLA-specific finding과 일치.

### 측정 방법 (학습 머신과 통일)
```python
# scripts/poc_grounding_matched.py 동일
# 75 episodes (15 per class) × frame 120 (5 객체 visible) × 50 step chunk × L2 distance
# argmin prompt = predicted task
```

---

## 2. Plan (2 Phase)

### Phase 1 — Paraphrase Augmentation (Day 1)

**구현**:
- `config/items.yaml`의 각 class prompt에 5-10개 변형 추가:
  ```yaml
  strawberry:
    prompts:
      - "give me strawberry"
      - "pass me the strawberry"
      - "I want the strawberry"
      - "hand me strawberry please"
      - "bring me the red one"
      ...
  ```
- 학습 시 매 sample마다 random sampling
- SmolVLA fine-tune 동일 (`--steps=20000`, batch=16 등)

**기대 효과**: +2-5pp (학계 evidence 모두 modest)

**구현 시간**: 30분 (items.yaml + sampling 5줄)
**학습 시간**: 4-6시간 (5090)

**측정 후 분기**:
- 효과 > 5pp → Phase 2 안 가도 됨
- 효과 < 3pp → Phase 2 추가

---

### Phase 2 — Mask as 4th camera view (Day 2-4, exploratory)

**왜 4th view인가**:
- RoboGround paper처럼 "mask를 4th channel"로 넣고 싶었으나 SmolVLA의 SigLIP vision encoder가 **3채널 고정** → 직접 불가
- 우회: mask를 **별도 카메라 view**로 추가 (SmolVLA는 multi-view 지원)
- 학계 직접 evidence 없음 — **exploratory**

**구현**:

1. **Mask 생성** (학습 시 + 추론 시):
   ```python
   def make_mask_view(image_shape, bbox, class_name):
       """3-channel mask image. target class bbox = white, rest = black."""
       H, W = image_shape[:2]
       mask = np.zeros((3, H, W), dtype=np.float32)
       if bbox is not None:
           x1, y1, x2, y2 = [int(c * dim) for c, dim in zip(bbox, [W, H, W, H])]
           mask[:, y1:y2, x1:x2] = 1.0
       return torch.from_numpy(mask)
   ```

2. **학습 시**: `bbox_top` (parquet에서) → mask → 4th view
3. **추론 시**: R5 YOLO real-time bbox → mask → 4th view

**SmolVLA 수정**:
- `configuration_smolvla.py` image_features에 `observation.images.mask_top` 추가
- `prepare_images()` (modeling_smolvla.py:404) 에 새 view 처리 추가
- Image normalizer는 같은 거 사용 (mean=0.5, std=0.5 등)

**구현 시간**: 3-4시간 (parquet → mask preprocessor + config + prepare_images)
**학습 시간**: 4-6시간

**기대 효과**: 알 수 없음, 0~10pp (학계 RoboGround 보고치 ~10pp이나 우리 setup 다름)

**측정**: 같은 metric으로

---

## 3. 데이터

### LeRobot Dataset (이미 학습 머신이 가지고 있을 거)
- `minssuung/store_play_v1_en` — 250 ep, ~233K frame, 3 view (top, wrist_left, wrist_right)

### Bbox annotations (Phase 2용, 새로 push)
- `minssuung/store_play_v1_en_bbox_annotations` — HF dataset
- `auto_annotations_top.parquet` (14MB, R4 생성, top view)
- `auto_annotations_wrist_right.parquet` (7.3MB, R5 생성, wrist_right view)

**다운로드**:
```bash
hf download minssuung/store_play_v1_en_bbox_annotations --repo-type dataset --local-dir ./bbox_annos
```

**Schema** (둘 다 동일):
| column | type |
|---|---|
| episode_index, frame_index, global_index | int |
| n_detections | int |
| bbox_{class} (5종) | list[float, 4] (normalized 0-1 x1y1x2y2) or null |
| conf_{class} | float or null |

**LeRobotDataset과 join 시 global_index 사용**.

### Task 문자열 (검증된 5개)

`tasks.parquet` 실제 task strings:
```
"give me strawberry"
"give me broccoli"
"give me kiwi"
"give me grapes"      ← 복수형 주의
"give me pineapple"
```

Paraphrase 추가 시 위 5개도 포함하기.

---

## 4. 측정

### 학습 후 검증 metric

노트북 측 `scripts/poc_grounding_matched.py` 가져가서 실행:
```bash
python scripts/poc_grounding_matched.py
```

**Method**:
- 75 episode × 15 per class
- 각 episode frame 120 사용 (5 객체 visible)
- 5 prompt로 50-step action chunk 예측
- GT = 같은 episode frame [120, 169] actual demo trajectory
- L2(pred chunk, gt trajectory) argmin prompt = predicted task
- Accuracy = 정답 / 75

**Caveats** (학습 머신에서도 동일하게 알려야 함):
- Open-loop 측정 (closed-loop ≠ this metric)
- 50 step = 1.6초만 (실제 grasp는 5-10초)
- L2 distance ≠ grasp 성공
- n=75 → 95% CI **±10%p** — 60% 측정값은 50-70% 사이일 수 있음

### Baseline
- B0 (현재 minssuung/store_play_smolvla_en): **52%** (노트북 재측정), 60% (학습 머신 측 측정)
- 새 모델 측정값이 이 CI 범위 밖이면 통계적 의미 있음

---

## 5. 결과 보고 — 학습 머신 → 노트북

### 핸드오프 백 양식
1. **체크포인트 push**: HF Hub (예: `minssuung/store_play_smolvla_en_phase1`, `..._phase2`)
2. **학습 로그**: action loss / 측정 결과 + hyperparameters
3. **결정사항 / 변경점**: 어떤 paraphrase 변형, mask preprocessor 어떻게 등
4. **측정값**: matched metric으로 grounding %

---

## 6. 미해결 / 후속 (학습 머신 결과 본 뒤)

- **Real robot test**: open-loop metric → closed-loop 성공률은 별개. 노트북에서 실로봇 trial 측정 예정
- **단일 객체 episode 추가**: Phase 1/2 결과 부족 시 노트북 측에서 추가 teleop 50 ep × 5 task 가능 (`docs/imitation_learning_practices.md` 참고)
- **Class confusion 분석**: 새 모델에서 어느 class가 약한지 (현재 broccoli/kiwi 약함)

---

## 7. 파일 위치 (노트북)

- `models/yolov8n_storeplay_r5/weights/best.pt` — R5 YOLO (mask 생성용)
- `models/yolov8n_storeplay_r4/weights/best.pt` — R4 YOLO (top view annotation 생성한 모델)
- `datasets/store_play_v1_en/meta/auto_annotations_*.parquet` — 로컬 parquet (HF Hub에도 push됨)
- `scripts/poc_grounding_matched.py` — 측정 metric (학습 머신이 가져가서 실행)
- `scripts/auto_annotate_top_full_dataset.py` — annotation 생성 스크립트 (--cam 인자로 view 선택)

---

## 8. 솔직한 expectation

| Phase | 효과 (학계 evidence 기반 추정) |
|---|---|
| Phase 1 (paraphrase 단독) | +2-5pp. 52% → 54-57% 정도 |
| Phase 1+2 (둘 다) | 알 수 없음. 0-10pp 추가. 합쳐서 55-65% 가능, 또는 그 이하 |
| 실로봇 closed-loop | 별도 측정, 위 metric과 비례 안 함 |

SmolVLA grounding은 학계도 미해결. Plan은 **시도해보는 실험**이지 **검증된 처방** 아님. 측정 후 평가.
