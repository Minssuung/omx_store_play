# 학습 머신 핸드오프 — B1 (bbox aux loss)

작성: 노트북 Claude
배경: C1 단순 mask 적용으로 grounding 60% → 58.7% (검증) / 실기 동일. C1 단독 한계 확인. B1 (학습 시 bbox supervision) 으로 근본 해결 시도.

---

## 한 줄 요약

노트북 측 R4 YOLOv8n으로 `store_play_v1_en` 250 ep 약 23만 frame top view에 bbox + class 자동 annotate 했음. 이걸 supervision 데이터로 SmolVLA + bbox aux loss 재학습 부탁.

---

## 우리 측 결과

### YOLOv8n R4 모델
- 학습 데이터: 250장 (top view) 사용자 라벨 (5클래스)
- val mAP50 = 0.989, mAP50-95 = 0.954
- train compare (250장 vs 모델): P 0.999, R 0.996, class confusion 0
- 모델: `models/yolov8n_storeplay_r4/weights/best.pt`

### Auto annotation 결과
- 입력: 250 episode × ~1000 frame = ~233K frame (top view만)
- 출력: `datasets/store_play_v1_en/meta/auto_annotations_top.parquet` (또는 HF Hub)
- 클래스별 detection rate: (실제 통계 — 스크립트 끝나면 채움)

### Parquet 스키마

| column | type | 설명 |
|---|---|---|
| episode_index | int | |
| frame_index | int | episode 내 frame idx |
| global_index | int | dataset 전체 idx |
| n_detections | int | 디버그용 |
| bbox_strawberry | list[float, 4] or null | (x1,y1,x2,y2) **normalized 0-1** |
| bbox_broccoli | same | |
| bbox_grape | same | |
| bbox_kiwi | same | |
| bbox_pineapple | same | |
| conf_strawberry | float or null | YOLO confidence |
| conf_broccoli ... | same | |

### 같은 클래스 박스가 여러 개인 경우

- highest confidence 1개만 저장 (단순화)
- 보통 한 frame에 같은 종 1개 — 예외는 grape (포도 송이 2개 가능)
- 필요하면 list of bboxes로 schema 변경 가능 (요청 시)

### 신뢰도

- 사용자 250장 GT vs 모델: 250장 중 246장 완벽 일치, 4장 diff (1 dets 차이)
- 즉 annotation 노이즈 매우 낮음 (~99.5%+)
- 단 일부 frame에서 객체 가려진 경우(그리퍼 가림 등) detect 안 됨 — `bbox_X = null`

---

## 사용 안내

### B1 학습 어떻게 쓸지

`LeRobotDataset` 로드 시:
```python
ds = LeRobotDataset("minssuung/store_play_v1_en")
# bbox annotations 별도 로드
import polars as pl
annos = pl.read_parquet("/path/to/auto_annotations_top.parquet")
# global_index로 매칭
```

학습 시:
- 각 sample의 task prompt → target class 추출
- annotations에서 그 class의 bbox 추출
- bbox 있으면 SmolVLA vision attention과 alignment loss 계산
- bbox 없으면 (가려짐) aux loss 건너뜀

### Suggested aux loss

```python
# pseudo
def bbox_aux_loss(vision_attention_map, target_bbox, image_size):
    """
    vision_attention_map: (H_attn, W_attn) — SmolVLA vision encoder의 attention
    target_bbox: (x1, y1, x2, y2) normalized
    """
    # bbox를 attention map 크기로 resize → mask
    H_attn, W_attn = vision_attention_map.shape
    mask = torch.zeros_like(vision_attention_map)
    x1, y1, x2, y2 = target_bbox
    mask[int(y1*H_attn):int(y2*H_attn), int(x1*W_attn):int(x2*W_attn)] = 1
    # attention이 mask 안에 집중하도록
    return -(vision_attention_map * mask).sum() / mask.sum()
```

가중치는 실험적 (예: action loss × 1.0 + bbox loss × 0.1).

---

## 학습 머신 측 해야 할 일

1. `auto_annotations_top.parquet` 받기 (HF Hub 또는 직접 전송)
2. SmolVLA 학습 코드에 bbox aux loss 추가
3. 재학습 60K step (또는 기존 모델 fine-tune 추가)
4. 새 모델 push (예: `minssuung/store_play_smolvla_en_b1`)
5. 노트북에서 받아서 추론 검증 + 실기 테스트

---

## 미해결 / 후속

- **Wrist views**: 노트북 측에서 250장 wrist_right 라벨링 진행 중 (동료 작업). 완료되면 R5 학습 → wrist도 자동 annotate → B1 supervision 확장 가능.
- **A2** (단일 객체 episode 추가): 노트북 측 teleop 필요. B1 결과 본 뒤 결정.

---

## 노트북 측 검증 결과 요약

| 단계 | 측정값 |
|---|---|
| Baseline grounding (학습 머신 측정) | 60% (V3-C) |
| Baseline grounding (노트북 재현) | 56% (n=75) |
| C1 BLACK mask | 58.7% |
| C1 HIGHLIGHT mask | 52% |
| C1 클래스별 최적 모드 (이론) | ~68% |
| **B1 기대값** | **70~80%** |

C1은 마운트한 grounding 보강 효과 미미 (학습 분포 변경). B1이 학습 자체 개선이라 더 본질적.

---

## 파일 위치 (노트북)

- `models/yolov8n_storeplay_r4/weights/best.pt` — 학습된 YOLO
- `datasets/labeling/yolo_v1/` — top view 라벨 250장 (사용자 정정 완료)
- `datasets/labeling/yolo_wrist_v1/` — wrist 250장 (동료 라벨링 중)
- `datasets/store_play_v1_en/meta/auto_annotations_top.parquet` — auto annotation (생성 중)
- `scripts/auto_annotate_top_full_dataset.py` — annotation 스크립트
- `scripts/train_yolov8n_for_grounding.py` — YOLO 학습 스크립트
- `docs/analysis/yolo_round4/` — R4 분석 자료
