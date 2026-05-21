# 학습 머신 핸드오프 — D1 (Grounding Pretrain) + A1 (bbox Aux Loss)

작성: 노트북 Claude (2026-05-13)
배경: 기존 SmolVLA fine-tune (B0)에서 grounding 60% 막힘 → C1 (inference mask)로 56→59% 미미 → **학습 단계에서 vision encoder 자체를 grounded 상태로 만드는 것이 본질적 해결**.
이전 문서: `docs/handoff_to_training_machine_b1.md` (bbox aux loss만 다룸, 이 문서가 supersede).

---

## 한 줄 요약

`store_play_v1_en` 250 ep 학습 시, **2단계로**:
1. **Phase 1 (D1)**: 짧은 grounding pretrain (~1-3K step) — vision encoder가 우리 장난감 과일에 OOD 적응
2. **Phase 2 (A1 + action)**: SmolVLA 표준 학습 + bbox aux loss (~60K step)

데이터: 노트북에서 R5 YOLOv8n으로 자동 annotate한 bbox parquet 2개 (top + wrist_right). 학습 머신은 이걸 받아서 위 2단계 학습 후 새 체크포인트 push.

---

## 왜 D1 + A1 인가

### 문제
- SmolVLM2 vision encoder는 인터넷 사진 (진짜 과일) 사전학습
- 우리 데이터는 **장난감 과일** (빨간 플라스틱 딸기, fabric 브로콜리 등) — OOD
- Action loss만으로는 vision encoder까지 gradient 길게 흘러 신호 약함 → grounding 60%

### 해결 가설
- **D1**: action 학습 전 vision encoder를 detection pretask로 우리 객체에 적응 (강한 직접 gradient)
- **A1**: action 학습 중 attention map이 bbox에 align되도록 aux loss (지속적 grounding 유지)
- 두 단계 합치면 **grounding 75-85% 기대** (B0 baseline 60% 대비)

대안 (A1만 / D1+A1+A4) 비교는 노트북 측 토론 결과 D1+A1이 최선 ROI로 결론. A4 (multi-task bbox head)는 결과 보고 추가 옵션.

---

## 우리 측 산출물

### YOLOv8n R5 모델
- 학습 데이터: top 250장 + wrist 250장 사용자 라벨 (5클래스 closed-set)
- val mAP50 = **0.9863**, mAP50-95 = **0.891** (combined val: top 50 + wrist 50)
- per-class mAP50 ≥ 0.969
- 모델: `models/yolov8n_storeplay_r5/weights/best.pt`
- 비고:
  - R4 (top only, mAP50 0.989 / mAP50-95 0.954) 대비 R5는 mAP50 유사하지만 mAP50-95 ~0.063 낮음
  - 다만 R4는 **top만** 평가, R5는 **wrist까지 커버** (R4가 보지 못한 view). top supervision 용도는 R4 parquet 유지, wrist용은 R5 parquet 사용

### Auto annotation 결과
- 입력: 250 episode × ~1000 frame = 233,224 frame
- 출력 1: `datasets/store_play_v1_en/meta/auto_annotations_top.parquet` (~14 MB, R4로 생성) — **완료**
- 출력 2: `datasets/store_play_v1_en/meta/auto_annotations_wrist_right.parquet` (R5로 생성) — **진행 중 (~58%, ETA 25분)**. 완료 후 파일 크기/검증 결과 본 문서에 갱신
- HF Hub: TBD (annotation 완료 + fact-check 후 업로드 예정, 위치는 `minssuung/store_play_v1_en_bbox_annotations` 가정)

### Parquet 스키마 (top, wrist_right 동일)

| column | type | 설명 |
|---|---|---|
| episode_index | int | |
| frame_index | int | episode 내 frame idx |
| global_index | int | dataset 전체 idx |
| n_detections | int | 디버그용 |
| bbox_{class} | list[float, 4] or null | (x1,y1,x2,y2) **normalized 0-1** |
| conf_{class} | float or null | YOLO confidence |

5 클래스: `strawberry`, `broccoli`, `grape`, `kiwi`, `pineapple`
같은 class 박스 여러 개면 highest confidence 하나만 (단순화).

### Detection rate (top, R4 기준)
- any detection: ~99.6%
- per class: 67-70% (한 frame에 모든 객체가 다 보이는 게 아님 — 한 task scene엔 그 객체 위주)
- 가려진 frame (그리퍼 가림 등)은 null

(wrist_right detection rate는 annotation 완료 후 업데이트 예정)

---

## 학습 절차

### Phase 1 — Grounding Pretrain (D1)

**목적**: vision encoder가 우리 장난감 객체에 적응하도록 짧게 detection pretask 학습.

**입력 / 출력**:
- 입력: `image` (top 또는 wrist_right 무작위) + text `"<class_name>"` (예: `"strawberry"`)
- 출력: 해당 class의 bbox 좌표 (4 float, normalized 0-1)
- bbox null인 frame은 skip (객체 안 보임)

**모델 구성**:
- SmolVLA의 **VLM (SmolVLM2 backbone)** 부분만 학습 가능 상태 — vision tower + 임베딩 + self-attention layers
- 위에 작은 bbox regression head (예: MLP 2 layer, hidden 512 → 4 출력). VLM pooled hidden 또는 마지막 layer의 CLS-equivalent token에서 가져옴
- action expert는 학습 X (frozen 또는 forward 안 시킴)
- **주의**: SmolVLM2는 prefix-LM 구조 (vision patch + text token이 하나의 sequence로 self-attend, 분리된 cross-attention head 없음). pooled feature 추출 방법은 학습 머신 측에서 SmolVLM2 코드 확인 후 결정 (보통 마지막 hidden state mean pool 또는 BOS token).

**Loss**:
```python
# pseudocode
loss = giou_loss(pred_bbox, target_bbox) + 0.5 * l1_loss(pred_bbox, target_bbox)
```
GIoU + L1 조합 (DETR/standard detection 관행). 그냥 L1만도 OK.

**Hyperparameters** (**모두 추정치, 우리 프로젝트 첫 시도**. 학습 머신 측에서 결과 보고 조정):
- step: 1000-3000 (val mAP 안정화될 때까지) — 도달 못 하면 5K-10K까지 연장
- batch_size: 32-64
- LR: 1e-4 (warmup 100 step)
- 옵티마이저: AdamW
- 시간: 5090에서 약 5-30분 추정 — VLM 크기 (~500M) + batch에 따라 변동
- **target mAP50 ≥ 0.85 미달 시**: D1 step 늘리거나, LR 조정, 또는 backbone 일부 freeze (vision tower만 학습)

**Validation**:
- val set에서 mAP50 측정 (간단한 detection metric)
- target: mAP50 ≥ 0.85 (그 미만이면 step 더 늘리거나 LR 조정)
- 못 도달하면 Phase 2 안 가는 게 안전 — D1이 실패한 상태로 action 학습하면 의미 없음

**저장**:
- Phase 1 끝나면 vision encoder + cross-attention weights만 저장
- bbox head는 버려도 됨 (Phase 2에서 안 씀)

### Phase 2 — Action + bbox Aux Loss (A1)

**목적**: 표준 SmolVLA action 학습에 bbox aux loss 추가하여 grounding 유지.

**입력 / 출력** (LeRobotDataset 표준):
- 입력: observation.images.{top, wrist_left, wrist_right}, observation.state, task (text)
- 타깃: action chunk (50, 14)
- **추가**: 해당 sample의 bbox annotation (top + wrist_right 둘 다, parquet에서 join)

**초기화**:
- Vision encoder: Phase 1의 weights부터 시작
- 나머지 (VLM 일부, action expert): SmolVLA pretrained 그대로

**Loss (개념적 pseudocode — 실제 구현은 SmolVLM2 attention 추출 방식 확정 후)**:
```python
def total_loss(sample):
    action_loss = flow_matching_loss(pred_action_chunk, gt_action_chunk)
    
    target_class = parse_task_to_class(sample.task)
    target_bbox_top = sample.bbox_top[target_class]      # or None
    target_bbox_wrist = sample.bbox_wrist[target_class]  # or None
    
    aux_loss = 0.0
    if target_bbox_top is not None:
        # ↓ 핵심 미정 부분: SmolVLM2 self-attention에서 추출하는 방법은 아래 별도 섹션 참조
        attn_map_top = extract_text_to_vision_attention(
            model=vlm, sample=sample, view="top", target_text=target_class)
        aux_loss += attention_alignment_loss(attn_map_top, target_bbox_top)
    if target_bbox_wrist is not None:
        attn_map_wrist = extract_text_to_vision_attention(
            model=vlm, sample=sample, view="wrist_right", target_text=target_class)
        aux_loss += attention_alignment_loss(attn_map_wrist, target_bbox_wrist)
    
    return action_loss * 1.0 + aux_loss * 0.1  # weight는 추정치, 결과 보고 조정
```

**`extract_text_to_vision_attention` — 학습 머신 측 구현 필요한 부분**:

SmolVLA는 SmolVLM2-500M backbone (Idefics3 계열). vision patch + text token이 **하나의 sequence로 self-attention**. 분리된 cross-attention head 없음 (`smolvla` 코드의 `cross_attn`은 **action expert ↔ VLM prefix** 의미, **text↔vision 아님**).

구현 가이드:
1. **PoC 권장** — 학습 머신 측에서 우선 SmolVLM2 forward 한 번 돌려서:
   - vision patch token이 sequence 어느 인덱스 범위에 있는지 확인
   - target_text의 last token (또는 모든 token average)이 어느 인덱스인지 확인
   - 어느 transformer layer (보통 중간 layer가 grounded — e.g., layer 6-10/12)의 self-attention weight 사용할지 결정
2. 그 layer에서 `output_attentions=True`로 forward → `attn_weights[B, H, T_text, T_vision]` 슬라이싱 → head 평균
3. vision token 1-D index를 2-D patch grid로 reshape (예: 30×40 또는 SmolVLM2 vision tower spec 확인)
4. (H_patch, W_patch) attention map 완성 → aux loss로

노트북 측에서 PoC가 도움 되면 별도 요청. 우선은 학습 머신 측이 SmolVLM2에 익숙하다면 직접 구현이 빠를 수 있음.

**attention_alignment_loss 상세** (attention 추출 후):
```python
def attention_alignment_loss(attn_map, target_bbox):
    """
    attn_map: (H_patch, W_patch) — text → vision patch attention,
              row-normalized (softmax over vision tokens)
    target_bbox: (x1, y1, x2, y2) normalized 0-1
    """
    H, W = attn_map.shape
    target_mask = torch.zeros_like(attn_map)
    x1, y1, x2, y2 = target_bbox
    target_mask[int(y1*H):int(y2*H), int(x1*W):int(x2*W)] = 1.0
    target_mask = target_mask / target_mask.sum().clamp(min=1)  # distribution
    # KL(target || attn): bbox가 reference distribution
    return F.kl_div(attn_map.log().clamp(min=-30), target_mask, reduction='batchmean')
    # 대안: MSE — 학습 머신 측 비교 시도 가능
```

**task → target_class 매핑**:

`minssuung/store_play_v1_en` 실제 task 문자열 (검증된 5개, `meta/tasks.parquet`에서 확인):
```
"give me strawberry"
"give me broccoli"
"give me kiwi"
"give me grapes"      ← 복수형 주의
"give me pineapple"
```

```python
TASK_TO_CLASS = {
    "give me strawberry": "strawberry",
    "give me broccoli":   "broccoli",
    "give me kiwi":       "kiwi",
    "give me grapes":     "grape",       # task 복수, class는 단수
    "give me pineapple":  "pineapple",
}

def parse_task_to_class(task: str) -> str | None:
    t = task.lower().strip()
    if t in TASK_TO_CLASS:
        return TASK_TO_CLASS[t]
    # fallback: substring (단어 경계 고려)
    for cls in ["strawberry", "broccoli", "kiwi", "pineapple"]:
        if cls in t:
            return cls
    if "grape" in t:  # "grapes"도 매칭
        return "grape"
    return None  # 매칭 안 되면 aux_loss skip
```

**주의**: 잘못 매핑하면 `aux_loss=None`이 매 sample에서 발생 → A1 phase 효과 0. 학습 시작 시 첫 batch에서 매칭 hit rate 로깅 권장 (≥99% 기대, 그 미만이면 위 매핑 점검).

**Hyperparameters** (SmolVLA 표준에서 minimal 변경):
- step: 60K (또는 20K → 결과 보고 연장)
- batch_size: 16 (24GB 한도, 또는 본인 GPU에 맞춰)
- LR: 1e-4 (cosine schedule, SmolVLA default)
- aux_loss weight: **0.1** (**추정치, 우리 프로젝트 첫 시도**. SmolVLA에 bbox aux loss를 추가한 prior work는 없음)
  - 결과 안 좋으면 0.05 또는 0.2로 조정
  - 너무 높으면 action 정확도 저하, 너무 낮으면 grounding 신호 약함
- precision: bf16
- `--policy.freeze_vision_encoder=false` (D1으로 적응된 encoder 미세조정 계속)
- `--policy.train_expert_only=false` (24GB면 전체 학습)

**LeRobot 통합 권장**:
- 가능하면 `lerobot.scripts.train`의 학습 루프를 확장하거나
- 또는 LeRobot policy를 wrapping해서 forward에 aux loss 추가하는 custom trainer
- 어떻게 하든 dataset loader는 `LeRobotDataset` 그대로 + bbox parquet은 별도 join

**시간**: 5090에서 60K step 약 4-6시간

---

## 데이터 사용 가이드

### bbox parquet과 LeRobotDataset 매칭
```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import polars as pl

ds = LeRobotDataset("minssuung/store_play_v1_en")
annos_top = pl.read_parquet("path/to/auto_annotations_top.parquet")
annos_wrist = pl.read_parquet("path/to/auto_annotations_wrist_right.parquet")

# global_index로 join
def get_bbox(global_index, parquet, class_name):
    row = parquet.filter(pl.col("global_index") == global_index)
    if row.height == 0:
        return None
    return row[f"bbox_{class_name}"][0]  # list[float, 4] or None
```

성능을 위해 parquet → dict 사전 빌드 (학습 시작 시 1회):
```python
top_lookup = {row["global_index"]: row for row in annos_top.to_dicts()}
```

### Train/Val split
- LeRobotDataset 기본 split 사용 (또는 본인 결정)
- bbox 없는 frame은 aux_loss 0 (skip) — action loss만 적용. **샘플 자체를 drop하지 말 것** (action 학습 데이터 줄어듦)

---

## Validation / 모니터링

### 학습 중 추적할 metric

| Phase | metric | 기대값 |
|---|---|---|
| Phase 1 | det mAP50 (val) | ≥ 0.85 |
| Phase 2 | action loss | SmolVLA 기준 정상 수렴 |
| Phase 2 | aux loss | step 따라 감소 (안 감소하면 alignment 안 됨) |
| Phase 2 | total loss | 일반적인 SmolVLA 패턴 |

### Phase 2 중간 체크 (가능하면)
- 10K, 30K, 60K step에 attention map 시각화
- 무작위 sample에서 cross-attention이 실제 bbox 영역에 집중하는지 시각 확인
- 시각화 코드 노트북 측에서 제공 가능 (요청 시)

---

## Output / 핸드오프 백

### 학습 머신이 노트북에 돌려줄 것

1. **체크포인트**: HF Hub에 push (예: `minssuung/store_play_smolvla_en_d1_a1`)
2. **학습 로그**: action loss / aux loss 곡선, Phase 1 mAP 결과
3. **결정사항 / 변경점**: aux_loss weight 어떤 값으로 갔는지, step 어떻게 결정했는지 등

### 노트북 측 후속

- 실로봇 추론 (B0 baseline과 grounding 비교)
- 영상 검토 (각 task 5-10 episode)
- 실패 모드 분석 (a-f 분류, 노트북 측 문서 `docs/failure_modes.md` 작성 예정)

---

## 미해결 / 후속

- **A4 (multi-task bbox head)**: D1+A1 결과 본 뒤 추가 여부 결정. 결과 < 75% grounding이면 A4 추가.
- **단일 객체 episode (A2)**: 픽업 실패 (모드 c-e) 시 노트북 측에서 50 ep × 5 task 추가 수집 예정.
- **Wrist annotation 검증**: noise / mislabel 비율 — 노트북 측 사후 검토 (이미 R5 confusion matrix 검증 완료, P=0.959, R=0.979 on val 50).
- **D1 단계 데이터 부족 시**: bbox만 233K frame은 충분해 보이지만, mAP 0.85 못 도달하면 D1 step 더 늘리거나 wrist + top 둘 다 사용.

---

## 파일 위치 (노트북)

- `models/yolov8n_storeplay_r5/weights/best.pt` — R5 YOLO
- `datasets/labeling/yolo_v1/` — top 250장 사용자 라벨
- `datasets/labeling/yolo_wrist_v1/` — wrist 250장 사용자 라벨
- `datasets/store_play_v1_en/meta/auto_annotations_top.parquet` — top annotation (R4, 14MB)
- `datasets/store_play_v1_en/meta/auto_annotations_wrist_right.parquet` — wrist annotation (R5, 진행 중)
- `scripts/auto_annotate_top_full_dataset.py` — annotation 스크립트 (--cam 인자로 카메라 선택)
- `scripts/train_yolov8n_r5_combined.py` — R5 학습 스크립트
- `scripts/render_bbox_videos.py` — bbox overlay 영상 (검토용)
- `scripts/plot_confusion_matrix_r5_wrist.py` — wrist 검증 결과
- `docs/figures/r5_wrist_confusion/` — wrist confusion matrix PNG
- `docs/figures/bbox_videos_top/` — top view bbox overlay 영상 10개 (사용자 검토 완료)
