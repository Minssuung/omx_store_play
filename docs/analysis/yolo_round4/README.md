# YOLO Round 4 분석 결과

학습 모델: `/home/kyle/omx_store_play/models/yolov8n_storeplay_r4/weights/best.pt`
데이터셋: `datasets/labeling/yolo_v1/` (250 이미지, 5클래스)
날짜: 2026-05-13

## 결과 요약

### Val 평가 (학습 train.py 내장)
| Metric | 값 |
|---|---|
| Precision | 0.997 |
| Recall | 0.976 |
| mAP50 | 0.989 |
| mAP50-95 | **0.954** |

### Train compare (사용자 GT 250장 vs 모델 예측)
| Class | TP | FP | FN | P | R |
|---|---|---|---|---|---|
| strawberry | 174 | 0 | 0 | 1.000 | 1.000 |
| broccoli | 195 | 0 | 1 | 1.000 | 0.995 |
| grape | 157 | 1 | 1 | 0.994 | 0.994 |
| kiwi | 152 | 0 | 1 | 1.000 | 0.993 |
| pineapple | 162 | 0 | 0 | 1.000 | 1.000 |
| **OVERALL** | **840** | **1** | **3** | **0.999** | **0.996** |

- Class confusion: **0** (클래스 mismatch 전무)
- 250장 중 4장에서만 1개씩 diff

### 4장 diff 상세
| 이미지 | 종류 | 원인 |
|---|---|---|
| strawberry_ep032_f00364 | FN kiwi | 37×53 작은 박스 |
| strawberry_ep030_f00208 | FN grape | 44×44 작은 박스 |
| strawberry_ep019_f00209 | FN broccoli | 화면 가장자리 23×55 부분 객체 |
| grape_ep109_f00619 | FP grape | 모델이 추가 detect (conf 0.68) |

## 파일

- `round4_confusion_matrix.png` — confusion matrix 시각화 (대각선 + background row/col)
- `_summary.json` — per-class TP/FP/FN/P/R 수치
- `diff_samples/` — 4장 diff의 고해상도 PNG (dpi 180)

## Active Learning 진화

| Round | val mAP50 | val mAP50-95 | grape mAP50 | 박스 수 |
|---|---|---|---|---|
| R1 (사용자 grape 24장만) | 0.89 | 0.81 | 0.79 | 675 |
| R2 (사용자 1-118 검토) | 0.97 | 0.92 | 0.995 | 737 |
| R3 (사용자 1-222 검토) | 0.989 | 0.928 | 0.995 | 811 |
| **R4 (사용자 250장 완전)** | **0.989** | **0.954** | 0.986 | 840 |

## 다음 단계

- C1 추론 파이프라인 구현 — YOLOv8n으로 target 객체 detect → mask 전처리 → SmolVLA
- 검증: 학습 머신 grounding_validation_v3.py와 비교
- 기대: SmolVLA grounding 60% → ?% (학습 머신 가설)
