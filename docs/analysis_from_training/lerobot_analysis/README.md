# SmolVLA Grounding 분석 보고서

모델: `minssuung/store_play_smolvla_en`
데이터셋: `minssuung/store_play_v1_en`
날짜: 2026-05-13

---

## 한 줄 요약 (TL;DR)

SmolVLA에게 5개 객체(strawberry / broccoli / grapes / kiwi / pineapple) 중 하나를
자연어 prompt로 지정해서 잡게 학습했습니다. 그리고 **실제 로봇 없이** 모델이
prompt에 적힌 객체로 정확히 가는지 검증했습니다.

**결과:** 모델이 객체를 2개 그룹으로만 분류할 뿐, 그룹 안의 비슷한 객체는
구분하지 못합니다.
- **Random baseline (찍기 점수):** 20%
- **측정된 grounding 정확도 (V3-C, n=75):** 60%
- **이상치:** 약 90%
- **객체별 격차:** 53% (kiwi/broccoli/grapes) ~ 73% (strawberry)

**어디부터 봐야 하나요?** `01_summary_slides/` 폴더의 슬라이드 3장이 전체 흐름을
순서대로 설명합니다 (방법 → 결과 → 권장 해결책).

---

## 폴더 구조

```
lerobot_analysis/
├── README.md                       ← 지금 보고 있는 파일
├── 01_summary_slides/              ← 가장 먼저 볼 것 (발표용 슬라이드)
├── 02_action_analysis/             ← "모델이 prompt에 반응은 하는가?"
├── 03_attention_analysis/          ← "모델이 어디를 보는가?"
├── 04_grounding_validation/        ← "모델이 정확한 객체를 고르는가?"
└── 05_misc/                        ← 분석 과정에서 만든 보조 자료
```

---

## 01_summary_slides/ — 여기부터 보세요

발표/공유용 종합 자료입니다. 이 폴더의 3장만 봐도 전체 내용 파악 가능합니다.

| 파일 | 무엇이 나오나 |
|---|---|
| `grounding_slide1_method.png` | 가설 + 검증 방법 (1단계: 프레임 고르기 → 4단계: 정답 비교) |
| `grounding_slide2_results.png` | 결과 — 정확도 발전, 객체별 정확도, confusion matrix, 핵심 발견 |
| `grounding_slide3_recommendations.png` | 한계 + 권장 해결책 (A2 / B1 / C1) |
| `grounding_summary.png` | 슬라이드 3장 내용을 한 장으로 압축 |

---

## 02_action_analysis/ — 모델이 prompt에 반응은 하는가?

같은 카메라 프레임에서 5번 추론(prompt만 바꿔서)하고, 출력된 50-step action chunk가
prompt마다 얼마나 다른지 비교한 결과.

| 파일 | 무엇이 나오나 |
|---|---|
| `prompt_action_distance.png` | 한 프레임에서 5개 prompt action chunk 사이의 5×5 L2 거리 행렬. **대각선 0**(같은 prompt) **off-diagonal 클수록 좋음** (prompt별로 다른 행동). |
| `prompt_action_trajectory.png` | 왼팔 6개 관절의 50-step 궤적을 prompt별 색으로 그림. 시간이 지남에 따라 prompt별 차이가 보이는지 확인. |
| `prompt_distances_per_frame.png` | 5개 프레임 각각에 대한 10×10 거리 행렬 (학습 5 + OOD 5). prompt 반응이 프레임에 관계없이 일관된지 확인. |
| `prompt_right_strawberry.png` | strawberry 잡는 episode의 mid-frame에서 **오른팔** 6개 관절 궤적. 실선 = 학습 prompt, 점선 = OOD prompt. |
| `prompt_right_broccoli.png` | broccoli 프레임에서 같은 분석 |
| `prompt_right_grapes.png` | grapes 프레임에서 같은 분석 |
| `prompt_right_kiwi.png` | kiwi 프레임에서 같은 분석 |
| `prompt_right_pineapple.png` | pineapple 프레임에서 같은 분석 |

**이 폴더의 결론:** 학습한 prompt 사이 평균 L2 거리 ≈ 50 (chunk 크기의 6%).
모델이 prompt에 반응은 하지만 차이가 흐릿함.

---

## 03_attention_analysis/ — 모델이 어디를 보는가?

SmolVLA 내부의 attention weight를 추출해서, prompt에 따라 모델이 카메라의
어느 영역을 보는지 시각화.

### VLM self-attention (참고용 — prompt 영향 약함)

| 파일 | 무엇이 나오나 |
|---|---|
| `vlm_self_attn_overlay.png` | VLM 내부에서 텍스트 토큰 → 이미지 patch attention을 카메라 화면 위에 색으로 overlay. 6 prompt × 3 카메라. **모든 prompt 패턴이 비슷함** → VLM self-attention은 prompt에 거의 안 변함. |
| `vlm_self_attn_heatmaps.png` | 위와 같지만 카메라 이미지 없이 8×8 raw heatmap. |

### Expert cross-attention (이게 진짜 의미 있는 신호)

Action expert가 VLM의 어느 visual token에 cross-attention 하는지 — 이게
실제로 prompt-conditioned 행동의 근거.

| 파일 | 무엇이 나오나 |
|---|---|
| `expert_crossattn_overlay_ep5.png` | ep 5, frame 400 (주로 strawberry 보이는 시점)에서 6 prompt × 3 카메라 attention overlay. |
| `expert_crossattn_correlation_ep5.png` | ep 5에서 prompt 간 attention 유사도 (Pearson correlation). top 카메라에서 두 그룹이 보임. |
| `expert_crossattn_heatmaps_ep5.png` | ep 5의 raw 8×8 attention heatmap. |
| `expert_crossattn_overlay_allObjVisible.png` | **핵심 그림** — ep 0, frame 120에서 **5개 객체가 모두 보이는** 상황의 attention overlay. 8 prompt(5 학습 + 3 OOD) × 3 카메라. |
| `expert_crossattn_correlation_allObjVisible.png` | **핵심 그림** — 모든 객체 보이는 프레임의 prompt 간 attention 유사도. top 카메라에서 **두 그룹이 명확**: {strawberry, kiwi, pineapple} vs {broccoli, grapes}. |
| `expert_crossattn_top_zoom.png` | top 카메라만 확대해서 8 prompt 전부 attention overlay. 두 그룹 패턴을 가장 잘 볼 수 있는 그림. |
| `expert_crossattn_wristright_zoom.png` | wrist_right 카메라 확대. wrist 카메라는 시야가 좁아 prompt에 거의 안 변함 (항상 같은 영역만 봄). |

**이 폴더의 결론:** Top 카메라에서만 prompt에 따른 attention 차이가 나타나지만,
그것도 **"2 그룹" 수준**. 그룹 안에서는 같은 영역을 봄 → 나중에 그룹 안 객체끼리
헷갈리는 이유.

---

## 04_grounding_validation/ — 모델이 정확한 객체를 고르는가?

수치 검증: 각 test episode에서 5개 prompt로 추론하고, 어느 prompt의 예측이
**그 episode의 정답(ground truth)**과 가장 가까운지 확인.

| 파일 | 무엇이 나오나 |
|---|---|
| `joint_timeseries_per_episode.png` | 5개 example episode의 12 관절 값 시간 변화. R_gripper(오른팔 그리퍼)가 처음 닫히는 시점 = 진짜 grasp 순간 검출에 사용. V3 검증의 기반. |
| `v1_mean_GT.png` | **V1 (n=8, GT = 객체별 grasp pose 평균값).** 거리 행렬과 정확도 막대. 정확도 = 20% (= random). **이건 검증 방법의 한계 때문** — 위치 무작위 데이터셋에서 평균값을 쓰면 객체별 차이가 다 뭉개져서 신호가 안 잡힘. |
| `v2_confusion.png` | **V2 (n=15, GT = 각 episode의 실제 미래 trajectory).** Confusion matrix: 세로 = 실제 task, 가로 = 가장 가까운 예측 prompt. 대각선 = 정답. 정확도 = **53%**. |
| `v2_per_episode_distance.png` | V2 상세 — episode별로 5개 prompt 예측과 실제 trajectory의 L2 거리 막대. 가장 낮은 막대가 그 episode의 실제 task와 일치해야 정상. |
| `v3_real_grasp_75eps.png` | **V3 (n=75, GT = 진짜 grasp 순간의 자세).** Confusion matrix + 두 가지 평가 방식의 객체별 정확도. 평가 A (endpoint vs grasp pose) = 27%, 평가 C (chunk vs trajectory) = **60%**. **가장 엄밀한 검증 결과.** |

**이 폴더의 결론:** 가장 엄밀한 평가 V3-C에서 grounding 정확도 60%. 이상치 90%에
비해 약함. 객체별로 strawberry 73% / pineapple 67% / broccoli/grapes/kiwi 53%.

---

## 05_misc/ — 분석 과정에서 만든 보조 자료

| 파일 | 무엇이 나오나 |
|---|---|
| `frame_candidates_all_cams.png` | ep 0 frame 5의 카메라 3대 — 카메라 셋업 확인용. |
| `frame_candidates_wright.png` | ep 0의 wrist_right 카메라를 12개 시점에서 본 그림. **5개 객체가 다 보이는 프레임(=120)을 고르기 위한 그림.** 이 프레임이 attention 분석과 V3 검증의 기준. |

---

## 추천 읽는 순서

1. **`01_summary_slides/grounding_slide1_method.png`** — 무엇을 어떻게 검증했나
2. **`01_summary_slides/grounding_slide2_results.png`** — 정확도 결과
3. **`04_grounding_validation/v3_real_grasp_75eps.png`** — 가장 엄밀한 결과 상세
4. **`03_attention_analysis/expert_crossattn_correlation_allObjVisible.png`** — 왜 모델이 객체를 헷갈리는지 (attention 증거)
5. **`03_attention_analysis/expert_crossattn_top_zoom.png`** — 두 그룹 패턴 시각적 증거
6. **`01_summary_slides/grounding_slide3_recommendations.png`** — 어떻게 고칠 것인가 (A2/B1/C1)

---

## 용어 정리

- **Action chunk** = SmolVLA가 한 번 출력하는 50 step 분량의 미래 관절 위치 (50 step × 12 joint ≈ 1.6초 분량, 30fps).
- **Grasp pose** = 로봇 오른팔 그리퍼가 닫히는 순간의 12-dim 관절 위치 (episode마다 자동 검출).
- **L2 distance** = 12차원 joint space에서의 유클리드 거리.
- **GT (Ground Truth, 정답)** = 예측과 비교할 기준값.
  - V1: 객체별 12 episode의 grasp pose 평균 (한계 있음 — 위치 무작위 평균이라 신호가 흐려짐)
  - V2: 각 episode 자신의 미래 50 frame trajectory
  - V3: 각 episode의 진짜 grasp 순간 자세 (R_gripper 처음 닫히는 frame)
- **정확도** = "실제 task와 일치하는 prompt가 그 episode의 GT와 가장 가까운 예측을 만든 비율"
- **Random baseline** = 1/5 = 20% (5개 중 하나 찍기)
- **OOD (Out-Of-Distribution)** = 학습에 없던 prompt (banana / apple / orange / carrot / water).

---

## 권장 해결책

| 해결책 | 단계 | 소요 | 기대 효과 |
|---|---|---|---|
| **A2** | 데이터 수집 | 로봇으로 데이터 수집 시간 | 단일 객체 episode 추가 (예: 객체당 50 episode × 5). 모델이 "이 객체 = strawberry"를 잡기 행동과 분리해서 학습. |
| **B1** | 학습 | GPU 6시간+ 재학습 | bounding box 보조 손실 추가 — vision branch가 정확한 target 객체에 집중하도록 강제. |
| **C1** | 추론 | 코딩 1~2시간 | Grounding-DINO/OWL-ViT로 prompt 객체 위치 먼저 검출 → crop/mask 후 SmolVLA에 입력. 재학습 없이 grounding 보정. |

**추천 순서:** 먼저 **C1**(가장 빠른 prototype, 재학습 불필요), 그 다음 **A2 + B1**(근본 해결).
