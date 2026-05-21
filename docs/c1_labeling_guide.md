# C1 — labelImg 라벨링 작업 가이드

대상: 사용자 (라벨링은 사람이 함)
소요: 약 30분~1시간 (250장, SAM3 시드 기반)
입력: `datasets/labeling/yolo_v1/images/*.jpg` + **SAM3가 만든 `labels/*.txt` 시드 (클래스 라벨 자동 포함)**

> **참고**: SAM2 시드(클래스 없음, 10박스/장)는 `labels_sam2_backup/` 에 백업되어 있습니다. SAM3 시드는 평균 2.5박스/장 + 클래스 자동 → 작업량 대폭 감소.

## 시작하기

```bash
source /home/kyle/venv/store_play/bin/activate
cd /home/kyle/omx_store_play/datasets/labeling/yolo_v1
labelImg images classes.txt labels
```

위 명령으로 labelImg가 열립니다. 이미지·클래스·라벨 디렉토리가 모두 자동 로드됩니다.

## 1회만 설정

1. 메뉴 `View` → **`Auto Save Mode`** 체크 (이미지 넘길 때마다 자동 저장)
2. 우측 사이드바에서 **`YOLO`** 모드 선택 (PascalVOC 아님)
3. 메뉴 `Edit` → **`Default Label` 켜기** (새 박스 만들 때 기본 클래스 지정)

## 클래스 (5개)

`classes.txt`:
```
0  strawberry
1  broccoli
2  grape
3  kiwi
4  pineapple
```

## 작업 흐름 — 한 이미지당

SAM3가 박스 + 클래스 라벨까지 자동 지정해놓았습니다. **대부분의 박스는 클래스가 이미 정확**합니다 (검증 결과 strawberry/broccoli/kiwi/pineapple 0.9+ confidence).

1. **박스 + 클래스 검토** — 빠르게 훑어 잘못된 클래스 있는지 확인
2. 잘못된 클래스 → 박스 클릭 → 우측에서 진짜 클래스로 변경
3. 잘못 그어진 박스 (트레이/매트/접시/그리퍼 등 노이즈) → `Del` 키
4. **빠진 객체 (특히 grape!) → `W` 키 → 박스 그리기 → 클래스 지정**
   - SAM3가 grape는 거의 못 잡음 (13/250장만 detect)
   - grape episode (`grape_*.jpg`) 50장은 거의 모두 사용자가 수동으로 grape 박스 추가 필요
5. `D` 키 → 다음 이미지

### 단축키 (외워두면 빠름)

| 키 | 동작 |
|---|---|
| `W` | 새 박스 그리기 |
| `D` | 다음 이미지 |
| `A` | 이전 이미지 |
| `Del` | 선택한 박스 삭제 |
| `Ctrl+D` | 박스 복사 |
| `Ctrl+S` | 수동 저장 (Auto Save 켜면 불필요) |
| `Ctrl+Shift+D` | 모든 박스 삭제 |
| `Ctrl++` / `Ctrl+-` | 확대 / 축소 |

## 라벨링 규칙

- **5종 객체만 라벨링**. 트레이·접시·매트·그리퍼·로봇팔은 라벨링 X
- 객체가 **그리퍼에 가려져 보이지 않으면** → 박스 없이 넘김 (occluded는 학습 안 함)
- 객체가 일부만 보이면 → 보이는 부분만 박스 (꽉 차게)
- 같은 객체가 2개 (예: 포도가 두 송이) → 각각 따로 박스
- 박스 크기 너무 크게 잡지 말 것 — **tight bounding box** (객체에 딱 붙게)

## 진행 추적

진행 중 빠진 박스 검토하고 싶다면:
```bash
ls labels/*.txt | xargs -I{} wc -l {} | sort -n
```
0 라인 짜리 파일들이 라벨 없는 이미지. 검토 권장.

## 끝낸 후

```
datasets/labeling/yolo_v1/
├── images/         # 250 jpg
├── labels/         # 250 txt (YOLO 포맷)
└── classes.txt
```

다음 단계: YOLOv8n 학습 — `scripts/train_yolov8n.py` (작성 예정).
