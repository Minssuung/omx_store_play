# rerun 카메라 뷰 freeze (record 중) — 원인과 해결

## 증상

`lerobot-record`로 데이터 수집 중 rerun viewer에서 다음 패턴 관찰:

- **에피소드 0 (첫 번째)**: 카메라 뷰 정상 갱신
- **모든 에피소드의 reset environment 단계**: 정상
- **에피소드 1 이후 매 에피소드 시작 ~ 진행 중**: 카메라 뷰 멈춤
- 매 에피소드마다 reset에서 잠깐 풀렸다가 다음 에피소드 시작 시 다시 freeze

데이터 저장 자체에는 영향 없음 (로컬 mp4/parquet 정상). 영향은 rerun viewer 시각화에 한정.

## 원인

`lerobot-record`(`/home/kyle/lerobot-upstream/src/lerobot/scripts/lerobot_record.py`)는 한 에피소드 사이클에서 `record_loop()`를 두 번 호출:

| 호출 | dataset 인자 | display_compressed_images |
|------|--------------|---------------------------|
| 에피소드 녹화 | dataset 객체 | **사용자 설정값** (record_episodes.py가 `true`로 박아놨었음) |
| reset environment | None | 인자 미전달 → 함수 default `False` |

`utils/visualization_utils.py:93`:
```python
img_entity = rr.Image(arr).compress() if compress_images else rr.Image(arr)
rr.log(log_key, entity=img_entity, static=True)
```

`compress_images=True`일 때만 매 frame 동기 JPEG 인코딩 발생. 480×640×3 RGB 한 장당 약 4.5 ms × 3 카메라 × 30 fps = **약 400 ms/s, 코어 1개의 40%를 동기 점유** (벤치마크 측정값). reset에선 raw 경로(0.15 ms/frame)라 부담 없음 → 정상.

매 frame `.compress()` 동기 호출이 record_loop의 30Hz 예산을 잠식하면서 rerun SDK 송신 큐에 backpressure가 누적, viewer가 episode마다 점차 못 따라가는 형태로 보였음. (raw 경로도 동일하게 `static=True`로 logging하지만 동기 CPU 비용이 빠지므로 freeze 안 남.)

## 해결

`scripts/record_episodes.py`의 `cmd` 리스트에서 다음 한 줄 제거:
```python
"--display_compressed_images=true",
```

제거 후 `record_loop`은 episode/reset 모두 raw 이미지 경로로 통일. raw 보내는 대역폭(~83 MB/s)은 로컬 IPC라 critical 아니고, viewer 메모리는 `LEROBOT_RERUN_MEMORY_LIMIT=10%` 환경변수가 자동 제한.

## 검증 결과

수정 후 사용자 실측: 에피소드 1 이후 freeze 사라짐. 모든 에피소드에서 카메라 뷰 정상.

## 재발 방지

- `lerobot-record` wrapping 스크립트를 새로 짤 때 `--display_compressed_images=true`를 자동 추가하지 말 것. raw가 기본이고, 압축은 원격 rerun 서버(ip/port 사용) 시에만 의미 있음.
- LeRobot 코드는 `display_ip`와 `display_port`가 모두 지정된 경우에만 강제로 `display_compressed_images=True` 적용 (`lerobot_record.py:493-497`). 로컬 viewer 사용 시엔 항상 raw가 정상.

## 참고

- 이전 ACT 시절 사용했던 ROBOTIS fork v0.3.4(`/home/kyle/lerobot-robotis`)에는 `compress_images` 옵션 자체가 없고 항상 raw 경로였기 때문에 같은 증상이 나타나지 않았음.
- 만약 raw 경로에서도 freeze가 재발하면 다음 후보를 순서대로 의심: `--dataset.num_image_writer_processes` 줄이기 / `LEROBOT_RERUN_MEMORY_LIMIT` 늘리기 / `RERUN_FLUSH_NUM_BYTES` 키우기.
