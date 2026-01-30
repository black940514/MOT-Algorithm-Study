# MOT 트래킹 포트폴리오 - 사용 설명서

안녕하세요! 이 문서는 MOT(다중 객체 추적) 알고리즘 포트폴리오를 사용하는 방법을 설명합니다. 3-4년차 개발자라면 읽고 바로 쓸 수 있을 정도로 작성했어요.

---

## 1. 빠른 시작 (5분 안에 돌려보기)

### 1.1 설치

`uv` 가 설치되어 있다면 이렇게 하세요 (가장 빠름):

```bash
cd 3i_Engineer_Assignment

# 가상환경 생성
uv venv .venv --python 3.11

# 활성화
source .venv/bin/activate    # macOS/Linux
# 또는
.venv\Scripts\activate       # Windows

# 설치
uv pip install ultralytics torch torchvision opencv-python numpy pyyaml
```

`pip` 만 있다면:

```bash
cd 3i_Engineer_Assignment

# 가상환경 생성
python -m venv .venv

# 활성화
source .venv/bin/activate    # macOS/Linux
# 또는
.venv\Scripts\activate       # Windows

# 설치
pip install -e .
```

### 1.2 설치 확인

```bash
python -c "from src.tracker import PersonTracker; print('OK!')"
```

`OK!` 가 출력되면 성공입니다.

### 1.3 테스트 영상으로 바로 실행해보기

프로젝트 폴더에 `input_video/` 디렉토리가 있고 비디오 파일이 있다면:

```bash
# 가장 간단한 방법: BoT-SORT로 추적하고 저장
python -m src.main input_video/sample.mp4 --save

# 처리 결과 보기 (실시간으로 화면에 표시)
python -m src.main input_video/sample.mp4 --show

# 속도까지 측정하기
python -m src.main input_video/sample.mp4 --benchmark
```

### 1.4 결과 확인

처리가 완료되면:

1. **영상 저장**: `output/tracked.mp4` 에 추적 결과가 저장됨
2. **통계**: 터미널에 다음 정보가 출력됨
   ```
   === 처리 완료 ===
   영상: sample.mp4
   처리한 프레임: 1311개
   추적한 ID: 45개
   평균 FPS: 29.92
   저장 위치: output/tracked.mp4
   ```

---

## 2. 기본 사용법

### 2.1 비디오 추적하기 (CLI)

#### 기본 명령어

```bash
python -m src.main <비디오_경로> [옵션]
```

#### 자주 쓰는 옵션들

```bash
# 결과를 저장하고 싶을 때
python -m src.main input_video/sample.mp4 --save

# 처리 과정을 화면으로 보고 싶을 때
python -m src.main input_video/sample.mp4 --show

# 저장 경로를 지정하고 싶을 때
python -m src.main input_video/sample.mp4 --output my_output/result.mp4 --save

# 탐지 신뢰도를 바꾸고 싶을 때 (기본값: 0.3)
# 0.5로 올리면: 강한 탐지만 사용 → ID 안정성 좋음, 놓치는 객체 많음
# 0.1로 내리면: 약한 탐지도 사용 → 객체 많이 잡음, ID 전환 많음
python -m src.main input_video/sample.mp4 --conf 0.5 --save

# 속도 측정
python -m src.main input_video/sample.mp4 --benchmark

# 여러 옵션 조합
python -m src.main input_video/sample.mp4 --conf 0.3 --show --output output/result.mp4 --benchmark
```

#### 모든 옵션 보기

```bash
python -m src.main --help
```

### 2.2 트래커 바꿔보기

6개의 트래커가 있습니다:

| 트래커 | 특징 | 속도 | 정확도 | 언제 쓸까 |
|--------|------|------|--------|----------|
| `botsort` | Motion + 선택적 ReID | 빠름 | 좋음 | **기본값, 대부분의 경우** |
| `ocsort` | Motion 전용 | 매우빠름 | 괜찮음 | 속도가 최우선일 때 |
| `bytetrack` | Motion 전용 | 빠름 | 안정적 | 간단하고 안정적인 추적 |
| `sort` | 가장 기본적 | 가장빠름 | 낮음 | 임베디드 시스템, 학습용 |
| `strongsort` | Motion + 항상 ReID | 느림 | 최고 | 정확도가 최우선일 때 (느림 주의!) |
| `deepocsort` | OC-SORT + 딥러닝 | 느림 | 좋음 | 복잡한 장면 |

##### CLI에서 트래커 선택

```bash
# OC-SORT로 빠르게 추적
python -m src.main input_video/sample.mp4 --tracker ocsort --save

# ByteTrack로 추적
python -m src.main input_video/sample.mp4 --tracker bytetrack --save

# 기본 SORT로 테스트
python -m src.main input_video/sample.mp4 --tracker sort --save
```

### 2.3 결과 저장하기

#### 자동 저장

```bash
# 기본값: output/tracked.mp4 에 저장
python -m src.main input_video/sample.mp4 --save
```

#### 커스텀 경로에 저장

```bash
# 원하는 폴더에 저장
python -m src.main input_video/sample.mp4 --output my_results/dance_tracking.mp4 --save

# 절대 경로도 가능
python -m src.main input_video/sample.mp4 --output /full/path/to/output.mp4 --save
```

#### 저장하지 않기 (테스트용)

```bash
# 화면으로만 보고 저장 안 함
python -m src.main input_video/sample.mp4 --show

# 벤치마크만 실행 (저장 생략)
python -m src.main input_video/sample.mp4 --benchmark
```

---

## 3. 트래커 선택 가이드

### 3.1 언제 어떤 트래커를 쓸까?

#### 시나리오별 추천

**1. 대부분의 경우 → BoT-SORT**
- 왜?: 속도도 빠르고 정확도도 좋음 (최고의 밸런스)
- FPS: 29.92
- ID 유지율: 81.1%
```bash
python -m src.main input_video/sample.mp4 --tracker botsort
```

**2. 속도가 정말 중요할 때 (30 FPS 이상 필수) → OC-SORT**
- 왜?: 가장 빠른 트래커 (30 FPS 넘김)
- FPS: 30.06
- ID 유지율: 84.5%
- 용도: 실시간 모니터링, 임베디드 시스템
```bash
python -m src.main input_video/sample.mp4 --tracker ocsort
```

**3. 정확도가 최우선 (ID 전환 최소화) → BoT-SORT**
- 왜?: Motion-only 중에 가장 정확함
- FPS: 29.92
- ID 유지율: 81.1% (가장 좋음)
```bash
python -m src.main input_video/sample.mp4 --tracker botsort --conf 0.4
```

**4. 간단하고 안정적으로 → ByteTrack**
- 왜?: SORT보다 안정적, 구현 간단
- FPS: 28.24
- ID 유지율: 88.2%
- 특징: 탐지 신뢰도를 잘 활용함
```bash
python -m src.main input_video/sample.mp4 --tracker bytetrack
```

**5. 컴퓨터가 약할 때 → SORT**
- 왜?: 가장 가벼움 (CPU에서도 실시간 가능)
- FPS: 27.64
- ID 유지율: 92.8%
- 주의: GPU 없어도 되지만 ID 전환이 많음
```bash
python -m src.main input_video/sample.mp4 --tracker sort
```

**6. 정말 정확도만 필요 (속도 상관없음) → StrongSORT**
- 주의: 2배 이상 느림!
- FPS: 13.52
- ID 유지율: 81.5%
- 용도: 오프라인 분석, 정확도만 중요할 때
```bash
python -m src.main input_video/sample.mp4 --tracker strongsort
```

### 3.2 결정 트리

```
1. 속도가 가장 중요한가?
   ├─ YES → OC-SORT 선택
   └─ NO  → 2번으로

2. 정확도가 가장 중요한가?
   ├─ YES → BoT-SORT 선택 (Motion+ReID)
   └─ NO  → 3번으로

3. 가볍고 간단하게 하고 싶은가?
   ├─ YES → ByteTrack 선택
   └─ NO  → 4번으로

4. GPU 메모리가 부족한가?
   ├─ YES → SORT 선택
   └─ NO  → BoT-SORT 선택 (기본값이 최고)
```

---

## 4. 설정 변경하기

### 4.1 주요 설정 파일

설정은 `configs/botsort.yaml` 에 있습니다.

```yaml
# BoT-SORT 설정 파일 예시

# 트래커 타입
tracker_type: botsort

# 탐지 신뢰도 임계값들
track_high_thresh: 0.5    # 첫 번째 매칭 임계값 (높음)
track_low_thresh: 0.1     # 두 번째 매칭 임계값 (낮음, 복구용)
new_track_thresh: 0.6     # 새 트랙 시작 임계값

# 트랙 버퍼 - 가려진 객체 처리에 중요!
track_buffer: 120         # 잃어버린 트랙을 유지할 프레임 수 (4초)

# 매칭 설정
match_thresh: 0.8         # 연결 유사도 임계값
fuse_score: true          # 탐지 신뢰도와 모션 결합

# 카메라 모션 보정
gmc_method: sparseOptFlow  # 카메라 움직임 보상 방식

# ReID (외관 기반 재식별) 설정
proximity_thresh: 0.5     # ReID 고려 최소 IoU
appearance_thresh: 0.25   # 외관 유사도 임계값 (낮을수록 관대)
with_reid: true           # ReID 사용 여부
model: auto               # ReID 모델 (기본값 자동)
```

### 4.2 상황별 설정

#### 상황 1: 가려짐이 자주 발생하는 장면 (댄스 영상처럼)

```yaml
track_buffer: 180               # 6초까지 유지 (기본: 120)
appearance_thresh: 0.2          # ReID 더 관대하게 (기본: 0.25)
proximity_thresh: 0.3           # ReID 거리 완화 (기본: 0.5)
track_low_thresh: 0.05          # 복구 더 적극적 (기본: 0.1)
with_reid: true                 # ReID 반드시 ON
```

설정 파일을 이렇게 수정하면:

```bash
python -m src.main input_video/sample.mp4 --save
```

#### 상황 2: 빠른 속도가 최우선

```yaml
track_buffer: 30                # 짧은 버퍼 (기본: 120)
appearance_thresh: 0.5          # ReID 더 엄격하게 (빨리 끝냄)
with_reid: true                 # ReID는 켜지만 덜 사용
gmc_method: sparseOptFlow       # 카메라 보정은 유지
```

#### 상황 3: 정확도만 중요

```yaml
track_buffer: 180               # 길게 유지
appearance_thresh: 0.15         # ReID 매우 관대하게
proximity_thresh: 0.2           # ReID 적극적으로
with_reid: true                 # ReID 항상 사용
match_thresh: 0.7               # 매칭 엄격하게
```

#### 상황 4: 컴퓨터 성능 약할 때

```yaml
track_buffer: 30                # 짧은 버퍼
with_reid: false                # ReID 비활성화
gmc_method: none                # 카메라 보정 끔
appearance_thresh: 0.5          # 아무튼 엄격하게
```

### 4.3 자주 조정하는 파라미터 설명

#### `track_buffer`
- **뜻**: 잃어버린 트랙을 몇 프레임 동안 유지할지
- **기본값**: 120 (4초, 30 FPS 기준)
- **높일 때**: 가림이 길 때 (5초 이상)
- **낮출 때**: 속도가 최우선, 메모리 부족
- **효과**: 높을수록 ID 유지는 좋아지고 속도는 나빠짐

```bash
# YAML에서 변경
track_buffer: 180    # 6초까지 유지
```

#### `appearance_thresh`
- **뜻**: ReID로 사람을 재식별할 신뢰도 기준 (낮을수록 관대)
- **기본값**: 0.25
- **낮출 때**: ID 유지가 중요할 때 (0.15~0.20)
- **높일 때**: 속도 중요, 오인식 줄일 때 (0.40~0.50)
- **효과**: 낮을수록 ID 유지 좋음, 오인식 위험

```bash
# YAML에서 변경
appearance_thresh: 0.15   # 더 관대하게 (ID 잘 유지됨)
appearance_thresh: 0.40   # 더 엄격하게 (빠름, 안전함)
```

#### `track_high_thresh` / `track_low_thresh`
- **뜻**: 첫/두 번째 매칭 단계의 신뢰도 기준
- **사용**: 탐지의 신뢰도와 비교해서 매칭 결정
- **조정**: 거의 안 함 (기본값이 최적)
- **높일 때**: 탐지가 많이 틀릴 때
- **낮출 때**: 약한 탐지도 활용하고 싶을 때

---

## 5. Python API 사용법

CLI 대신 Python 코드에서 직접 사용하고 싶다면:

### 5.1 기본 사용

```python
from src.tracker import PersonTracker

# 트래커 초기화
tracker = PersonTracker(
    model_path="yolo11n.pt",           # YOLO 모델 경로
    tracker_config="configs/botsort.yaml",  # 설정 파일
    conf_thresh=0.3,                   # 탐지 신뢰도 (0.0~1.0)
    device=""                          # 장치 (자동 감지)
)

# 영상 처리
stats = tracker.process_video(
    source="input_video/sample.mp4",   # 입력 영상
    output_path="output/tracked.mp4",  # 출력 경로
    show=False,                        # 화면 표시 여부
    save=True                          # 저장 여부
)

# 결과 확인
print(f"추적한 사람: {stats['unique_track_ids']}명")
print(f"평균 속도: {stats['avg_fps']:.2f} FPS")
print(f"총 프레임: {stats['total_frames']}개")
```

### 5.2 여러 트래커 테스트

```python
from src.tracker import PersonTracker

# 비교할 트래커들
trackers = ['sort', 'bytetrack', 'ocsort', 'botsort']
results = {}

for tracker_name in trackers:
    print(f"\n{tracker_name} 테스트 중...")

    tracker = PersonTracker(
        model_path="yolo11n.pt",
        tracker_config="configs/botsort.yaml",
        conf_thresh=0.3
    )

    stats = tracker.process_video(
        source="input_video/sample.mp4",
        output_path=f"output/{tracker_name}.mp4",
        save=True
    )

    results[tracker_name] = {
        'fps': stats['avg_fps'],
        'unique_ids': stats['unique_track_ids'],
        'frames': stats['total_frames']
    }

# 결과 비교
print("\n=== 결과 비교 ===")
for name, data in results.items():
    print(f"{name}: {data['fps']:.2f} FPS, {data['unique_ids']}명")
```

### 5.3 설정값 동적 변경

```python
import yaml
from src.tracker import PersonTracker

# 설정 파일 읽기
with open("configs/botsort.yaml", "r") as f:
    config = yaml.safe_load(f)

# 값 변경
config['track_buffer'] = 180          # 6초로 변경
config['appearance_thresh'] = 0.15    # ReID 더 관대하게

# 변경된 설정으로 저장
temp_config = "configs/botsort_custom.yaml"
with open(temp_config, "w") as f:
    yaml.dump(config, f)

# 새 트래커 생성
tracker = PersonTracker(
    tracker_config=temp_config  # 커스텀 설정 사용
)

# 처리
stats = tracker.process_video(
    source="input_video/sample.mp4",
    save=True
)
```

### 5.4 통계 정보 얻기

```python
from src.tracker import PersonTracker

tracker = PersonTracker()
stats = tracker.process_video(
    source="input_video/sample.mp4",
    save=False  # 저장 안 함
)

# 반환되는 모든 통계
print("=== 통계 정보 ===")
print(f"영상 파일: {stats.get('video_path')}")
print(f"총 프레임: {stats['total_frames']}")
print(f"총 탐지: {stats['total_detections']}")
print(f"추적 ID 수: {stats['unique_track_ids']}")
print(f"평균 FPS: {stats['avg_fps']:.2f}")
print(f"최소 FPS: {stats['min_fps']:.2f}")
print(f"최대 FPS: {stats['max_fps']:.2f}")
print(f"평균 지연시간: {stats['avg_latency_ms']:.2f}ms")
print(f"P95 지연시간: {stats['p95_latency_ms']:.2f}ms")
```

---

## 6. 벤치마크 돌리기

### 6.1 한 번에 여러 트래커 비교

```bash
# 모든 트래커 성능 테스트 (시간이 오래 걸림!)
python experiments/evaluate_trackers.py \
    --video input_video/sample.mp4 \
    --output results/

# 결과 JSON 저장됨
# results/standard_metrics_report.json
```

### 6.2 결과 JSON 분석

```bash
# 결과 JSON 보기
cat results/standard_metrics_report.json

# Python에서 읽기
import json

with open("results/standard_metrics_report.json") as f:
    results = json.load(f)

for tracker_name, metrics in results.items():
    print(f"{tracker_name}:")
    print(f"  - FPS: {metrics['avg_fps']:.2f}")
    print(f"  - ID 유지율: {metrics['id_retention']:.2f}%")
    print(f"  - 안정성: {metrics['stability_score']:.2f}")
```

### 6.3 비교 차트 생성

```bash
# 모든 비교 차트 생성 (이미지 파일들)
python docs/charts/generate_charts.py

# 생성되는 차트:
# 1. overall_rankings.png - 전체 순위
# 2. speed_vs_identity.png - 속도 vs ID 유지 산점도
# 3. evolution_timeline.png - 2016~2023 진화
# 4. category_radar.png - 5가지 지표 레이더
# 5. metrics_heatmap.png - 상세 비교표
```

### 6.4 개별 트래커 벤치마크

```bash
# 특정 트래커만 벤치마크
python -m src.main input_video/sample.mp4 \
    --tracker ocsort \
    --benchmark

# 결과:
# {
#   "video": "sample.mp4",
#   "tracker": "ocsort",
#   "total_frames": 1311,
#   "avg_fps": 30.06,
#   "total_detections": 12450,
#   "unique_track_ids": 45,
#   "avg_latency_ms": 0.50,
#   "p95_latency_ms": 0.74
# }
```

---

## 7. 문제 해결 (FAQ)

### 문제 1: "YOLO 모델을 못 찾음" 에러

**증상**: `FileNotFoundError: yolo11n.pt not found`

**원인**: YOLO 모델이 아직 다운로드되지 않음

**해결**:
```bash
# 처음 실행할 때 자동으로 다운로드됨
python -m src.main input_video/sample.mp4

# 또는 명시적으로 다운로드
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

# 다운로드 완료 후 다시 실행
python -m src.main input_video/sample.mp4 --save
```

### 문제 2: "GPU 없는데요?"

**증상**: CUDA 에러가 나거나 GPU 없을 때

**원인**: GPU가 없으면 자동으로 CPU 사용

**해결**:
```bash
# CPU로 실행 (자동 감지되므로 그냥 실행하면 됨)
python -m src.main input_video/sample.mp4 --save

# 또는 명시적으로 CPU 지정
python -m src.main input_video/sample.mp4 --device cpu --save

# CPU는 느리므로 더 간단한 모델 권장
python -m src.main input_video/sample.mp4 --tracker sort --save
```

**팁**: CPU에서도 돌아가지만 생각보다 느림 (5~10 FPS). GPU 있으면 설치해서 쓰세요.

### 문제 3: "너무 느려요"

**증상**: FPS가 10 이하

**원인**:
1. 영상 해상도가 높음 (4K 등)
2. 트래커가 무거움 (StrongSORT, DeepOCSORT)
3. CPU로 실행 중

**해결 (우선순위대로)**:

```bash
# 1순위: 트래커를 가벼운 것으로 변경
python -m src.main input_video/sample.mp4 --tracker ocsort

# 2순위: 탐지 신뢰도 높이기 (처리할 객체 줄임)
python -m src.main input_video/sample.mp4 --conf 0.5

# 3순위: 입력 영상을 낮은 해상도로 변환
# (ffmpeg나 OpenCV로 720p나 480p로 다운스케일)

# 4순위: GPU 확인 (NVIDIA 그래픽카드)
python -c "from ultralytics import YOLO; print(YOLO('yolo11n.pt').device)"
```

### 문제 4: "ID가 자꾸 바뀌어요"

**증상**: 같은 사람인데 ID가 계속 바뀜 (ID 100 → 101 → 100 → ...)

**원인**:
1. `track_buffer` 가 너무 짧음 (가림 처리 못 함)
2. ReID 신뢰도 너무 높음 (appearance_thresh)

**해결**:

```bash
# 1순위: track_buffer 늘리기
# YAML 파일 수정:
# track_buffer: 180  # 기본값 120에서 180으로

# 2순위: ReID 더 관대하게
# YAML 파일 수정:
# appearance_thresh: 0.15  # 기본값 0.25에서 0.15로

# 3순위: BoT-SORT 사용 (가장 ID 유지 좋음)
python -m src.main input_video/sample.mp4 --tracker botsort

# 4순위: 탐지 신뢰도 낮추기 (약한 탐지도 사용)
python -m src.main input_video/sample.mp4 --conf 0.2
```

### 문제 5: "객체를 못 찾아요" (누군가 빠짐)

**증상**: 화면에 보이는데 탐지 안 됨

**원인**: 탐지 신뢰도가 너무 높음

**해결**:

```bash
# 탐지 신뢰도 낮추기
python -m src.main input_video/sample.mp4 --conf 0.2 --save

# 여전히 안 되면 0.1까지 낮춰봄
python -m src.main input_video/sample.mp4 --conf 0.1 --save

# 추적할 객체 수는 많아지지만 탐지 누락 줄어듦
```

### 문제 6: "트래킹 결과가 끊어져요"

**증상**: 영상을 저장할 때 가끔 끊기거나 프레임이 빠짐

**원인**:
1. 저장 과정에서 프레임 드롭
2. 메모리 부족
3. 디스크 I/O 느림

**해결**:

```bash
# 메모리 부족: track_buffer 줄이기
# YAML 수정:
# track_buffer: 30  # 기본값 120에서 30으로

# 속도 우선: 더 가벼운 트래커 사용
python -m src.main input_video/sample.mp4 --tracker sort

# 임시 저장 디렉토리 분리 (빠른 SSD 사용)
python -m src.main input_video/sample.mp4 \
    --output /fast_ssd/result.mp4
```

### 문제 7: "메모리 부족" 에러

**증상**: `MemoryError` 또는 OOM (Out of Memory)

**원인**:
1. track_buffer가 너무 김
2. 영상이 매우 길거나 해상도가 높음
3. 시스템 메모리 부족

**해결**:

```bash
# 1순위: track_buffer 줄이기
# YAML 수정:
# track_buffer: 30

# 2순위: ReID 비활성화 (메모리 줄임)
# YAML 수정:
# with_reid: false

# 3순위: 더 간단한 트래커
python -m src.main input_video/sample.mp4 --tracker sort

# 4순위: 메모리 모니터링
# 터미널 열고 실행 중 모니터링
# macOS/Linux:
# watch -n 1 'ps aux | grep python'
# Windows: 작업 관리자로 확인
```

### 문제 8: 설정을 여러 개 관리하고 싶어요

**해결**: 설정 파일을 여러 개 만들기

```bash
# 기존 설정
configs/botsort.yaml         # 기본값

# 커스텀 설정들 만들기
configs/botsort_fast.yaml    # 속도 최우선
configs/botsort_accurate.yaml # 정확도 최우선
configs/botsort_light.yaml   # 가벼움 (CPU용)

# 각 상황에 맞게 사용
python -m src.main input_video/1.mp4 \
    --tracker botsort_fast \
    --save
```

각 설정 파일의 내용:

`configs/botsort_fast.yaml`:
```yaml
track_buffer: 30
appearance_thresh: 0.5
track_high_thresh: 0.6
```

`configs/botsort_accurate.yaml`:
```yaml
track_buffer: 180
appearance_thresh: 0.15
track_high_thresh: 0.4
```

---

## 8. 개발자용

### 8.1 테스트 실행

```bash
# 프로젝트 경로에서
cd /Users/kimtaeyoun/Personal/Lecture/3i_Engineer_Assignment

# 테스트 실행
pytest tests/                # 모든 테스트 실행
pytest tests/test_tracker.py # 특정 테스트 파일만
pytest -v                    # 자세한 출력
pytest -k "test_name"        # 특정 테스트만
```

### 8.2 코드 커버리지 확인

```bash
# 커버리지 측정
pytest --cov=src tests/

# 상세 HTML 리포트 생성
pytest --cov=src --cov-report=html tests/

# 리포트 열기 (macOS)
open htmlcov/index.html
```

### 8.3 코드 스타일 확인

```bash
# 타입 체크
mypy src/

# 코드 포맷
black src/
isort src/

# Linting
flake8 src/
pylint src/
```

### 8.4 Pre-commit 설정

```bash
# pre-commit 설치
pip install pre-commit

# .pre-commit-config.yaml 파일 생성
cat > .pre-commit-config.yaml << 'EOF'
repos:
  - repo: https://github.com/psf/black
    rev: 23.1.0
    hooks:
      - id: black

  - repo: https://github.com/PyCQA/isort
    rev: 5.12.0
    hooks:
      - id: isort

  - repo: https://github.com/PyCQA/flake8
    rev: 6.0.0
    hooks:
      - id: flake8
EOF

# Pre-commit 활성화
pre-commit install

# 수동 실행
pre-commit run --all-files
```

### 8.5 프로젝트 구조 이해

```
3i_Engineer_Assignment/
├── src/                      # 핵심 코드
│   ├── main.py              # CLI 진입점
│   ├── tracker.py           # PersonTracker 클래스 (메인)
│   ├── evaluation.py        # 다중 트래커 평가
│   ├── visualization.py     # 시각화 도구
│   ├── benchmark.py         # 성능 측정
│   └── __init__.py
│
├── configs/                  # 설정 파일들
│   ├── botsort.yaml         # BoT-SORT 설정
│   ├── ocsort.yaml          # OC-SORT 설정
│   └── sort.yaml            # SORT 설정
│
├── experiments/             # 실험 코드
│   ├── evaluate_trackers.py # 메인 벤치마크
│   └── results/             # 실험 결과
│
├── docs/                    # 문서
│   ├── architecture.md      # 아키텍처 설명
│   ├── USER_MANUAL.md       # 이 파일
│   └── charts/              # 차트 생성 스크립트
│
├── input_video/            # 입력 영상들
├── output/                 # 출력 결과들
├── pyproject.toml          # 프로젝트 설정
└── README.md               # 프로젝트 개요
```

### 8.6 새로운 기능 추가하기

#### 새로운 트래커 추가

```python
# src/tracker.py 에서 PersonTracker 클래스 확장

class PersonTracker:
    def __init__(self, tracker_type="botsort", ...):
        # 기존 코드...

        # 새로운 트래커 지원 추가
        if tracker_type == "my_tracker":
            self.tracker = MyCustomTracker(config)
```

#### 새로운 평가 메트릭 추가

```python
# src/evaluation.py 에서

def calculate_custom_metric(predictions, ground_truth):
    """내 메트릭 계산"""
    pass

# 평가 함수에 통합
class MultiTrackerEvaluator:
    def run_all(self):
        # 기존 평가...
        custom_score = calculate_custom_metric(...)
```

### 8.7 로그 활성화

```python
# 코드에서 디버그 로그 활성화
import logging

logging.basicConfig(level=logging.DEBUG)

# 또는 CLI에서
# python -m src.main input_video/sample.mp4 --debug
```

---

## 추가 리소스

### 참고 논문
- SORT (2016): https://arxiv.org/abs/1602.00763
- ByteTrack (2021): https://arxiv.org/abs/2110.06864
- OC-SORT (2022): https://arxiv.org/abs/2203.14360
- BoT-SORT (2022): https://arxiv.org/abs/2206.14651

### 유용한 링크
- MOT Challenge: https://motchallenge.net/
- Ultralytics: https://docs.ultralytics.com/
- OpenCV: https://docs.opencv.org/

### 자주 묻는 질문

**Q: 왜 BoT-SORT를 기본값으로 했나요?**
A: 속도와 정확도의 가장 좋은 균형 때문입니다. Motion-only 중 가장 정확하고, Motion+ReID 중 가장 빠릅니다.

**Q: ReID가 없으면 ID 추적이 안 되나요?**
A: 아닙니다. ReID 없이도 칼만필터와 IoU 매칭으로 기본 추적은 됩니다. ReID는 장시간 가려진 경우에만 필요합니다.

**Q: 내 영상으로 테스트하려면?**
A: `input_video/` 폴더에 MP4 파일을 넣고 `python -m src.main input_video/myfile.mp4 --save` 실행하면 됩니다.

**Q: 결과를 더 예쁜 형태로 보고 싶어요.**
A: `--show` 옵션으로 실시간 보기, 또는 `output/` 폴더의 MP4 파일을 영상 플레이어로 열어봅시다.

---

## 더 도움이 필요하면

이 설명서가 부족하면:

1. **아키텍처 이해**: `/docs/architecture.md` 읽기
2. **상세 분석**: `/docs/EXPERIMENT_INSIGHTS.md` 참고
3. **실험 결과**: `/experiments/results/EVALUATION_HIGHLIGHTS.md` 확인
4. **코드 리뷰**: `src/tracker.py` 주석 읽기

행운을 빕니다!
