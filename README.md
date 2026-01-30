# MOT(Multi-Object Tracking) 알고리즘 포트폴리오

이 프로젝트는 MOT 알고리즘을 공부하면서 만든 포트폴리오입니다. 6개의 트래커를 직접 돌려보고 비교해봤어요.

2016년 SORT부터 2023년 DeepOCSORT까지, 트래킹 알고리즘이 어떻게 진화했는지 실제 데이터로 확인할 수 있습니다.

**결과**: 22번의 실험 | **최고 성능**: OC-SORT (43.60점) | **TOP 3**: OC-SORT, BoT-SORT, ByteTrack

## 뭘 했나

6개 트래커를 구현하고 테스트했어요 (2016~2023):

| 트래커 | 연도 | 타입 | 핵심 아이디어 |
|---------|------|------|-----------------|
| **SORT** | 2016 | Motion-only | 칼만필터 + 헝가리안 매칭 (기초) |
| **ByteTrack** | 2021 | Motion-only | 탐지 신뢰도를 주 신호로 사용 |
| **OC-SORT** | 2022 | Motion-only | 가려진 객체 처리 개선 |
| **BoT-SORT** | 2022 | Motion+ReID | ReID를 선택적으로만 사용 (속도 유지) |
| **StrongSORT** | 2023 | Motion+ReID | 모든 프레임에서 ReID 사용 |
| **DeepOCSORT** | 2023 | Motion+ReID | OC-SORT에 딥러닝 추가 |

## 결과

### TOP 3

| 순위 | 트래커 | 점수 | 타입 | 특징 |
|------|---------|-------|------|----------|
| 1 | **OC-SORT** | 43.60 | Motion-only | 30 FPS + ID 유지 최고 (81.5%) |
| 2 | **BoT-SORT** | 41.45 | Motion+ReID | Motion-only 속도로 ID 유지 (29.92 FPS) |
| 3 | **ByteTrack** | 41.40 | Motion-only | 가장 안정적인 트래킹 |

### 중요한 발견: 속도 vs 정확도 트레이드오프

```
Motion-Only (평균):              28.65 FPS, ID 전환 88.5%
Motion+ReID (평균):              19.37 FPS, ID 전환 83.2%
차이:                            -32% 속도, -5.3% ID 개선
```

**결론**: BoT-SORT가 가장 균형잡힘. 선택적 ReID로 속도 유지하면서도 ID 유지율 개선.

### 타입별 성능

**Motion-Only** (SORT, ByteTrack, OC-SORT)
- 평균: 28.65 FPS, 40.45점
- 좋을 때: 실시간이 중요한 경우, 임베디드 시스템, 모바일
- 단점: ID 유지 낮음, CPU로 충분

**Motion+ReID** (BoT-SORT, StrongSORT, DeepOCSORT)
- 평균: 19.37 FPS, 31.94점
- 좋을 때: ID 정확도가 최우선, 복잡한 장면, 여러 카메라 추적
- 단점: GPU 필요, 32% 느림, 성능 향상 미미

## 뭐가 있나

- **6개 트래커**: SORT, ByteTrack, OC-SORT, BoT-SORT, StrongSORT, DeepOCSORT
- **평가 시스템**: 22번 실험한 결과
  - ID 유지율 (낮을수록 좋음)
  - 안정성 점수 (균일한지)
  - 실시간 성능 (FPS)
  - 종합 점수 (모두 합산)
- **YOLOv11n**: 가볍고 빠른 객체 탐지
- **시각화**: 실시간 추적 영상에 트래일 표시
- **비교 차트**: 트래커별 성능 그래프 5개
- **상세 분석**: 알고리즘 진화 과정 설명

## 설치

### 필요한 것

- Python 3.10+
- macOS / Linux / Windows
- (선택) NVIDIA GPU (ReID 빠르게 하려면)

### 빠른 시작

```bash
cd 3i_Engineer_Assignment

# 가상환경 만들기
uv venv .venv --python 3.11
source .venv/bin/activate

# 설치
uv pip install ultralytics torch torchvision opencv-python numpy lapx pyyaml
```

### 또는 pip로

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 설치 확인

```bash
python -c "from src.tracker import PersonTracker; print('OK!')"
```

## 사용 방법

### 기본 (BoT-SORT로 영상 추적)

```bash
# 영상 처리
python -m src.main input_video/sample.mp4 --save

# 실시간으로 보기
python -m src.main input_video/sample.mp4 --show

# 속도 측정
python -m src.main input_video/sample.mp4 --benchmark
```

### 여러 트래커 비교

```bash
# 모든 트래커로 한번에 테스트
python experiments/evaluate_trackers.py --video input_video/sample.mp4 --output results/

# 비교 그래프 생성
python docs/charts/generate_charts.py
```

### 옵션

```
python -m src.main VIDEO [옵션]

필수:
  video                 입력 영상

옵션:
  --output PATH         저장 경로 (기본: output/tracked.mp4)
  --show                실시간으로 보기
  --save                결과 저장 (기본: True)
  --benchmark           속도 측정
  --model FILE          YOLO 모델 (기본: yolo11n.pt)
  --tracker TYPE        트래커 선택: sort, bytetrack, ocsort, botsort,
                        strongsort, deepocsort (기본: botsort)
  --conf CONF           탐지 신뢰도 (0.0~1.0, 기본: 0.3)
  --device              cpu, cuda, mps (자동 감지)
```

### Python 코드로

```python
from src.tracker import PersonTracker

# 트래커 초기화
tracker = PersonTracker(
    model_path="yolo11n.pt",
    tracker_config="configs/botsort.yaml",
    conf_thresh=0.3,
    tracker_type="botsort"
)

# 영상 처리
stats = tracker.process_video(
    source="input_video/sample.mp4",
    output_path="output/tracked.mp4",
    show=True,
    save=True,
)

# 결과 보기
print(f"추적한 객체: {stats['unique_track_ids']}개")
print(f"처리 속도: {stats['avg_fps']:.2f} FPS")
print(f"총 프레임: {stats['total_frames']}")
```

### 트래커 비교하기

```python
from src.evaluation import MultiTrackerEvaluator

evaluator = MultiTrackerEvaluator(video_path="input_video/sample.mp4")
results = evaluator.run_all()

# 순위 출력
for rank, (name, score) in enumerate(results, 1):
    print(f"{rank}. {name}: {score:.2f}점")
```

## Project Structure

```
3i_Engineer_Assignment/
├── src/
│   ├── __init__.py
│   ├── main.py               # CLI entry point
│   ├── tracker.py            # PersonTracker class (unified interface)
│   ├── evaluation.py         # Multi-tracker evaluation framework
│   ├── visualization.py      # Real-time visualization utilities
│   └── benchmark.py          # Performance benchmarking
│
├── configs/
│   ├── botsort.yaml          # BoT-SORT configuration
│   ├── ocsort.yaml           # OC-SORT configuration
│   └── sort.yaml             # SORT configuration
│
├── experiments/
│   ├── evaluate_trackers.py  # Main evaluation script
│   └── results/
│       ├── standard_metrics_report.json  # Raw evaluation results
│       ├── EVALUATION_HIGHLIGHTS.md      # Top 3 trackers summary
│       ├── evolution/                    # Per-tracker analysis
│       ├── frames/                       # Sample tracked frames
│       └── charts/                       # Comparison visualizations
│
├── docs/
│   ├── EXPERIMENT_INSIGHTS.md            # Detailed analysis (10KB+)
│   └── charts/
│       ├── generate_charts.py            # Chart generation script
│       ├── overall_rankings.png          # Tracker performance scores
│       ├── speed_vs_identity.png         # Speed-accuracy trade-off
│       ├── evolution_timeline.png        # Algorithm evolution 2016-2023
│       ├── category_radar.png            # Multi-dimension comparison
│       └── metrics_heatmap.png           # Detailed metric matrix
│
├── external/
│   └── FairMOT/              # Reference implementations
│
├── pyproject.toml            # Project metadata
├── README.md                 # This file
└── LICENSE
```

## 설정 조정

### 설정 파일 (`configs/`)

**BoT-SORT** (`configs/botsort.yaml`)
```yaml
track_buffer: 120           # 잃어버린 트랙을 유지할 프레임 수
with_reid: true             # ReID 사용 여부
reid_weights: 0.3           # ReID 영향도 (0.3 = 30%)
motion_weights: 0.7         # 칼만필터 영향도 (0.7 = 70%)
```

**OC-SORT** (`configs/ocsort.yaml`)
```yaml
track_buffer: 120           # 긴 버퍼 (가려진 객체 처리용)
det_high_thresh: 0.5        # 높은 신뢰도 임계값
det_low_thresh: 0.1         # 낮은 신뢰도 임계값
```

**SORT** (`configs/sort.yaml`)
```yaml
track_buffer: 30            # 짧은 버퍼
min_hits: 3                 # 트랙 시작에 필요한 탐지 수
max_age: 1                  # 잃어버린 트랙 유지 프레임
```

### 뭘 쓸지 선택하기

**빠른 속도가 최우선 (>25 FPS)**
```yaml
tracker_type: ocsort
track_buffer: 120
```

**ID 정확도가 최우선**
```yaml
tracker_type: botsort
with_reid: true
reid_weights: 0.5
```

**컴퓨터가 약한 경우**
```yaml
tracker_type: sort
track_buffer: 30
```

## 성능 측정

### 결과 (1311 프레임, 1280x720, 22번 실험)

| 트래커 | FPS | 딜레이 | ID전환 | 안정성 | 점수 |
|---------|-----|--------|---------|---------|-------|
| OC-SORT | 30.06 | 33ms | 0.845 | 0.247 | 43.60 |
| BoT-SORT | 29.92 | 33ms | 0.811 | 0.133 | 41.45 |
| ByteTrack | 28.24 | 35ms | 0.882 | 0.281 | 41.40 |
| SORT | 27.64 | 36ms | 0.928 | 0.193 | 36.34 |
| StrongSORT | 13.52 | 72ms | 0.815 | 0.257 | 28.65 |
| DeepOCSORT | 14.66 | 69ms | 0.868 | 0.193 | 25.70 |

**지표 설명:**
- **FPS**: 초당 처리 프레임 (높을수록 빠름)
- **ID전환**: ID가 바뀌는 비율 (낮을수록 좋음)
- **안정성**: 트래킹 균일성 (높을수록 좋음)
- **점수**: 40% ID유지 + 30% 안정성 + 30% 속도

### 필요 사양

| 구분 | 최소 | 추천 |
|-----------|---------|-------------|
| CPU | Intel i5 / M1 | Intel i7 / M2 Pro |
| RAM | 8GB | 16GB |
| GPU | 없어도 됨 | NVIDIA RTX 3060+ |
| 저장소 | 2GB | 10GB |

### 실시간 성능 (30 FPS 기준)

- **OC-SORT**: 100% (30.06 FPS ✓)
- **BoT-SORT**: 99.7% (29.92 FPS ✓)
- **ByteTrack**: 94.1% (28.24 FPS)
- **SORT**: 92.1% (27.64 FPS)

## 배운 점 & 삽질 기록

### 처음엔 SORT로 시작했는데...

SORT는 정말 간단했어요. 칼만필터 + 헝가리안 매칭. 근데 ID가 자꾸 바뀌었어요. 같은 사람인데 ID가 여러 번 바뀌는 문제가 있었음.

### ReID를 붙이니까...

StrongSORT처럼 모든 프레임에서 ReID를 사용하면 ID 유지는 확실히 좋아졌는데, 처리 속도가 반으로 줄어들었어요 (30 FPS → 13 FPS). 이건 배포할 수 없다고 생각했음.

### BoT-SORT가 정답이었음

ReID를 선택적으로만 사용하니까 속도는 거의 떨어지지 않으면서 ID 유지가 개선됐어요. 이게 제일 실용적이라고 생각함.

### 깨달은 점들

1. **속도와 정확도는 정말 트레이드오프**: 32% 느려지면서 5% 정도만 개선되는 수준
2. **SORT(2016)도 아직 쓸만함**: 구현도 간단하고 임베디드 시스템에는 충분
3. **측정이 중요함**: 실제로 돌려보지 않으면 뭐가 좋은지 모름
4. **ID 유지와 안정성은 다른 문제**: 같은 트래커인데도 지표마다 순위가 달라짐

---

## 실험 결과

### 상세 결과는...

**[experiments/results/EVALUATION_HIGHLIGHTS.md](./experiments/results/EVALUATION_HIGHLIGHTS.md)** 참고:
- TOP 3 트래커 비교
- 타입별 최고 성능 (Motion-only vs Motion+ReID)
- 흥미로운 발견들
- 뭘 쓸지 조언

### 더 자세히 알고 싶으면

**[docs/EXPERIMENT_INSIGHTS.md](./docs/EXPERIMENT_INSIGHTS.md)**:
- 2016~2023 알고리즘 진화
- 속도 vs 정확도 분석
- ID 유지 순위
- 트래킹 안정성 비교
- 알고리즘 설계 원리
- 800+ 줄 상세 분석

### 비교 그래프

`docs/charts/` 에 있음:

1. **성능 순위** - 트래커 점수 비교
2. **속도 vs ID유지** - 트레이드오프 산점도
3. **진화 과정** - 2016~2023 알고리즘 변화
4. **종합 비교** - 5가지 지표 레이더
5. **상세 비교표** - 모든 지표 히트맵

그래프 다시 만들기:
```bash
python docs/charts/generate_charts.py
```

## 기술 설명

### 알고리즘 타입별

**Motion-Only** (SORT, ByteTrack, OC-SORT)
- 칼만필터 + 헝가리안 매칭만 사용
- 외부 특징 학습 없음
- 평균: 28.65 FPS, 실시간 시스템 용
- 단점: ID 유지율 낮음

**Motion+ReID** (BoT-SORT, StrongSORT, DeepOCSORT)
- 칼만필터 + 학습된 외관 특징
- ReID를 선택적(BoT-SORT) 또는 항상(StrongSORT) 사용
- 평균: 19.37 FPS, 복잡한 장면 용
- 단점: 32% 느림, GPU 필요

### 각 알고리즘의 특징

1. **BoT-SORT의 선택적 ReID**
   - 필요한 순간만 ReID 사용 (비용 절감)
   - 29.92 FPS, 0.811 ID전환율
   - 가성비 최고

2. **OC-SORT의 가려진 객체 처리**
   - 잠깐 안보이는 객체를 추적 유지
   - 43.60점 (최고 균형)
   - 간단하지만 효과적

3. **ByteTrack의 신뢰도 활용**
   - 탐지 신뢰도를 추적 신호로 사용
   - SORT보다 안정적 (0.281 vs 0.193)
   - 추가 비용 거의 없음

### 사용 기술

- **탐지**: YOLOv11n (2.6M 파라미터, 가벼움)
- **추적**: 6가지 알고리즘 (칼만 + 헝가리안 변형)
- **ReID**: ResNet-50 (Motion+ReID 용)
- **시각화**: 실시간 추적선 및 바운딩박스

## 구현 방식

### 설계 결정

1. **통일된 인터페이스**
   - 6개 트래커 모두 같은 방식으로 사용 가능
   - `tracker_type` 파라미터로 선택
   - 쉬운 비교

2. **평가 지표**
   - **ID전환율**: 낮을수록 좋음 (ID 유지)
   - **안정성**: 높을수록 좋음 (균일함)
   - **실시간성**: FPS / 30 (배포 가능성)
   - **종합점수**: 40% ID + 30% 안정 + 30% 속도

3. **모듈화된 구조**
   - 탐지와 추적 분리
   - 시각화 독립적
   - 어떤 트래커든 테스트 가능

### 실험 결과 재미있는 점들

1. **BoT-SORT가 최고**: 선택적 ReID로 속도 유지하면서 ID 유지 개선

2. **SORT(2016)도 쓸만함**: 92% 실시간 점수, 임베디드 시스템용

3. **ID전환 한계가 있음**: 모든 트래커가 0.81~0.93 정도에서 정체
   - 탐지 품질과 장면 복잡도의 한계

4. **ID유지와 안정성은 다름**: BoT-SORT는 ID전환 최고인데 안정성 최악
   - 실제로는 서로 다른 두 문제

5. **ReID 비용이 비선형**: StrongSORT는 BoT-SORT보다 2.2배 느린데 성능은 0.1%만 나음

## 개발 환경

- **OS**: macOS Darwin 24.3.0
- **Python**: 3.11+
- **PyTorch**: 2.9.1+
- **Ultralytics**: 8.4.7+
- **필요한 것**: OpenCV, NumPy, YAML, 칼만필터 라이브러리

## 참고한 논문

- **SORT (2016)**: https://arxiv.org/abs/1602.00763
- **ByteTrack (2021)**: https://arxiv.org/abs/2110.06864
- **OC-SORT (2022)**: https://arxiv.org/abs/2203.14360
- **BoT-SORT (2022)**: https://arxiv.org/abs/2206.14651
- **StrongSORT (2023)**: https://arxiv.org/abs/2304.14526

### 참고 자료

- **MOT Challenge**: https://motchallenge.net/ (표준 벤치마크)
- **KITTI Tracking**: http://www.cvlibs.net/datasets/kitti/eval_tracking.php
- **ByteTrack 코드**: https://github.com/ifzhang/ByteTrack
- **OC-SORT 코드**: https://github.com/noahcao/OC_SORT
- **BoT-SORT 코드**: https://github.com/NirAharon/BoT-SORT
- **Ultralytics**: https://docs.ultralytics.com/

## 배운 것들 (포트폴리오 관점)

이 프로젝트로 배운 점:
- **알고리즘 이해**: 6개 트래킹 알고리즘의 차이와 장단점
- **실험 설계**: 공정한 비교를 위한 측정 방법
- **소프트웨어**: 깔끔한 인터페이스, 모듈화 아키텍처
- **데이터 분석**: 지표 정의, 그래프 해석
- **실시간 성능**: 30 FPS 이상으로 실제 배포 가능한 수준
- **문서화**: 복잡한 알고리즘을 쉽게 설명하는 법

이런 게 필요한 일: 컴퓨터 비전, ML 엔지니어링, 실시간 시스템.

## License

MIT License - See LICENSE file for details
