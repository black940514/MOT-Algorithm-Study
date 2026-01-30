# 다중 객체 추적(MOT) 비교 실험 설계

## 1. 문제 정의 (Problem Definition)

### 1.1 도메인 컨텍스트
```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Dance Video Tracking Challenge                       │
├─────────────────────────────────────────────────────────────────────────────┤
│  Input: 4-5명의 댄서가 교차하며 춤추는 영상                                      │
│  Challenge: 빈번한 가림(Occlusion), 유사한 외형, 비선형 움직임                    │
│  Goal: 가림 발생 후에도 동일 ID 유지 (ID Consistency)                           │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 핵심 기술적 챌린지

| 챌린지 | 설명 | 난이도 |
|--------|------|--------|
| **Occlusion Handling** | 댄서 교차 시 일시적 검출 실패 후 동일 ID 복원 | ⭐⭐⭐ |
| **Appearance Similarity** | 유사한 의상/체형의 댄서 구분 | ⭐⭐⭐ |
| **Non-linear Motion** | 회전, 점프 등 예측 불가 움직임 | ⭐⭐ |
| **Real-time Processing** | 30+ FPS 실시간 처리 요구 | ⭐⭐ |

### 1.3 평가 목표

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Primary Metrics (HOTA 기반)                         │
├─────────────────────────────────────────────────────────────────────────────┤
│  1. ID Switches ↓ : 트랙 ID가 변경되는 횟수 최소화                              │
│  2. HOTA ↑       : Detection Accuracy × Association Accuracy 균형            │
│  3. IDF1 ↑       : ID 유지 정확도 (Identification F1)                          │
│  4. FPS ↑        : 처리 속도 (실시간성)                                        │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 트래커 선정 (Selection Rationale)

### 2.1 선정 기준 (AI 개발자 관점)

```python
selection_criteria = {
    "실용성": "현재 프로젝트에 통합 가능한가?",
    "비교_가능성": "BoT-SORT와 동일 조건에서 비교 가능한가?",
    "코드_품질": "GitHub 코드가 재현 가능하게 정리되어 있는가?",
    "논문_검증": "Peer-reviewed 논문이 있는가?",
    "벤치마크_성능": "DanceTrack에서 검증된 성능이 있는가?",
    "접근법_다양성": "서로 다른 철학의 트래커인가?",
}
```

### 2.2 선정된 트래커 2개

#### 📊 트래커 1: Deep OC-SORT (ICIP 2023)

**Repository**: https://github.com/GerardMaggiolino/Deep-OC-SORT

| 항목 | 내용 |
|------|------|
| **핵심 혁신** | OC-SORT에 Adaptive ReID 통합 |
| **DanceTrack HOTA** | 61.3 (BoT-SORT: 65.0) |
| **MOT17 HOTA** | 64.9 (1st place) |
| **선택 이유** | BoT-SORT와 동일하게 ReID 사용, 다른 통합 방식 비교 |

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  Deep OC-SORT 아키텍처                                                       │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │   Detector   │ →  │  OC-SORT     │ →  │  Adaptive    │                  │
│  │   (YOLOX)    │    │  (Motion)    │    │   ReID       │                  │
│  └──────────────┘    └──────────────┘    └──────────────┘                  │
│                                                                              │
│  차별점: ReID를 "적응적으로" 활성화 (항상 사용 X)                               │
│  → 외형 변화 큰 경우만 ReID 사용, 불필요한 계산 절약                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

**선택 근거 (AI 개발자 관점)**:
1. BoT-SORT와 **동일한 목표**(Motion + ReID)를 **다른 방식**으로 해결
2. "항상 ReID" vs "적응적 ReID" 비교 → ReID 전략의 효과 검증
3. 공식 논문(ICIP 2023) + DanceTrack 벤치마크 결과 존재

---

#### 📊 트래커 2: UCMCTrack (AAAI 2024)

**Repository**: https://github.com/corfyi/UCMCTrack

| 항목 | 내용 |
|------|------|
| **핵심 혁신** | Uniform Camera Motion Compensation (순수 모션 기반) |
| **MOT17 HOTA** | 65.8 (SOTA, **ReID 없이**) |
| **DanceTrack 지원** | 카메라 파라미터 제공 |
| **선택 이유** | ReID 없이 SOTA 달성 → "ReID가 정말 필요한가?" 검증 |

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  UCMCTrack 아키텍처                                                          │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │   Detector   │ →  │   Camera     │ →  │  Enhanced    │                  │
│  │   (Any)      │    │   Motion     │    │  Kalman      │                  │
│  │              │    │   Compen.    │    │  Filter      │                  │
│  └──────────────┘    └──────────────┘    └──────────────┘                  │
│                                                                              │
│  차별점: ReID 없이 카메라 움직임 보정으로 가림 처리                              │
│  → 700+ FPS 연산 속도, GPU 불필요                                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

**선택 근거 (AI 개발자 관점)**:
1. **2024년 최신 논문** (AAAI 2024) - 가장 최신 SOTA
2. ReID 없이 BoT-SORT와 비슷한 성능 → **ReID 필요성에 대한 반증**
3. "외형 기반" vs "순수 모션 기반" 근본적 접근법 비교
4. 엣지 디바이스 배포 가능성 (GPU 불필요)

---

### 2.3 선정 의사결정 트리

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          트래커 선정 의사결정 과정                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
        ┌───────────────────────────┴───────────────────────────┐
        │                    비교 목적 정의                        │
        │    "BoT-SORT의 ReID 전략이 최선인가?"                     │
        └───────────────────────────┬───────────────────────────┘
                                    │
        ┌───────────────────────────┴───────────────────────────┐
        ▼                                                       ▼
┌───────────────────┐                               ┌───────────────────┐
│   같은 목표,       │                               │   다른 철학,       │
│   다른 방법론      │                               │   다른 접근법      │
│   ────────────    │                               │   ────────────    │
│   Deep OC-SORT   │                               │   UCMCTrack       │
│   (적응적 ReID)   │                               │   (ReID 없음)     │
└───────────────────┘                               └───────────────────┘
        │                                                       │
        └───────────────────────┬───────────────────────────────┘
                                │
        ┌───────────────────────┴───────────────────────────────┐
        │                    검증 가능한 가설                      │
        │                                                        │
        │  H1: 적응적 ReID가 항상 ReID보다 효율적인가?               │
        │  H2: 순수 모션 기반이 댄서 영상에서도 충분한가?             │
        │  H3: 속도-정확도 트레이드오프의 최적점은 어디인가?           │
        └────────────────────────────────────────────────────────┘
```

---

## 3. 실험 설계 (Experiment Design)

### 3.1 실험 가설

| 가설 ID | 가설 | 검증 방법 |
|---------|------|-----------|
| **H1** | Deep OC-SORT의 적응적 ReID가 BoT-SORT의 상시 ReID보다 효율적 | FPS 대비 HOTA 비교 |
| **H2** | UCMCTrack이 댄서 영상(유사 외형)에서는 한계를 보임 | ID Switches 비교 |
| **H3** | 가림 상황에서 ReID 기반 트래커가 모션 기반보다 우수 | 가림 구간별 성능 분석 |

### 3.2 실험 조건

```yaml
# 공통 조건 (Controlled Variables)
detection_model: YOLOv11n
input_videos:
  - input_video/1.mp4  # 1920x1080, 75MB
  - input_video/2.mp4  # 1280x720, 20MB
person_class_only: true
confidence_threshold: 0.5

# 독립 변수 (Independent Variables)
trackers:
  - BoT-SORT (baseline)
  - Deep OC-SORT
  - UCMCTrack

# 종속 변수 (Dependent Variables)
metrics:
  - HOTA (Higher Order Tracking Accuracy)
  - IDF1 (Identification F1)
  - ID_Switches (Lower is better)
  - FPS (Frames Per Second)
  - P95_Latency_ms
```

### 3.3 평가 프로토콜

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Evaluation Protocol                                │
├─────────────────────────────────────────────────────────────────────────────┤
│  1. Warmup: 첫 30프레임 제외 (모델 로딩 시간 배제)                              │
│  2. Iterations: 각 트래커 3회 반복 실행 (분산 측정)                             │
│  3. Statistical Test: Paired t-test (p < 0.05)                               │
│  4. Effect Size: Cohen's d 계산                                              │
│  5. Visualization: 가림 구간 하이라이트 + ID 궤적                               │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. 검증 방법론 (Validation Methodology)

### 4.1 정량적 검증

#### A. 전체 성능 비교
```python
metrics_table = """
| Tracker | HOTA ↑ | IDF1 ↑ | ID_Sw ↓ | FPS ↑ | P95_Lat ↓ |
|---------|--------|--------|---------|-------|-----------|
| BoT-SORT (baseline) | ? | ? | ? | ? | ? |
| Deep OC-SORT | ? | ? | ? | ? | ? |
| UCMCTrack | ? | ? | ? | ? | ? |
"""
```

#### B. 가림 구간별 분석
```python
occlusion_analysis = {
    "no_occlusion": "0% 가림 프레임에서의 성능",
    "partial_occlusion": "50% 이하 가림 프레임",
    "heavy_occlusion": "50% 이상 가림 프레임",
}
```

#### C. 통계적 유의성
```python
statistical_tests = {
    "test": "Paired t-test",
    "significance_level": 0.05,
    "effect_size": "Cohen's d",
    "interpretation": {
        "small": "d < 0.2",
        "medium": "0.2 ≤ d < 0.8",
        "large": "d ≥ 0.8"
    }
}
```

### 4.2 정성적 검증

1. **시각적 검증**: 가림 발생 전후 ID 유지 확인 영상
2. **실패 사례 분석**: ID Switch 발생 원인 분류
3. **엣지 케이스**: 빠른 교차, 긴 가림, 화면 이탈 후 재진입

### 4.3 재현성 보장

```bash
# 실험 재현 명령어
python experiments/tracker_comparison.py \
    --video input_video/2.mp4 \
    --trackers botsort,deep_ocsort,ucmctrack \
    --iterations 3 \
    --output experiments/results/comparison.json
```

---

## 5. 예상 결과 및 시사점

### 5.1 예상 결과

| 시나리오 | 예상 최고 성능 | 근거 |
|----------|----------------|------|
| 전체 HOTA | BoT-SORT | DanceTrack 벤치마크 기준 |
| 처리 속도 | UCMCTrack | ReID 계산 없음, 700+ FPS |
| 가림 복원 | Deep OC-SORT | 적응적 ReID로 효율적 복원 |
| 유사 외형 구분 | BoT-SORT | 상시 ReID 활성화 |

### 5.2 비즈니스/포트폴리오 시사점

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          AI 개발자 포트폴리오 가치                             │
├─────────────────────────────────────────────────────────────────────────────┤
│  1. 문제 정의 능력: 도메인 특성(댄서 영상)에 맞는 평가 설계                      │
│  2. 기술 선택 근거: 왜 이 2개를 선택했는지 논리적 설명                           │
│  3. 과학적 방법론: 가설 수립 → 실험 → 통계 검증 프로세스                         │
│  4. 최신 기술 이해: 2024년 SOTA (UCMCTrack) 적용 및 비교                        │
│  5. 실용적 관점: 속도-정확도 트레이드오프 분석                                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 6. 참고 문헌

### 선정된 트래커 논문
- [Deep OC-SORT](https://arxiv.org/abs/2302.11813) - ICIP 2023
- [UCMCTrack](https://github.com/corfyi/UCMCTrack) - AAAI 2024

### 비교 대상 (Baseline)
- [BoT-SORT](https://arxiv.org/abs/2206.14651) - CVPR 2022
- [OC-SORT](https://arxiv.org/abs/2203.14360) - CVPR 2023

### 벤치마크
- [DanceTrack](https://dancetrack.github.io/) - Multi-Object Tracking in Uniform Appearance
- [MOTChallenge](https://motchallenge.net/) - Multi-Object Tracking Benchmark

### 평가 지표
- [HOTA](https://link.springer.com/article/10.1007/s11263-020-01375-2) - Higher Order Tracking Accuracy
- [TrackEval](https://github.com/JonathonLuiten/TrackEval) - Official evaluation toolkit

---

*이 문서는 AI 개발자 포트폴리오를 위한 체계적인 실험 설계 가이드입니다.*
*작성일: 2026-01-25*
