# Multi-Object Tracking Evaluation Summary

**Generated:** 2026-01-27T23:34:29.903691

**Total Experiments:** 22

**Trackers Evaluated:** 6

---

## Executive Summary

### Key Findings

- OCSORT achieves the highest overall score (43.60/100)
- BOTSORT has the best ID consistency with fragmentation rate of 0.811
- BYTETRACK provides the most stable tracks with stability score of 0.281
- OCSORT is the fastest at 30.06 FPS

### Trade-off Analysis

- Motion-only trackers (sort, bytetrack, ocsort) are 28.6 FPS vs ReID trackers at 19.4 FPS
- ReID trackers achieve 16.8% identity preservation vs 11.5% for motion-only

### Recommendations by Use Case

**Real Time Applications:** OCSORT
- Highest FPS (30.06) with acceptable tracking quality

**Identity Critical Applications:** BOTSORT
- Best ID consistency (fragmentation rate: 0.811)

**Balanced Applications:** OCSORT
- Best overall score (43.60/100) balancing speed, accuracy, and stability

**Long Term Tracking:** BYTETRACK
- Highest stability score (0.281)

---

## Rankings

### Overall Performance

| Rank | Tracker | Overall Score | Identity Score | Stability Score | Realtime Score |
|------|---------|--------------|----------------|-----------------|----------------|
| 1 | **OCSORT** | 43.60 | 15.50 | 0.247 | 100.00 |
| 2 | **BOTSORT** | 41.45 | 18.87 | 0.133 | 99.75 |
| 3 | **BYTETRACK** | 41.40 | 11.83 | 0.281 | 94.12 |
| 4 | **SORT** | 36.34 | 7.25 | 0.193 | 92.13 |
| 5 | **STRONGSORT** | 28.65 | 18.52 | 0.257 | 45.07 |
| 6 | **DEEPOCSORT** | 25.70 | 13.16 | 0.193 | 48.85 |

### ID Consistency (Lower Fragmentation = Better)

| Rank | Tracker | Fragmentation Rate | Avg Unique IDs | Avg ID Switches |
|------|---------|-------------------|----------------|------------------|
| 1 | **BOTSORT** | 0.811 | 26.5 | 21.5 |
| 2 | **STRONGSORT** | 0.815 | 27.0 | 22.0 |
| 3 | **OCSORT** | 0.845 | 32.2 | 27.2 |
| 4 | **DEEPOCSORT** | 0.868 | 38.0 | 33.0 |
| 5 | **BYTETRACK** | 0.882 | 42.2 | 37.2 |
| 6 | **SORT** | 0.928 | 69.0 | 64.0 |

### Tracking Stability

| Rank | Tracker | Stability Score | Avg Track Length | Survival Rate (30f) |
|------|---------|----------------|------------------|---------------------|
| 1 | **BYTETRACK** | 0.281 | 396.5 | 0.899 |
| 2 | **STRONGSORT** | 0.257 | 1073.1 | 0.927 |
| 3 | **OCSORT** | 0.247 | 415.1 | 0.780 |
| 4 | **SORT** | 0.193 | 179.0 | 0.563 |
| 5 | **DEEPOCSORT** | 0.193 | 752.0 | 0.875 |
| 6 | **BOTSORT** | 0.133 | 590.5 | 0.781 |

### Speed Performance

| Rank | Tracker | FPS | Realtime Score | Latency (p50) |
|------|---------|-----|----------------|---------------|
| 1 | **OCSORT** | 30.06 | 100.00% | 33.24 ms |
| 2 | **BOTSORT** | 29.92 | 99.75% | 33.11 ms |
| 3 | **BYTETRACK** | 28.23 | 94.12% | 35.34 ms |
| 4 | **SORT** | 27.64 | 92.13% | 35.92 ms |
| 5 | **DEEPOCSORT** | 14.66 | 48.85% | 69.11 ms |
| 6 | **STRONGSORT** | 13.52 | 45.07% | 72.19 ms |

---

## Category Analysis

### Motion Only

**Trackers:** SORT, BYTETRACK, OCSORT

**Best Performer:** OCSORT

**Average Metrics:**
- Fragmentation Rate: 0.885
- Stability Score: 0.240
- FPS: 28.65
- Overall Score: 40.45

### Motion Reid

**Trackers:** STRONGSORT, DEEPOCSORT, BOTSORT

**Best Performer:** BOTSORT

**Average Metrics:**
- Fragmentation Rate: 0.832
- Stability Score: 0.194
- FPS: 19.37
- Overall Score: 31.94

---

## Detailed Metrics by Tracker

### BOTSORT

**Type:** motion_reid | **Year:** 2022 | **Runs:** 4

#### Derived Metrics
- Overall Score: **41.45/100**
- Identity Score: 18.87/100 (fragmentation: 0.811)
- Stability Score: 0.133
- Realtime Score: 99.75% (@ 30 FPS baseline)

#### ID Metrics (Mean ± Std)
- Unique IDs: 26.5 ± 7.0
- ID Switches: 21.5 ± 7.0

#### Track Quality (Mean ± Std)
- Avg Track Length: 590.5 ± 597.9 frames
- Max Track Length: 4452.5 ± 4777.8 frames
- Survival Rate (30f): 0.781 ± 0.099

#### Performance (Mean ± Std)
- FPS: 29.92 ± 3.54
- Latency (p50): 33.11 ± 4.00 ms
- Latency (p95): 37.43 ± 4.42 ms

### BYTETRACK

**Type:** motion_only | **Year:** 2021 | **Runs:** 4

#### Derived Metrics
- Overall Score: **41.40/100**
- Identity Score: 11.83/100 (fragmentation: 0.882)
- Stability Score: 0.281
- Realtime Score: 94.12% (@ 30 FPS baseline)

#### ID Metrics (Mean ± Std)
- Unique IDs: 42.2 ± 48.9
- ID Switches: 37.2 ± 48.9

#### Track Quality (Mean ± Std)
- Avg Track Length: 396.5 ± 47.9 frames
- Max Track Length: 1410.2 ± 270.5 frames
- Survival Rate (30f): 0.899 ± 0.020

#### Performance (Mean ± Std)
- FPS: 28.23 ± 3.57
- Latency (p50): 35.34 ± 4.48 ms
- Latency (p95): 40.07 ± 4.92 ms

### DEEPOCSORT

**Type:** motion_reid | **Year:** 2023 | **Runs:** 2

#### Derived Metrics
- Overall Score: **25.70/100**
- Identity Score: 13.16/100 (fragmentation: 0.868)
- Stability Score: 0.193
- Realtime Score: 48.85% (@ 30 FPS baseline)

#### ID Metrics (Mean ± Std)
- Unique IDs: 38.0 ± 15.6
- ID Switches: 33.0 ± 15.6

#### Track Quality (Mean ± Std)
- Avg Track Length: 752.0 ± 454.9 frames
- Max Track Length: 3898.5 ± 1614.3 frames
- Survival Rate (30f): 0.875 ± 0.033

#### Performance (Mean ± Std)
- FPS: 14.66 ± 1.41
- Latency (p50): 69.11 ± 7.45 ms
- Latency (p95): 76.50 ± 6.31 ms

### OCSORT

**Type:** motion_only | **Year:** 2022 | **Runs:** 4

#### Derived Metrics
- Overall Score: **43.60/100**
- Identity Score: 15.50/100 (fragmentation: 0.845)
- Stability Score: 0.247
- Realtime Score: 100.00% (@ 30 FPS baseline)

#### ID Metrics (Mean ± Std)
- Unique IDs: 32.2 ± 20.5
- ID Switches: 27.2 ± 20.5

#### Track Quality (Mean ± Std)
- Avg Track Length: 415.1 ± 314.0 frames
- Max Track Length: 1683.2 ± 1157.4 frames
- Survival Rate (30f): 0.780 ± 0.123

#### Performance (Mean ± Std)
- FPS: 30.06 ± 3.06
- Latency (p50): 33.24 ± 3.49 ms
- Latency (p95): 37.51 ± 3.83 ms

### SORT

**Type:** motion_only | **Year:** 2016 | **Runs:** 5

#### Derived Metrics
- Overall Score: **36.34/100**
- Identity Score: 7.25/100 (fragmentation: 0.928)
- Stability Score: 0.193
- Realtime Score: 92.13% (@ 30 FPS baseline)

#### ID Metrics (Mean ± Std)
- Unique IDs: 69.0 ± 24.6
- ID Switches: 64.0 ± 24.6

#### Track Quality (Mean ± Std)
- Avg Track Length: 179.0 ± 172.9 frames
- Max Track Length: 925.8 ± 806.7 frames
- Survival Rate (30f): 0.563 ± 0.163

#### Performance (Mean ± Std)
- FPS: 27.64 ± 3.34
- Latency (p50): 35.92 ± 4.06 ms
- Latency (p95): 40.88 ± 5.99 ms

### STRONGSORT

**Type:** motion_reid | **Year:** 2023 | **Runs:** 2

#### Derived Metrics
- Overall Score: **28.65/100**
- Identity Score: 18.52/100 (fragmentation: 0.815)
- Stability Score: 0.257
- Realtime Score: 45.07% (@ 30 FPS baseline)

#### ID Metrics (Mean ± Std)
- Unique IDs: 27.0 ± 18.4
- ID Switches: 22.0 ± 18.4

#### Track Quality (Mean ± Std)
- Avg Track Length: 1073.1 ± 343.8 frames
- Max Track Length: 4168.5 ± 2386.5 frames
- Survival Rate (30f): 0.927 ± 0.003

#### Performance (Mean ± Std)
- FPS: 13.52 ± 0.40
- Latency (p50): 72.19 ± 0.40 ms
- Latency (p95): 108.10 ± 19.02 ms

---

## Methodology

### Derived Metrics

**Fragmentation Rate** = ID Switches / Unique IDs
- Lower is better (0 = no fragmentation, 1 = complete fragmentation)

**Stability Score** = Avg Track Length / Max Track Length
- Higher is better (closer to 1 = more uniform track lengths)

**Realtime Score** = min(FPS / 30, 1.0) × 100
- Percentage of 30 FPS real-time capability

**Identity Score** = (1 - Fragmentation Rate) × 100
- Percentage representing identity preservation

**Overall Score** = 0.40 × Identity Score + 0.30 × Stability Score × 100 + 0.30 × Realtime Score
- Weighted combination balancing identity, stability, and speed

### Statistics

All metrics report mean, median, min, max, and standard deviation across multiple runs.
