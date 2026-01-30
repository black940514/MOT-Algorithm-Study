# Tracker Evaluation Results

This directory contains comprehensive evaluation results from multi-object tracking experiments.

## Quick Access

| File | Description | Best For |
|------|-------------|----------|
| [EVALUATION_HIGHLIGHTS.md](EVALUATION_HIGHLIGHTS.md) | Executive summary & key insights | Quick overview (5 min read) |
| [EVALUATION_SUMMARY.md](EVALUATION_SUMMARY.md) | Detailed rankings & metrics | In-depth analysis (15 min read) |
| [standard_metrics_report.json](standard_metrics_report.json) | Complete data & statistics | Programmatic access, further analysis |

## File Structure

```
experiments/results/
├── README.md                          # This file
├── EVALUATION_HIGHLIGHTS.md           # Executive summary
├── EVALUATION_SUMMARY.md              # Detailed report
├── standard_metrics_report.json       # Complete metrics data
└── evolution/                         # Raw experiment results
    ├── video1_full/
    │   └── evolution_comparison_1.json
    ├── video2_full/
    │   └── evolution_comparison_2.json
    ├── test/
    │   └── evolution_comparison_2.json
    ├── quick_test/
    │   └── evolution_comparison_2.json
    ├── video_test/
    │   └── evolution_comparison_2.json
    └── fairmot_test/
        └── evolution_comparison_2.json
```

## Trackers Evaluated

| Tracker | Type | Year | Runs | Key Feature |
|---------|------|------|------|-------------|
| **SORT** | Motion-only | 2016 | 5 | Baseline, simple Kalman filter |
| **ByteTrack** | Motion-only | 2021 | 4 | Low-confidence detection recovery |
| **OC-SORT** | Motion-only | 2022 | 4 | Observation-centric association |
| **StrongSORT** | Motion+ReID | 2023 | 2 | Advanced ReID integration |
| **DeepOCSORT** | Motion+ReID | 2023 | 2 | OC-SORT + appearance features |
| **BoT-SORT** | Motion+ReID | 2022 | 4 | Best-of-two-worlds (motion+ReID) |

## Evaluation Metrics

### Standard MOT Metrics
- **Unique IDs:** Total unique track IDs assigned
- **ID Switches:** Number of identity changes
- **Track Length:** Average and max frames per track
- **Survival Rate:** Tracks lasting >30 frames
- **FPS:** Frames per second processing speed

### Derived Metrics
- **Fragmentation Rate:** ID switches / unique IDs (0-1, lower better)
- **Stability Score:** Avg length / max length (0-1, higher better)
- **Realtime Score:** Capability to run at 30 FPS (%)
- **Identity Score:** Identity preservation (%)
- **Overall Score:** Weighted combination (0-100)

## Key Findings

### Top 3 Overall
1. **OC-SORT** (43.60/100) - Best balanced performance
2. **BoT-SORT** (41.45/100) - Best ID consistency
3. **ByteTrack** (41.40/100) - Most stable tracks

### Best by Category
- **Speed:** OC-SORT (30.06 FPS)
- **ID Consistency:** BoT-SORT (81.1% preservation)
- **Stability:** ByteTrack (0.281 stability score)
- **Survival:** StrongSORT (92.7% @ 30 frames)

### Trade-offs
- Motion-only trackers: **28.6 FPS** avg, 88.5% fragmentation
- Motion+ReID trackers: **19.4 FPS** avg, 83.2% fragmentation
- **BoT-SORT exception:** Achieves ReID benefits at 29.9 FPS

## Usage Recommendations

### Choose OC-SORT for:
- Real-time applications (>25 FPS required)
- Embedded/edge deployment
- Simplicity & no external dependencies

### Choose BoT-SORT for:
- Identity-critical applications
- Balanced speed + accuracy
- When ReID model is available

### Choose ByteTrack for:
- Long-term tracking stability
- Resource-constrained environments
- Crowded scenes with occlusions

### Choose StrongSORT for:
- Best possible identity preservation
- Non-real-time offline processing
- When accuracy > speed

## Data Sources

Experiments run on videos:
- **Video 1:** 5,025 frames (multiple tracking passes)
- **Video 2:** 1,311 frames (multiple tracking passes)

Total: **22 experiment runs** across 6 trackers

## Methodology

See [EVALUATION_SUMMARY.md](EVALUATION_SUMMARY.md#methodology) for detailed scoring methodology.

Overall Score Formula:
```
Overall = 0.40 × Identity Score
        + 0.30 × Stability Score × 100
        + 0.30 × Realtime Score
```

## Reproducing Results

To regenerate evaluation reports:

```bash
cd experiments
python3 generate_evaluation_report.py
```

This will:
1. Load all `evolution_comparison_*.json` files
2. Aggregate metrics by tracker
3. Compute derived metrics and rankings
4. Generate JSON report and markdown summaries

---

**Last Updated:** 2026-01-27

**Report Generation Script:** [generate_evaluation_report.py](../generate_evaluation_report.py)
