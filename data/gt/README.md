# Pseudo Ground Truth Methodology

## Overview

This directory contains pseudo-ground truth (Pseudo-GT) generated from high-confidence YOLO detections with BoT-SORT tracking. Since manual annotation is time-consuming and labor-intensive, we use automated high-confidence detections as a proxy for ground truth to enable quantitative tracker evaluation.

## Generation Methodology

### 1. Detection Phase
- **Model**: YOLO11n pre-trained on COCO (person class only)
- **Confidence Threshold**: 0.7 (High confidence to minimize false positives)
- **Rationale**: Higher confidence threshold reduces false positives, providing cleaner pseudo-GT

### 2. Tracking Phase
- **Tracker**: BoT-SORT (Motion + ReID + Camera Motion Compensation)
- **Configuration**: `configs/botsort.yaml`
- **Rationale**: BoT-SORT provides stable tracking with ReID to minimize ID switches

### 3. Export Format
MOT Challenge format (MOTChallenge/MOT16):

```
frame_id,track_id,x,y,w,h,conf,class,visibility
```

**Fields:**
- `frame_id`: Frame number (1-indexed)
- `track_id`: Unique track identifier (1-indexed)
- `x, y`: Top-left corner of bounding box
- `w, h`: Width and height of bounding box
- `conf`: Detection confidence (always 1 for GT)
- `class`: Object class (-1 for GT, not used)
- `visibility`: Visibility ratio (-1 for GT, not used)

**Example:**
```
1,1,100.5,200.3,50.2,120.8,1,-1,-1
1,2,300.1,250.9,45.3,110.2,1,-1,-1
2,1,102.3,201.5,50.5,121.0,1,-1,-1
```

## Limitations

### Pseudo-GT vs. True Ground Truth
This is **pseudo-GT**, not manually annotated ground truth:

| Aspect | Pseudo-GT | True GT |
|--------|-----------|---------|
| **False Positives** | May exist (minimized by conf=0.7) | None (manually verified) |
| **False Negatives** | Missed low-confidence detections | None (all objects annotated) |
| **ID Switches** | Possible (from BoT-SORT) | None (consistent IDs) |
| **Occlusion Handling** | Limited (detector dependent) | Perfect (human judgment) |
| **Box Precision** | Model-dependent | Pixel-perfect |

### Use Cases
- **Suitable for**: Comparative evaluation between trackers, relative performance metrics
- **Not suitable for**: Absolute accuracy claims, publication-grade benchmarks

### Confidence Threshold Selection

| Threshold | Trade-off |
|-----------|-----------|
| 0.5 (Low) | More detections, but higher false positive rate |
| **0.7 (High)** | **Cleaner GT, fewer false positives (chosen)** |
| 0.9 (Very High) | Minimal false positives, but misses difficult cases |

We chose **0.7** as a balance between detection completeness and false positive minimization.

## Directory Structure

```
data/gt/
├── README.md           # This file
├── video_2/
│   └── gt.txt         # Pseudo-GT for video_2.mp4
└── video_3/           # (Future videos)
    └── gt.txt
```

## Generation Script

The pseudo-GT is generated using:

```bash
python tools/generate_pseudo_gt.py \
    --video input_video/2.mp4 \
    --output data/gt/video_2/gt.txt \
    --conf-threshold 0.7 \
    --tracker botsort
```

See `tools/generate_pseudo_gt.py` for implementation details.

## Usage in Evaluation

To evaluate a tracker against pseudo-GT:

```python
from experiments.metrics_evaluation import MOTMetrics

evaluator = MOTMetrics(gt_path="data/gt/video_2/gt.txt")
metrics = evaluator.evaluate_tracking_file(pred_path="output/tracker_results.txt")
print(f"MOTA: {metrics['mota']:.2%}")
print(f"IDF1: {metrics['idf1']:.2%}")
```

## Future Improvements

1. **Multi-run Consensus**: Average results from multiple runs to reduce noise
2. **Manual Verification**: Spot-check difficult frames for quality assurance
3. **Confidence Calibration**: Analyze optimal threshold per video scene
4. **Temporal Smoothing**: Apply smoothing to reduce box jitter
5. **True Ground Truth**: Replace with manual annotation for final evaluation

## References

- MOT Challenge format: https://motchallenge.net/
- BoT-SORT paper: https://arxiv.org/abs/2206.14651
- YOLO11: https://docs.ultralytics.com/
