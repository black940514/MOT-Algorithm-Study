# Tools Documentation

This directory contains utility scripts for ground truth generation and evaluation.

## generate_pseudo_gt.py

Generate pseudo ground truth from high-confidence YOLO detections with BoT-SORT tracking.

### Quick Start

```bash
# Generate GT for video_2.mp4
python tools/generate_pseudo_gt.py \
    --video input_video/2.mp4 \
    --output data/gt/video_2/gt.txt
```

### Advanced Usage

```bash
# Custom confidence threshold (higher = cleaner, lower = more complete)
python tools/generate_pseudo_gt.py \
    --video input_video/2.mp4 \
    --output data/gt/video_2/gt.txt \
    --conf-threshold 0.8

# Use different YOLO model
python tools/generate_pseudo_gt.py \
    --video input_video/2.mp4 \
    --output data/gt/video_2/gt.txt \
    --model yolo11s.pt

# Verify existing GT file
python tools/generate_pseudo_gt.py --verify data/gt/video_2/gt.txt

# Quiet mode (no progress output)
python tools/generate_pseudo_gt.py \
    --video input_video/2.mp4 \
    --output data/gt/video_2/gt.txt \
    --quiet
```

### Output Format

MOT Challenge format (MOT16):
```
frame_id,track_id,x,y,w,h,conf,class,visibility
1,1,100.5,200.3,50.2,120.8,1,-1,-1
1,2,300.1,250.9,45.3,110.2,1,-1,-1
```

- **frame_id**: Frame number (1-indexed)
- **track_id**: Unique track identifier
- **x, y**: Top-left corner coordinates
- **w, h**: Box width and height
- **conf**: Confidence (1.0 for GT)
- **class**: Object class (-1 for GT)
- **visibility**: Visibility ratio (-1 for GT)

### Methodology

1. **Detection**: YOLO11n with confidence >= 0.7 (person class only)
2. **Tracking**: BoT-SORT (Motion + ReID + Camera Motion Compensation)
3. **Export**: MOT Challenge format for standard evaluation

See `data/gt/README.md` for detailed methodology and limitations.

### Integration with Evaluation

```python
from experiments.metrics_evaluation import MOTMetrics

# Load pseudo-GT
evaluator = MOTMetrics(gt_path="data/gt/video_2/gt.txt")

# Evaluate tracker predictions
metrics = evaluator.evaluate_tracking_file(pred_path="output/tracker_results.txt")

print(f"MOTA: {metrics['mota']:.2%}")
print(f"IDF1: {metrics['idf1']:.2%}")
print(f"HOTA: {metrics['hota']:.2%}")
```

### Performance Notes

- Processing time: ~2-5 minutes for 500-frame video (CPU)
- Memory usage: ~500MB (YOLO11n + BoT-SORT)
- GPU recommended for faster processing (set device in YOLO config)

### Troubleshooting

**Error: "Tracker config not found"**
```bash
# Ensure botsort.yaml exists
ls configs/botsort.yaml
```

**Low detection rate (<50%)**
- Try lower confidence threshold: `--conf-threshold 0.6`
- Check video quality and lighting conditions
- Verify YOLO model is appropriate for the scene

**High ID switch count**
- Indicates tracking instability in pseudo-GT
- May need to tune BoT-SORT parameters
- Consider manual verification of difficult frames

### Best Practices

1. **Confidence Threshold Selection**:
   - 0.7 (default): Good balance for most scenes
   - 0.8: Cleaner GT, fewer false positives
   - 0.6: More complete coverage, higher FP risk

2. **Quality Verification**:
   - Always run `--verify` after generation
   - Check unique ID count vs. expected persons
   - Spot-check difficult frames (occlusions, far distance)

3. **Multiple Runs**:
   - For critical evaluations, generate GT multiple times
   - Average results to reduce noise from tracker randomness

4. **Storage**:
   - GT files are small (~50KB for 500 frames)
   - Commit to git for reproducibility
   - Document generation parameters in filename or metadata

## Future Tools

- `evaluate_trackers.py`: Automated evaluation against GT
- `visualize_gt.py`: Visualize GT overlays on video
- `merge_gt_runs.py`: Consensus GT from multiple runs
