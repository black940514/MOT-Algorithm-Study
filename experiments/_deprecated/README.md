# Deprecated Scripts

These scripts have been superseded by `evolution_tracker_comparison.py`.

## Why Deprecated?

| Script | Lines | Reason |
|--------|-------|--------|
| `tracker_comparison.py` | 552 | Basic comparison, limited to 2 trackers |
| `metrics_evaluation.py` | 575 | Overlapping functionality with evolution script |

## Recommended Alternative

Use `experiments/evolution_tracker_comparison.py` for all tracker comparisons:

```bash
python experiments/evolution_tracker_comparison.py \
    --video input_video/sample.mp4 \
    --output experiments/results/evolution/
```

## Migration Notes

- `TrackerComparison` class → Use `EvolutionTrackerComparison`
- `MetricsEvaluator` class → Use `EvolutionTrackerComparison` with custom metrics
- Results format is compatible

## Removal Timeline

These files will be removed in a future cleanup. Update any references to use the recommended alternative.
