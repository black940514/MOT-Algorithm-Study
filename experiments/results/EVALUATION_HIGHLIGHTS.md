# MOT Evaluation Highlights

**Generated:** 2026-01-27 | **Experiments:** 22 runs | **Trackers:** 6

## Top 3 Overall Rankings

| Rank | Tracker | Score | Type | Year | Key Strength |
|------|---------|-------|------|------|--------------|
| 1 | **OC-SORT** | 43.60 | Motion-only | 2022 | Best balanced: 30 FPS + good ID consistency |
| 2 | **BoT-SORT** | 41.45 | Motion+ReID | 2022 | Best ID consistency (81.1% preservation) |
| 3 | **ByteTrack** | 41.40 | Motion-only | 2021 | Most stable tracks (0.281 stability score) |

## Category Winners

### Motion-Only Trackers (Speed Champions)
- **Average FPS:** 28.65
- **Best:** OC-SORT (30.06 FPS)
- **Trade-off:** Lower ID consistency (88.5% fragmentation)

### Motion+ReID Trackers (Identity Champions)
- **Average FPS:** 19.37 (32% slower)
- **Best:** BoT-SORT (29.92 FPS + 81.1% ID preservation)
- **Trade-off:** ReID adds ~10ms latency

## Key Insights

### Speed vs Accuracy Trade-off

```
Motion-only:  [========== 28.6 FPS ==========]  88.5% fragmentation
Motion+ReID:  [====== 19.4 FPS ======]          83.2% fragmentation
              └─ 32% slower            └─ 5.3% better identity
```

### Surprising Findings

1. **BoT-SORT breaks the speed penalty** - Achieves ReID benefits at motion-only speeds (29.92 FPS)
2. **SORT (2016) still competitive** - Simple baseline achieves 92% real-time score
3. **StrongSORT/DeepOCSORT struggle** - ReID overhead cuts speed by 50% (13-14 FPS)

## Recommendations

### Real-time Applications (>25 FPS required)
**Choose:** OC-SORT or BoT-SORT
- Both achieve ~30 FPS
- BoT-SORT has better ID consistency if ReID model available
- OC-SORT simpler, no external dependencies

### Identity-Critical Applications (minimize ID switches)
**Choose:** BoT-SORT
- Lowest fragmentation rate (0.811)
- Still maintains 29.92 FPS (real-time capable)
- Best of both worlds

### Embedded/Resource-Constrained
**Choose:** ByteTrack or OC-SORT
- Motion-only, minimal overhead
- ByteTrack: 28 FPS, most stable tracks
- OC-SORT: 30 FPS, better ID consistency

### Long-term Tracking (hours/days)
**Choose:** StrongSORT or ByteTrack
- StrongSORT: Best survival rate (92.7%)
- ByteTrack: Best stability score (0.281)
- Trade-off: StrongSORT is slower (13.5 FPS)

## Methodology Summary

### Derived Metrics
- **Fragmentation Rate:** ID switches / unique IDs (lower = better)
- **Stability Score:** Avg track length / max track length (higher = better)
- **Realtime Score:** min(FPS/30, 1.0) × 100
- **Overall Score:** 40% identity + 30% stability + 30% speed

### Data Sources
Aggregated from 22 experiment runs across:
- `video1_full/` (5,025 frames, 3x passes)
- `video2_full/` (1,311 frames, 3x passes)
- Quick tests (1,311 frames, 1x pass each)

---

**Full details:** See `standard_metrics_report.json` and `EVALUATION_SUMMARY.md`
