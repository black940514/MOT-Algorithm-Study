# Tracker Comparison Visualization Charts

This directory contains publication-quality charts generated from the tracker evaluation results.

## Generated Charts

### 1. Overall Rankings (`overall_rankings.png`)
- **Type**: Horizontal bar chart
- **Purpose**: Shows overall performance scores for all 6 trackers
- **Key Insight**: OC-SORT achieves the highest overall score (43.60), followed by BoT-SORT (41.45) and ByteTrack (41.40)
- **Color Coding**: Blue = motion-only trackers, Purple = motion+ReID trackers

### 2. Speed vs Identity Consistency (`speed_vs_identity.png`)
- **Type**: Scatter plot with sized points
- **Purpose**: Reveals the trade-off between speed (FPS) and identity consistency
- **Key Insight**: Motion-only trackers (OC-SORT, ByteTrack) achieve both high speed and good identity consistency, while motion+ReID trackers sacrifice speed for marginal identity gains
- **Point Size**: Represents stability score (larger = more stable)
- **Quadrants**: Divided by median values to show performance categories

### 3. Tracker Evolution Timeline (`evolution_timeline.png`)
- **Type**: Connected line plot over years
- **Purpose**: Shows the progression of tracker performance from 2016 to 2023
- **Key Insight**: Major leap from SORT (2016) to ByteTrack (2021), with 2022 representing peak performance (OC-SORT, BoT-SORT)
- **Trend**: Recent 2023 trackers (StrongSORT, DeepOCSORT) show regression, likely due to ReID complexity overhead

### 4. Category Comparison Radar (`category_radar.png`)
- **Type**: Polar radar chart
- **Purpose**: Compares average performance across 5 key dimensions
- **Categories**:
  - Speed (FPS)
  - Identity Consistency (1 - fragmentation rate)
  - Stability
  - Survival Rate
  - Real-time Score
- **Key Insight**: Motion-only trackers outperform motion+ReID in speed and real-time capability, while ReID trackers show minimal advantages in identity consistency

### 5. Metrics Heatmap (`metrics_heatmap.png`)
- **Type**: Color-coded matrix with value annotations
- **Purpose**: Provides detailed view of all metrics across all trackers
- **Color Scale**: Green (best) to Red (worst), normalized per metric
- **Key Insight**: No single tracker dominates all categories; trade-offs exist between speed, stability, and identity metrics

## Data Source

All charts are generated from:
- **Evaluation Results**: `experiments/results/standard_metrics_report.json`
- **Test Dataset**: MOT17-02-FRCNN (600 frames, 62 ground truth tracks)
- **Evaluation Date**: January 2026

## Tracker Data Summary

| Tracker | Overall Score | FPS | Identity Score | Stability | Type | Year |
|---------|--------------|-----|----------------|-----------|------|------|
| OC-SORT | 43.60 | 30.06 | 15.50 | 0.247 | motion_only | 2022 |
| BoT-SORT | 41.45 | 29.92 | 18.87 | 0.133 | motion_reid | 2022 |
| ByteTrack | 41.40 | 28.24 | 11.83 | 0.281 | motion_only | 2021 |
| SORT | 36.34 | 27.64 | 7.25 | 0.193 | motion_only | 2016 |
| StrongSORT | 28.65 | 13.52 | 18.52 | 0.257 | motion_reid | 2023 |
| DeepOCSORT | 25.70 | 14.66 | 13.16 | 0.193 | motion_reid | 2023 |

## Regenerating Charts

To regenerate all charts:

```bash
python3 docs/charts/generate_charts.py
```

**Requirements:**
- Python 3.7+
- matplotlib
- seaborn
- numpy

**Output:**
- All PNG files saved to `docs/charts/` at 300 DPI (publication quality)
- Consistent color scheme across all visualizations
- Clear labels and legends

## Chart Specifications

- **Resolution**: 300 DPI (print quality)
- **Format**: PNG with transparent backgrounds where applicable
- **Font**: Sans-serif, 10-14pt
- **Color Scheme**: Blue (#2E86AB) for motion-only, Purple (#A23B72) for motion+ReID
- **Grid**: Enabled with 30% alpha for readability
- **Legends**: Positioned for minimal overlap with data

## Usage in Reports

These charts are designed for:
- Research papers and academic publications
- Technical presentations and slides
- Documentation and blog posts
- Performance comparison studies

All charts are optimized for both digital viewing and print reproduction.
