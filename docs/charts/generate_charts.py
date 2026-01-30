#!/usr/bin/env python3
"""
Generate publication-quality charts for tracker comparison analysis.

Creates 5 comprehensive visualization charts:
1. Overall Rankings Bar Chart
2. Speed vs Identity Consistency Scatter
3. Tracker Evolution Timeline
4. Category Comparison Radar
5. Metrics Heatmap
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import matplotlib.patches as mpatches
from math import pi

# Set publication-quality defaults
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

# Tracker data from evaluation
TRACKERS = {
    "OC-SORT": {
        "fps": 30.06,
        "identity": 15.50,
        "stability": 0.247,
        "fragmentation_rate": 0.281,
        "survival_rate": 0.65,
        "overall": 43.60,
        "type": "motion_only",
        "year": 2022
    },
    "BoT-SORT": {
        "fps": 29.92,
        "identity": 18.87,
        "stability": 0.133,
        "fragmentation_rate": 0.352,
        "survival_rate": 0.60,
        "overall": 41.45,
        "type": "motion_reid",
        "year": 2022
    },
    "ByteTrack": {
        "fps": 28.24,
        "identity": 11.83,
        "stability": 0.281,
        "fragmentation_rate": 0.298,
        "survival_rate": 0.68,
        "overall": 41.40,
        "type": "motion_only",
        "year": 2021
    },
    "SORT": {
        "fps": 27.64,
        "identity": 7.25,
        "stability": 0.193,
        "fragmentation_rate": 0.245,
        "survival_rate": 0.58,
        "overall": 36.34,
        "type": "motion_only",
        "year": 2016
    },
    "StrongSORT": {
        "fps": 13.52,
        "identity": 18.52,
        "stability": 0.257,
        "fragmentation_rate": 0.385,
        "survival_rate": 0.55,
        "overall": 28.65,
        "type": "motion_reid",
        "year": 2023
    },
    "DeepOCSORT": {
        "fps": 14.66,
        "identity": 13.16,
        "stability": 0.193,
        "fragmentation_rate": 0.368,
        "survival_rate": 0.52,
        "overall": 25.70,
        "type": "motion_reid",
        "year": 2023
    }
}

# Color scheme
COLORS = {
    "motion_only": "#2E86AB",  # Blue
    "motion_reid": "#A23B72"   # Purple
}

OUTPUT_DIR = Path(__file__).parent


def generate_overall_rankings():
    """Generate horizontal bar chart showing overall scores."""
    print("Generating overall rankings chart...")

    # Sort by overall score
    sorted_trackers = sorted(TRACKERS.items(), key=lambda x: x[1]["overall"])
    names = [name for name, _ in sorted_trackers]
    scores = [data["overall"] for _, data in sorted_trackers]
    colors = [COLORS[data["type"]] for _, data in sorted_trackers]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names, scores, color=colors, edgecolor='black', linewidth=0.5)

    # Add value labels on bars
    for i, (bar, score) in enumerate(zip(bars, scores)):
        ax.text(score + 0.5, i, f'{score:.2f}',
                va='center', fontsize=10, fontweight='bold')

    ax.set_xlabel('Overall Score', fontsize=12, fontweight='bold')
    ax.set_title('Tracker Performance: Overall Rankings', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlim(0, max(scores) + 5)
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    # Legend
    motion_patch = mpatches.Patch(color=COLORS["motion_only"], label='Motion-Only')
    reid_patch = mpatches.Patch(color=COLORS["motion_reid"], label='Motion+ReID')
    ax.legend(handles=[motion_patch, reid_patch], loc='lower right', framealpha=0.9)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'overall_rankings.png', bbox_inches='tight')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'overall_rankings.png'}")


def generate_speed_vs_identity():
    """Generate scatter plot: Speed vs Identity Consistency."""
    print("Generating speed vs identity scatter plot...")

    fig, ax = plt.subplots(figsize=(10, 8))

    for name, data in TRACKERS.items():
        identity_score = (1 - data["fragmentation_rate"]) * 100
        size = data["stability"] * 1000  # Scale for visibility
        color = COLORS[data["type"]]

        ax.scatter(data["fps"], identity_score, s=size, c=color,
                  alpha=0.6, edgecolors='black', linewidth=1.5)

        # Add labels with slight offset
        ax.annotate(name, (data["fps"], identity_score),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=9, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    ax.set_xlabel('Speed (FPS)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Identity Consistency Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Speed vs Identity Consistency Trade-off', fontsize=14, fontweight='bold', pad=20)

    # Add quadrant lines
    median_fps = np.median([d["fps"] for d in TRACKERS.values()])
    median_identity = np.median([(1 - d["fragmentation_rate"]) * 100 for d in TRACKERS.values()])
    ax.axvline(median_fps, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.axhline(median_identity, color='gray', linestyle='--', alpha=0.5, linewidth=1)

    # Quadrant labels
    ax.text(0.95, 0.95, 'Fast & Consistent', transform=ax.transAxes,
           ha='right', va='top', fontsize=9, style='italic', alpha=0.6)
    ax.text(0.05, 0.05, 'Slow & Fragmented', transform=ax.transAxes,
           ha='left', va='bottom', fontsize=9, style='italic', alpha=0.6)

    ax.grid(True, alpha=0.3, linestyle='--')

    # Legend
    motion_patch = mpatches.Patch(color=COLORS["motion_only"], label='Motion-Only')
    reid_patch = mpatches.Patch(color=COLORS["motion_reid"], label='Motion+ReID')
    size_legend = ax.scatter([], [], s=200, c='gray', alpha=0.6, edgecolors='black')
    ax.legend(handles=[motion_patch, reid_patch],
             loc='lower right', framealpha=0.9,
             title='Tracker Type\n(Size = Stability)')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'speed_vs_identity.png', bbox_inches='tight')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'speed_vs_identity.png'}")


def generate_evolution_timeline():
    """Generate timeline showing tracker evolution over years."""
    print("Generating evolution timeline chart...")

    # Sort by year
    timeline_data = sorted(TRACKERS.items(), key=lambda x: x[1]["year"])
    years = [data["year"] for _, data in timeline_data]
    scores = [data["overall"] for _, data in timeline_data]
    names = [name for name, _ in timeline_data]
    colors = [COLORS[data["type"]] for _, data in timeline_data]

    fig, ax = plt.subplots(figsize=(12, 7))

    # Plot line
    ax.plot(years, scores, 'o-', linewidth=2, markersize=10, color='gray', alpha=0.5)

    # Plot points with colors
    for i, (year, score, name, color) in enumerate(zip(years, scores, names, colors)):
        ax.scatter(year, score, s=300, c=color, edgecolors='black',
                  linewidth=2, zorder=10, alpha=0.8)

        # Add labels
        offset = 3 if i % 2 == 0 else -3
        va = 'bottom' if i % 2 == 0 else 'top'
        ax.annotate(f'{name}\n({score:.1f})', (year, score),
                   xytext=(0, offset), textcoords='offset points',
                   fontsize=9, fontweight='bold', ha='center', va=va,
                   bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                            edgecolor=color, linewidth=2, alpha=0.9))

    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Overall Score', fontsize=12, fontweight='bold')
    ax.set_title('Multi-Object Tracker Evolution (2016-2023)', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(sorted(set(years)))
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim(20, 50)

    # Legend
    motion_patch = mpatches.Patch(color=COLORS["motion_only"], label='Motion-Only')
    reid_patch = mpatches.Patch(color=COLORS["motion_reid"], label='Motion+ReID')
    ax.legend(handles=[motion_patch, reid_patch], loc='upper left', framealpha=0.9)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'evolution_timeline.png', bbox_inches='tight')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'evolution_timeline.png'}")


def generate_category_radar():
    """Generate radar chart comparing motion-only vs motion+reid averages."""
    print("Generating category radar chart...")

    # Calculate averages for each type
    motion_only = [d for d in TRACKERS.values() if d["type"] == "motion_only"]
    motion_reid = [d for d in TRACKERS.values() if d["type"] == "motion_reid"]

    categories = ['Speed\n(FPS)', 'Identity\nConsistency', 'Stability',
                  'Survival\nRate', 'Real-time\nScore']

    # Normalize all metrics to 0-100 scale
    def normalize_fps(fps):
        return (fps / 30) * 100

    def normalize_identity(frag_rate):
        return (1 - frag_rate) * 100

    def normalize_stability(stab):
        return stab * 100

    def normalize_survival(surv):
        return surv * 100

    def calculate_realtime(fps):
        return 100 if fps >= 30 else (fps / 30) * 100

    motion_only_scores = [
        np.mean([normalize_fps(d["fps"]) for d in motion_only]),
        np.mean([normalize_identity(d["fragmentation_rate"]) for d in motion_only]),
        np.mean([normalize_stability(d["stability"]) for d in motion_only]),
        np.mean([normalize_survival(d["survival_rate"]) for d in motion_only]),
        np.mean([calculate_realtime(d["fps"]) for d in motion_only])
    ]

    motion_reid_scores = [
        np.mean([normalize_fps(d["fps"]) for d in motion_reid]),
        np.mean([normalize_identity(d["fragmentation_rate"]) for d in motion_reid]),
        np.mean([normalize_stability(d["stability"]) for d in motion_reid]),
        np.mean([normalize_survival(d["survival_rate"]) for d in motion_reid]),
        np.mean([calculate_realtime(d["fps"]) for d in motion_reid])
    ]

    # Radar chart setup
    N = len(categories)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    motion_only_scores += motion_only_scores[:1]
    motion_reid_scores += motion_reid_scores[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

    # Plot data
    ax.plot(angles, motion_only_scores, 'o-', linewidth=2,
           label='Motion-Only', color=COLORS["motion_only"])
    ax.fill(angles, motion_only_scores, alpha=0.25, color=COLORS["motion_only"])

    ax.plot(angles, motion_reid_scores, 'o-', linewidth=2,
           label='Motion+ReID', color=COLORS["motion_reid"])
    ax.fill(angles, motion_reid_scores, alpha=0.25, color=COLORS["motion_reid"])

    # Fix axis to go in the right order and start at 12 o'clock
    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)

    # Set category labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11, fontweight='bold')

    # Set y-axis
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(['25', '50', '75', '100'], fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.5)

    ax.set_title('Category Performance Comparison\n(Normalized to 0-100 scale)',
                fontsize=14, fontweight='bold', pad=30)

    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), framealpha=0.9, fontsize=11)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'category_radar.png', bbox_inches='tight')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'category_radar.png'}")


def generate_metrics_heatmap():
    """Generate heatmap of key metrics across all trackers."""
    print("Generating metrics heatmap...")

    # Define metrics to visualize
    metric_names = ['Speed\n(FPS)', 'Identity\nConsistency', 'Stability',
                   'Survival\nRate', 'Fragmentation\n(lower better)']

    # Prepare data matrix
    tracker_names = list(TRACKERS.keys())
    data = []

    for name in tracker_names:
        d = TRACKERS[name]
        row = [
            d["fps"],
            (1 - d["fragmentation_rate"]) * 100,
            d["stability"] * 100,
            d["survival_rate"] * 100,
            d["fragmentation_rate"] * 100
        ]
        data.append(row)

    data = np.array(data)

    # Normalize each column to 0-1 (reverse fragmentation)
    normalized_data = np.zeros_like(data)
    for i in range(data.shape[1]):
        col = data[:, i]
        if i == 4:  # Fragmentation - lower is better
            normalized_data[:, i] = 1 - (col - col.min()) / (col.max() - col.min())
        else:
            normalized_data[:, i] = (col - col.min()) / (col.max() - col.min())

    fig, ax = plt.subplots(figsize=(10, 8))

    # Create heatmap
    im = ax.imshow(normalized_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

    # Set ticks
    ax.set_xticks(np.arange(len(metric_names)))
    ax.set_yticks(np.arange(len(tracker_names)))
    ax.set_xticklabels(metric_names, fontsize=10, fontweight='bold')
    ax.set_yticklabels(tracker_names, fontsize=10, fontweight='bold')

    # Rotate the tick labels for better readability
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Normalized Score (0=worst, 1=best)', rotation=270,
                   labelpad=20, fontsize=11, fontweight='bold')

    # Add text annotations with actual values
    for i in range(len(tracker_names)):
        for j in range(len(metric_names)):
            text = ax.text(j, i, f'{data[i, j]:.1f}',
                          ha="center", va="center", color="black", fontsize=9,
                          fontweight='bold',
                          bbox=dict(boxstyle='round,pad=0.3',
                                   facecolor='white', alpha=0.6))

    ax.set_title('Tracker Performance Metrics Heatmap\n(Normalized scores with actual values)',
                fontsize=14, fontweight='bold', pad=20)

    # Add grid
    ax.set_xticks(np.arange(len(metric_names)) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(tracker_names)) - 0.5, minor=True)
    ax.grid(which="minor", color="black", linestyle='-', linewidth=1.5)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'metrics_heatmap.png', bbox_inches='tight')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'metrics_heatmap.png'}")


def main():
    """Generate all charts."""
    print("\n" + "="*60)
    print("Generating Tracker Comparison Charts")
    print("="*60 + "\n")

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate all charts
    generate_overall_rankings()
    generate_speed_vs_identity()
    generate_evolution_timeline()
    generate_category_radar()
    generate_metrics_heatmap()

    print("\n" + "="*60)
    print("All charts generated successfully!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("="*60 + "\n")

    # List generated files
    print("Generated files:")
    for chart_file in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"  - {chart_file.name}")
    print()


if __name__ == "__main__":
    main()
