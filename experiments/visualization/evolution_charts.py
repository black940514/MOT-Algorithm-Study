#!/usr/bin/env python3
"""
Visualization for Object Tracking Algorithm Evolution Comparison.

Generates:
1. Evolution timeline chart (performance over years)
2. Multi-metric comparison bar charts
3. Speed vs Accuracy trade-off scatter plot
4. Summary radar chart

Usage:
    python experiments/visualization/evolution_charts.py \
        --results experiments/results/evolution/evolution_comparison_2.json \
        --output experiments/results/evolution/charts/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Set style
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10


# Color palette by tracker type
TYPE_COLORS = {
    "motion_only": "#3498db",      # Blue
    "motion_reid": "#e74c3c",      # Red
    "joint_det_reid": "#2ecc71",   # Green
}

# Individual tracker colors
TRACKER_COLORS = {
    "sort": "#95a5a6",         # Gray
    "bytetrack": "#3498db",    # Blue
    "ocsort": "#9b59b6",       # Purple
    "strongsort": "#e74c3c",   # Red
    "fairmot": "#2ecc71",      # Green
    "deepocsort": "#e67e22",   # Orange
    "botsort": "#1abc9c",      # Teal
    "hybridsort": "#f39c12",   # Yellow
}


def load_results(results_path: Path) -> dict:
    """Load comparison results from JSON."""
    with open(results_path) as f:
        return json.load(f)


def create_evolution_chart(
    results: dict,
    output_path: Path,
    metric: str = "continuity",
) -> Path:
    """
    Create evolution timeline chart showing metric improvement over years.

    Args:
        results: Comparison results dictionary
        output_path: Output image path
        metric: Metric to visualize ('continuity', 'id_switches', 'fps')

    Returns:
        Path to saved chart
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Extract data sorted by year
    data = []
    for name, r in results.items():
        year = r["tracker_info"]["year"]
        tracker_type = r["tracker_info"]["type"]

        if metric == "continuity":
            value = r["track_quality"]["continuity"]
            ylabel = "Track Continuity (higher is better)"
        elif metric == "id_switches":
            value = r["id_metrics"]["id_switches_estimate"]
            ylabel = "ID Switches (lower is better)"
        elif metric == "fps":
            value = r["performance"]["avg_fps"]
            ylabel = "FPS (higher is better)"
        else:
            value = r["track_quality"][metric]
            ylabel = metric

        data.append({
            "name": name,
            "year": year,
            "value": value,
            "type": tracker_type,
        })

    data.sort(key=lambda x: x["year"])

    # Plot
    years = [d["year"] for d in data]
    values = [d["value"] for d in data]
    names = [d["name"] for d in data]
    colors = [TYPE_COLORS.get(d["type"], "#7f8c8d") for d in data]

    bars = ax.bar(range(len(data)), values, color=colors, edgecolor="white", linewidth=1.5)

    # Add value labels
    for i, (bar, val, name) in enumerate(zip(bars, values, names)):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.02 * max(values),
            f"{val:.2f}" if isinstance(val, float) and val < 100 else f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # X-axis labels
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels([f"{d['name']}\n({d['year']})" for d in data], rotation=0)

    ax.set_ylabel(ylabel)
    ax.set_title(f"Object Tracking Algorithm Evolution: {metric.replace('_', ' ').title()}")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=TYPE_COLORS["motion_only"], label="Motion Only"),
        Patch(facecolor=TYPE_COLORS["motion_reid"], label="Motion + ReID"),
        Patch(facecolor=TYPE_COLORS["joint_det_reid"], label="Joint Det+ReID"),
    ]
    ax.legend(handles=legend_elements, loc="upper left")

    # Add trend line
    z = np.polyfit(range(len(values)), values, 1)
    p = np.poly1d(z)
    ax.plot(range(len(values)), p(range(len(values))), "k--", alpha=0.5, linewidth=2, label="Trend")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def create_performance_comparison(
    results: dict,
    output_path: Path,
) -> Path:
    """
    Create multi-metric comparison bar chart.

    Args:
        results: Comparison results dictionary
        output_path: Output image path

    Returns:
        Path to saved chart
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Object Tracking Algorithm Performance Comparison", fontsize=14, fontweight="bold")

    trackers = list(results.keys())
    colors = [TRACKER_COLORS.get(t, "#7f8c8d") for t in trackers]

    # 1. ID Switches (lower is better)
    ax1 = axes[0, 0]
    values = [results[t]["id_metrics"]["id_switches_estimate"] for t in trackers]
    bars = ax1.bar(trackers, values, color=colors)
    ax1.set_title("ID Switches (Lower is Better)")
    ax1.set_ylabel("Count")
    ax1.tick_params(axis="x", rotation=45)
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(val),
                 ha="center", va="bottom", fontsize=8)

    # 2. Track Continuity (higher is better)
    ax2 = axes[0, 1]
    values = [results[t]["track_quality"]["continuity"] for t in trackers]
    bars = ax2.bar(trackers, values, color=colors)
    ax2.set_title("Track Continuity (Higher is Better)")
    ax2.set_ylabel("Score (0-1)")
    ax2.tick_params(axis="x", rotation=45)
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}",
                 ha="center", va="bottom", fontsize=8)

    # 3. FPS (higher is better)
    ax3 = axes[0, 2]
    values = [results[t]["performance"]["avg_fps"] for t in trackers]
    bars = ax3.bar(trackers, values, color=colors)
    ax3.axhline(y=30, color="green", linestyle="--", label="Real-time (30 FPS)")
    ax3.set_title("Processing Speed (Higher is Better)")
    ax3.set_ylabel("FPS")
    ax3.tick_params(axis="x", rotation=45)
    ax3.legend()
    for bar, val in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.1f}",
                 ha="center", va="bottom", fontsize=8)

    # 4. P95 Latency (lower is better)
    ax4 = axes[1, 0]
    values = [results[t]["performance"]["latency_p95_ms"] for t in trackers]
    bars = ax4.bar(trackers, values, color=colors)
    ax4.set_title("P95 Latency (Lower is Better)")
    ax4.set_ylabel("Milliseconds")
    ax4.tick_params(axis="x", rotation=45)
    for bar, val in zip(bars, values):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.1f}",
                 ha="center", va="bottom", fontsize=8)

    # 5. Coverage Rate
    ax5 = axes[1, 1]
    values = [results[t]["track_quality"]["coverage_rate"] for t in trackers]
    bars = ax5.bar(trackers, values, color=colors)
    ax5.axhline(y=5, color="green", linestyle="--", label="Expected (5)")
    ax5.set_title("Coverage Rate (Match Expected)")
    ax5.set_ylabel("Avg Detections/Frame")
    ax5.tick_params(axis="x", rotation=45)
    ax5.legend()
    for bar, val in zip(bars, values):
        ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.2f}",
                 ha="center", va="bottom", fontsize=8)

    # 6. Survival Rate (higher is better)
    ax6 = axes[1, 2]
    values = [results[t]["track_quality"]["survival_rate_30f"] for t in trackers]
    bars = ax6.bar(trackers, values, color=colors)
    ax6.set_title("Track Survival Rate >30f (Higher is Better)")
    ax6.set_ylabel("Rate (0-1)")
    ax6.tick_params(axis="x", rotation=45)
    for bar, val in zip(bars, values):
        ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}",
                 ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def create_speed_accuracy_tradeoff(
    results: dict,
    output_path: Path,
) -> Path:
    """
    Create speed vs accuracy trade-off scatter plot.

    Args:
        results: Comparison results dictionary
        output_path: Output image path

    Returns:
        Path to saved chart
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    for name, r in results.items():
        fps = r["performance"]["avg_fps"]
        continuity = r["track_quality"]["continuity"]
        tracker_type = r["tracker_info"]["type"]
        year = r["tracker_info"]["year"]

        color = TYPE_COLORS.get(tracker_type, "#7f8c8d")
        size = 100 + (year - 2016) * 30  # Larger for newer

        ax.scatter(fps, continuity, c=color, s=size, alpha=0.7, edgecolors="white", linewidth=2)
        ax.annotate(
            f"{name}\n({year})",
            (fps, continuity),
            textcoords="offset points",
            xytext=(10, 5),
            fontsize=9,
            ha="left",
        )

    ax.set_xlabel("FPS (Speed) - Higher is Better")
    ax.set_ylabel("Track Continuity (Accuracy) - Higher is Better")
    ax.set_title("Speed vs Accuracy Trade-off\n(Bubble size = Year, Color = Type)")

    # Add quadrant lines
    fps_values = [r["performance"]["avg_fps"] for r in results.values()]
    cont_values = [r["track_quality"]["continuity"] for r in results.values()]
    ax.axvline(x=np.median(fps_values), color="gray", linestyle="--", alpha=0.5)
    ax.axhline(y=np.median(cont_values), color="gray", linestyle="--", alpha=0.5)

    # Add quadrant labels
    ax.text(0.95, 0.95, "Fast & Accurate", transform=ax.transAxes, ha="right", va="top",
            fontsize=10, color="green", alpha=0.7)
    ax.text(0.05, 0.95, "Slow & Accurate", transform=ax.transAxes, ha="left", va="top",
            fontsize=10, color="orange", alpha=0.7)
    ax.text(0.05, 0.05, "Slow & Inaccurate", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10, color="red", alpha=0.7)
    ax.text(0.95, 0.05, "Fast & Inaccurate", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, color="gray", alpha=0.7)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=TYPE_COLORS["motion_only"], label="Motion Only"),
        Patch(facecolor=TYPE_COLORS["motion_reid"], label="Motion + ReID"),
        Patch(facecolor=TYPE_COLORS["joint_det_reid"], label="Joint Det+ReID"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def create_evolution_trend(
    results: dict,
    output_path: Path,
) -> Path:
    """
    Create multi-line evolution trend chart.

    Args:
        results: Comparison results dictionary
        output_path: Output image path

    Returns:
        Path to saved chart
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Sort by year
    sorted_data = sorted(
        [(name, r) for name, r in results.items()],
        key=lambda x: x[1]["tracker_info"]["year"],
    )

    names = [d[0] for d in sorted_data]
    years = [d[1]["tracker_info"]["year"] for d in sorted_data]
    continuity = [d[1]["track_quality"]["continuity"] for d in sorted_data]
    fps = [d[1]["performance"]["avg_fps"] for d in sorted_data]
    colors = [TYPE_COLORS.get(d[1]["tracker_info"]["type"], "#7f8c8d") for d in sorted_data]

    # Left: Continuity trend
    ax1 = axes[0]
    ax1.plot(range(len(names)), continuity, "o-", color="#2c3e50", linewidth=2, markersize=10)
    for i, (name, cont, color) in enumerate(zip(names, continuity, colors)):
        ax1.scatter(i, cont, c=color, s=150, zorder=5, edgecolors="white", linewidth=2)
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels([f"{n}\n({y})" for n, y in zip(names, years)], rotation=0)
    ax1.set_ylabel("Track Continuity")
    ax1.set_title("Tracking Accuracy Evolution")

    # Right: FPS trend
    ax2 = axes[1]
    ax2.plot(range(len(names)), fps, "o-", color="#2c3e50", linewidth=2, markersize=10)
    for i, (name, f, color) in enumerate(zip(names, fps, colors)):
        ax2.scatter(i, f, c=color, s=150, zorder=5, edgecolors="white", linewidth=2)
    ax2.axhline(y=30, color="green", linestyle="--", alpha=0.7, label="Real-time (30 FPS)")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels([f"{n}\n({y})" for n, y in zip(names, years)], rotation=0)
    ax2.set_ylabel("FPS")
    ax2.set_title("Processing Speed Evolution")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


def generate_all_charts(
    results_path: Path,
    output_dir: Path,
) -> list[Path]:
    """
    Generate all visualization charts.

    Args:
        results_path: Path to results JSON
        output_dir: Output directory for charts

    Returns:
        List of generated chart paths
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    results = load_results(results_path)
    generated = []

    # 1. Evolution chart (continuity)
    path = create_evolution_chart(
        results,
        output_dir / "evolution_continuity.png",
        metric="continuity",
    )
    generated.append(path)
    print(f"  Generated: {path}")

    # 2. Evolution chart (ID switches)
    path = create_evolution_chart(
        results,
        output_dir / "evolution_id_switches.png",
        metric="id_switches",
    )
    generated.append(path)
    print(f"  Generated: {path}")

    # 3. Performance comparison
    path = create_performance_comparison(
        results,
        output_dir / "performance_comparison.png",
    )
    generated.append(path)
    print(f"  Generated: {path}")

    # 4. Speed vs accuracy trade-off
    path = create_speed_accuracy_tradeoff(
        results,
        output_dir / "speed_accuracy_tradeoff.png",
    )
    generated.append(path)
    print(f"  Generated: {path}")

    # 5. Evolution trend
    path = create_evolution_trend(
        results,
        output_dir / "evolution_trend.png",
    )
    generated.append(path)
    print(f"  Generated: {path}")

    return generated


def main():
    parser = argparse.ArgumentParser(description="Generate visualization charts")
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Path to comparison results JSON",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="experiments/results/evolution/charts",
        help="Output directory for charts",
    )

    args = parser.parse_args()

    results_path = Path(args.results)
    output_dir = Path(args.output)

    if not results_path.exists():
        print(f"Results file not found: {results_path}")
        return

    print(f"Generating charts from: {results_path}")
    print(f"Output directory: {output_dir}")

    charts = generate_all_charts(results_path, output_dir)

    print(f"\n Generated {len(charts)} charts")


if __name__ == "__main__":
    main()
