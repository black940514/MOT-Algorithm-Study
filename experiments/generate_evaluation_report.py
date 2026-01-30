#!/usr/bin/env python3
"""
Generate comprehensive MOT evaluation report from evolution comparison results.
"""

import json
import glob
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any
import statistics


def load_all_results() -> List[Dict[str, Any]]:
    """Load all evolution comparison JSON files."""
    results_dir = Path(__file__).parent / "results" / "evolution"
    json_files = list(results_dir.glob("*/evolution_comparison_*.json"))

    all_data = []
    for json_file in json_files:
        with open(json_file, 'r') as f:
            data = json.load(f)
            # Add metadata about source
            for tracker_name, tracker_data in data.items():
                tracker_data['source_file'] = str(json_file.relative_to(results_dir.parent))
                all_data.append({
                    'tracker': tracker_name,
                    'data': tracker_data
                })

    return all_data


def aggregate_by_tracker(all_data: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Aggregate metrics by tracker name."""
    tracker_aggregates = defaultdict(lambda: {
        'runs': [],
        'id_metrics': defaultdict(list),
        'track_quality': defaultdict(list),
        'performance': defaultdict(list),
        'tracker_info': None
    })

    for entry in all_data:
        tracker_name = entry['tracker']
        data = entry['data']

        # Skip invalid data (like fairmot with 0 tracks)
        if data['id_metrics']['unique_ids'] == 0:
            continue

        agg = tracker_aggregates[tracker_name]
        agg['runs'].append(data)

        # Store tracker info
        if agg['tracker_info'] is None:
            agg['tracker_info'] = data.get('tracker_info', {})

        # Aggregate metrics
        for metric, value in data['id_metrics'].items():
            agg['id_metrics'][metric].append(value)

        for metric, value in data['track_quality'].items():
            agg['track_quality'][metric].append(value)

        for metric, value in data['performance'].items():
            agg['performance'][metric].append(value)

    return dict(tracker_aggregates)


def compute_statistics(values: List[float]) -> Dict[str, float]:
    """Compute basic statistics for a list of values."""
    if not values:
        return {'mean': 0, 'median': 0, 'min': 0, 'max': 0, 'std': 0}

    return {
        'mean': statistics.mean(values),
        'median': statistics.median(values),
        'min': min(values),
        'max': max(values),
        'std': statistics.stdev(values) if len(values) > 1 else 0
    }


def compute_derived_metrics(agg_data: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Compute derived MOT-style metrics."""
    derived = {}

    for tracker_name, data in agg_data.items():
        # Compute statistics for each metric
        stats = {
            'id_metrics': {},
            'track_quality': {},
            'performance': {}
        }

        for category in ['id_metrics', 'track_quality', 'performance']:
            for metric, values in data[category].items():
                stats[category][metric] = compute_statistics(values)

        # Compute derived metrics
        unique_ids = stats['id_metrics']['unique_ids']['mean']
        id_switches = stats['id_metrics']['id_switches_estimate']['mean']
        avg_track_length = stats['track_quality']['avg_length_frames']['mean']
        max_track_length = stats['track_quality']['max_length_frames']['mean']
        fps = stats['performance']['avg_fps']['mean']
        survival_rate = stats['track_quality']['survival_rate_30f']['mean']

        # Fragmentation Rate = ID switches / unique IDs
        fragmentation_rate = id_switches / unique_ids if unique_ids > 0 else 0

        # Tracking Stability Score = avg_track_length / max_track_length
        stability_score = avg_track_length / max_track_length if max_track_length > 0 else 0

        # Real-time Score = min(fps/30, 1.0) * 100
        realtime_score = min(fps / 30.0, 1.0) * 100

        # Overall Score: weighted combination
        # Identity consistency (40%): 1 - fragmentation_rate
        # Stability (30%): stability_score
        # Speed (30%): realtime_score / 100
        identity_score = (1 - fragmentation_rate) * 100
        overall_score = (
            0.40 * identity_score +
            0.30 * (stability_score * 100) +
            0.30 * realtime_score
        )

        derived[tracker_name] = {
            'tracker_info': data['tracker_info'],
            'statistics': stats,
            'derived_metrics': {
                'fragmentation_rate': fragmentation_rate,
                'stability_score': stability_score,
                'realtime_score': realtime_score,
                'identity_score': identity_score,
                'overall_score': overall_score
            },
            'num_runs': len(data['runs'])
        }

    return derived


def compute_rankings(derived_metrics: Dict[str, Dict[str, Any]]) -> Dict[str, List[tuple]]:
    """Compute rankings for different metrics."""
    rankings = {}

    # Best ID Consistency (lowest fragmentation_rate)
    rankings['id_consistency'] = sorted(
        derived_metrics.items(),
        key=lambda x: x[1]['derived_metrics']['fragmentation_rate']
    )

    # Best Stability (highest stability_score)
    rankings['stability'] = sorted(
        derived_metrics.items(),
        key=lambda x: x[1]['derived_metrics']['stability_score'],
        reverse=True
    )

    # Best Speed (highest FPS)
    rankings['speed'] = sorted(
        derived_metrics.items(),
        key=lambda x: x[1]['statistics']['performance']['avg_fps']['mean'],
        reverse=True
    )

    # Best Overall (highest overall_score)
    rankings['overall'] = sorted(
        derived_metrics.items(),
        key=lambda x: x[1]['derived_metrics']['overall_score'],
        reverse=True
    )

    return rankings


def generate_category_analysis(derived_metrics: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze trackers by category (motion_only vs motion_reid)."""
    categories = defaultdict(list)

    for tracker_name, data in derived_metrics.items():
        tracker_type = data['tracker_info'].get('type', 'unknown')
        categories[tracker_type].append((tracker_name, data))

    analysis = {}
    for category, trackers in categories.items():
        if not trackers:
            continue

        # Average metrics for category
        avg_fragmentation = statistics.mean([t[1]['derived_metrics']['fragmentation_rate'] for t in trackers])
        avg_stability = statistics.mean([t[1]['derived_metrics']['stability_score'] for t in trackers])
        avg_fps = statistics.mean([t[1]['statistics']['performance']['avg_fps']['mean'] for t in trackers])
        avg_overall = statistics.mean([t[1]['derived_metrics']['overall_score'] for t in trackers])

        analysis[category] = {
            'count': len(trackers),
            'trackers': [t[0] for t in trackers],
            'average_metrics': {
                'fragmentation_rate': avg_fragmentation,
                'stability_score': avg_stability,
                'fps': avg_fps,
                'overall_score': avg_overall
            },
            'best_tracker': max(trackers, key=lambda x: x[1]['derived_metrics']['overall_score'])[0]
        }

    return dict(analysis)


def generate_executive_summary(derived_metrics: Dict[str, Dict[str, Any]],
                               rankings: Dict[str, List[tuple]],
                               category_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Generate executive summary with key findings."""

    # Best performers
    best_overall = rankings['overall'][0]
    best_id = rankings['id_consistency'][0]
    best_stability = rankings['stability'][0]
    best_speed = rankings['speed'][0]

    # Key findings
    findings = [
        f"{best_overall[0].upper()} achieves the highest overall score ({best_overall[1]['derived_metrics']['overall_score']:.2f}/100)",
        f"{best_id[0].upper()} has the best ID consistency with fragmentation rate of {best_id[1]['derived_metrics']['fragmentation_rate']:.3f}",
        f"{best_stability[0].upper()} provides the most stable tracks with stability score of {best_stability[1]['derived_metrics']['stability_score']:.3f}",
        f"{best_speed[0].upper()} is the fastest at {best_speed[1]['statistics']['performance']['avg_fps']['mean']:.2f} FPS"
    ]

    # Trade-off analysis
    motion_only = category_analysis.get('motion_only', {})
    motion_reid = category_analysis.get('motion_reid', {})

    tradeoffs = []
    if motion_only and motion_reid:
        tradeoffs.append(
            f"Motion-only trackers ({', '.join(motion_only['trackers'])}) are {motion_only['average_metrics']['fps']:.1f} FPS vs "
            f"ReID trackers at {motion_reid['average_metrics']['fps']:.1f} FPS"
        )
        tradeoffs.append(
            f"ReID trackers achieve {(1-motion_reid['average_metrics']['fragmentation_rate'])*100:.1f}% identity preservation vs "
            f"{(1-motion_only['average_metrics']['fragmentation_rate'])*100:.1f}% for motion-only"
        )

    # Recommendations
    recommendations = {
        'real_time_applications': {
            'recommended': best_speed[0],
            'reason': f"Highest FPS ({best_speed[1]['statistics']['performance']['avg_fps']['mean']:.2f}) with acceptable tracking quality"
        },
        'identity_critical_applications': {
            'recommended': best_id[0],
            'reason': f"Best ID consistency (fragmentation rate: {best_id[1]['derived_metrics']['fragmentation_rate']:.3f})"
        },
        'balanced_applications': {
            'recommended': best_overall[0],
            'reason': f"Best overall score ({best_overall[1]['derived_metrics']['overall_score']:.2f}/100) balancing speed, accuracy, and stability"
        },
        'long_term_tracking': {
            'recommended': best_stability[0],
            'reason': f"Highest stability score ({best_stability[1]['derived_metrics']['stability_score']:.3f})"
        }
    }

    return {
        'key_findings': findings,
        'tradeoff_analysis': tradeoffs,
        'recommendations': recommendations
    }


def main():
    """Generate comprehensive evaluation report."""
    print("Loading experiment results...")
    all_data = load_all_results()
    print(f"Loaded {len(all_data)} experiment runs")

    print("Aggregating by tracker...")
    aggregated = aggregate_by_tracker(all_data)
    print(f"Found {len(aggregated)} unique trackers")

    print("Computing derived metrics...")
    derived_metrics = compute_derived_metrics(aggregated)

    print("Computing rankings...")
    rankings = compute_rankings(derived_metrics)

    print("Analyzing by category...")
    category_analysis = generate_category_analysis(derived_metrics)

    print("Generating executive summary...")
    executive_summary = generate_executive_summary(derived_metrics, rankings, category_analysis)

    # Build final report
    report = {
        'metadata': {
            'total_runs': len(all_data),
            'unique_trackers': len(aggregated),
            'generated_at': None  # Will be set when saved
        },
        'tracker_metrics': derived_metrics,
        'rankings': {
            'id_consistency': [(name, data['derived_metrics']) for name, data in rankings['id_consistency']],
            'stability': [(name, data['derived_metrics']) for name, data in rankings['stability']],
            'speed': [(name, {**data['statistics']['performance']['avg_fps'], 'overall_score': data['derived_metrics']['overall_score']})
                     for name, data in rankings['speed']],
            'overall': [(name, data['derived_metrics']) for name, data in rankings['overall']]
        },
        'category_analysis': category_analysis,
        'executive_summary': executive_summary
    }

    # Save JSON report
    output_path = Path(__file__).parent / "results" / "standard_metrics_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    from datetime import datetime
    report['metadata']['generated_at'] = datetime.now().isoformat()

    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\nJSON report saved to: {output_path}")

    # Generate markdown summary
    generate_markdown_summary(report, rankings, derived_metrics)

    print("\nReport generation complete!")


def generate_markdown_summary(report: Dict[str, Any], rankings: Dict[str, List[tuple]],
                              derived_metrics: Dict[str, Dict[str, Any]]):
    """Generate human-readable markdown summary."""
    md_path = Path(__file__).parent / "results" / "EVALUATION_SUMMARY.md"

    with open(md_path, 'w') as f:
        f.write("# Multi-Object Tracking Evaluation Summary\n\n")
        f.write(f"**Generated:** {report['metadata']['generated_at']}\n\n")
        f.write(f"**Total Experiments:** {report['metadata']['total_runs']}\n\n")
        f.write(f"**Trackers Evaluated:** {report['metadata']['unique_trackers']}\n\n")

        f.write("---\n\n")

        # Executive Summary
        f.write("## Executive Summary\n\n")
        f.write("### Key Findings\n\n")
        for finding in report['executive_summary']['key_findings']:
            f.write(f"- {finding}\n")
        f.write("\n")

        if report['executive_summary']['tradeoff_analysis']:
            f.write("### Trade-off Analysis\n\n")
            for tradeoff in report['executive_summary']['tradeoff_analysis']:
                f.write(f"- {tradeoff}\n")
            f.write("\n")

        f.write("### Recommendations by Use Case\n\n")
        for use_case, rec in report['executive_summary']['recommendations'].items():
            use_case_title = use_case.replace('_', ' ').title()
            f.write(f"**{use_case_title}:** {rec['recommended'].upper()}\n")
            f.write(f"- {rec['reason']}\n\n")

        f.write("---\n\n")

        # Rankings
        f.write("## Rankings\n\n")

        f.write("### Overall Performance\n\n")
        f.write("| Rank | Tracker | Overall Score | Identity Score | Stability Score | Realtime Score |\n")
        f.write("|------|---------|--------------|----------------|-----------------|----------------|\n")
        for i, (name, data) in enumerate(rankings['overall'][:10], 1):
            dm = data['derived_metrics']
            f.write(f"| {i} | **{name.upper()}** | {dm['overall_score']:.2f} | "
                   f"{dm['identity_score']:.2f} | {dm['stability_score']:.3f} | {dm['realtime_score']:.2f} |\n")
        f.write("\n")

        f.write("### ID Consistency (Lower Fragmentation = Better)\n\n")
        f.write("| Rank | Tracker | Fragmentation Rate | Avg Unique IDs | Avg ID Switches |\n")
        f.write("|------|---------|-------------------|----------------|------------------|\n")
        for i, (name, data) in enumerate(rankings['id_consistency'][:10], 1):
            stats = data['statistics']
            dm = data['derived_metrics']
            f.write(f"| {i} | **{name.upper()}** | {dm['fragmentation_rate']:.3f} | "
                   f"{stats['id_metrics']['unique_ids']['mean']:.1f} | "
                   f"{stats['id_metrics']['id_switches_estimate']['mean']:.1f} |\n")
        f.write("\n")

        f.write("### Tracking Stability\n\n")
        f.write("| Rank | Tracker | Stability Score | Avg Track Length | Survival Rate (30f) |\n")
        f.write("|------|---------|----------------|------------------|---------------------|\n")
        for i, (name, data) in enumerate(rankings['stability'][:10], 1):
            stats = data['statistics']
            dm = data['derived_metrics']
            f.write(f"| {i} | **{name.upper()}** | {dm['stability_score']:.3f} | "
                   f"{stats['track_quality']['avg_length_frames']['mean']:.1f} | "
                   f"{stats['track_quality']['survival_rate_30f']['mean']:.3f} |\n")
        f.write("\n")

        f.write("### Speed Performance\n\n")
        f.write("| Rank | Tracker | FPS | Realtime Score | Latency (p50) |\n")
        f.write("|------|---------|-----|----------------|---------------|\n")
        for i, (name, data) in enumerate(rankings['speed'][:10], 1):
            stats = data['statistics']
            dm = data['derived_metrics']
            fps = stats['performance']['avg_fps']['mean']
            lat = stats['performance']['latency_p50_ms']['mean']
            f.write(f"| {i} | **{name.upper()}** | {fps:.2f} | "
                   f"{dm['realtime_score']:.2f}% | {lat:.2f} ms |\n")
        f.write("\n")

        f.write("---\n\n")

        # Category Analysis
        f.write("## Category Analysis\n\n")
        for category, analysis in report['category_analysis'].items():
            category_title = category.replace('_', ' ').title()
            f.write(f"### {category_title}\n\n")
            f.write(f"**Trackers:** {', '.join([t.upper() for t in analysis['trackers']])}\n\n")
            f.write(f"**Best Performer:** {analysis['best_tracker'].upper()}\n\n")
            f.write("**Average Metrics:**\n")
            f.write(f"- Fragmentation Rate: {analysis['average_metrics']['fragmentation_rate']:.3f}\n")
            f.write(f"- Stability Score: {analysis['average_metrics']['stability_score']:.3f}\n")
            f.write(f"- FPS: {analysis['average_metrics']['fps']:.2f}\n")
            f.write(f"- Overall Score: {analysis['average_metrics']['overall_score']:.2f}\n\n")

        f.write("---\n\n")

        # Detailed Metrics
        f.write("## Detailed Metrics by Tracker\n\n")
        for name in sorted(derived_metrics.keys()):
            data = derived_metrics[name]
            info = data['tracker_info']
            stats = data['statistics']
            dm = data['derived_metrics']

            f.write(f"### {name.upper()}\n\n")
            f.write(f"**Type:** {info.get('type', 'unknown')} | **Year:** {info.get('year', 'N/A')} | "
                   f"**Runs:** {data['num_runs']}\n\n")

            f.write("#### Derived Metrics\n")
            f.write(f"- Overall Score: **{dm['overall_score']:.2f}/100**\n")
            f.write(f"- Identity Score: {dm['identity_score']:.2f}/100 (fragmentation: {dm['fragmentation_rate']:.3f})\n")
            f.write(f"- Stability Score: {dm['stability_score']:.3f}\n")
            f.write(f"- Realtime Score: {dm['realtime_score']:.2f}% (@ 30 FPS baseline)\n\n")

            f.write("#### ID Metrics (Mean ± Std)\n")
            f.write(f"- Unique IDs: {stats['id_metrics']['unique_ids']['mean']:.1f} ± "
                   f"{stats['id_metrics']['unique_ids']['std']:.1f}\n")
            f.write(f"- ID Switches: {stats['id_metrics']['id_switches_estimate']['mean']:.1f} ± "
                   f"{stats['id_metrics']['id_switches_estimate']['std']:.1f}\n\n")

            f.write("#### Track Quality (Mean ± Std)\n")
            f.write(f"- Avg Track Length: {stats['track_quality']['avg_length_frames']['mean']:.1f} ± "
                   f"{stats['track_quality']['avg_length_frames']['std']:.1f} frames\n")
            f.write(f"- Max Track Length: {stats['track_quality']['max_length_frames']['mean']:.1f} ± "
                   f"{stats['track_quality']['max_length_frames']['std']:.1f} frames\n")
            f.write(f"- Survival Rate (30f): {stats['track_quality']['survival_rate_30f']['mean']:.3f} ± "
                   f"{stats['track_quality']['survival_rate_30f']['std']:.3f}\n\n")

            f.write("#### Performance (Mean ± Std)\n")
            f.write(f"- FPS: {stats['performance']['avg_fps']['mean']:.2f} ± "
                   f"{stats['performance']['avg_fps']['std']:.2f}\n")
            f.write(f"- Latency (p50): {stats['performance']['latency_p50_ms']['mean']:.2f} ± "
                   f"{stats['performance']['latency_p50_ms']['std']:.2f} ms\n")
            f.write(f"- Latency (p95): {stats['performance']['latency_p95_ms']['mean']:.2f} ± "
                   f"{stats['performance']['latency_p95_ms']['std']:.2f} ms\n\n")

        f.write("---\n\n")

        # Methodology
        f.write("## Methodology\n\n")
        f.write("### Derived Metrics\n\n")
        f.write("**Fragmentation Rate** = ID Switches / Unique IDs\n")
        f.write("- Lower is better (0 = no fragmentation, 1 = complete fragmentation)\n\n")

        f.write("**Stability Score** = Avg Track Length / Max Track Length\n")
        f.write("- Higher is better (closer to 1 = more uniform track lengths)\n\n")

        f.write("**Realtime Score** = min(FPS / 30, 1.0) × 100\n")
        f.write("- Percentage of 30 FPS real-time capability\n\n")

        f.write("**Identity Score** = (1 - Fragmentation Rate) × 100\n")
        f.write("- Percentage representing identity preservation\n\n")

        f.write("**Overall Score** = 0.40 × Identity Score + 0.30 × Stability Score × 100 + 0.30 × Realtime Score\n")
        f.write("- Weighted combination balancing identity, stability, and speed\n\n")

        f.write("### Statistics\n\n")
        f.write("All metrics report mean, median, min, max, and standard deviation across multiple runs.\n")

    print(f"Markdown summary saved to: {md_path}")


if __name__ == "__main__":
    main()
