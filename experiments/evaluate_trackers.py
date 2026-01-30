"""Evaluate tracker performance using MOT metrics.

This script evaluates tracking performance by:
1. Running tracker on test videos
2. Converting results to MOT format
3. Computing standard MOT metrics (HOTA, MOTA, IDF1)
4. Comparing against ground truth annotations
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from typing import Any

import cv2
import numpy as np

from src.evaluation import MOTEvaluator
from src.tracker import PersonTracker


def extract_tracking_results(video_path: str | Path, tracker: PersonTracker) -> list[dict[str, Any]]:
    """Extract tracking results from video processing.

    Args:
        video_path: Path to input video
        tracker: PersonTracker instance

    Returns:
        List of tracking results in dictionary format
    """
    tracks = []
    frame_id = 0

    print(f"Extracting tracking results from: {video_path}")

    # Process video and collect tracking data
    for frame, result in tracker._track_generator(video_path):
        if result.boxes is None or len(result.boxes) == 0:
            frame_id += 1
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()

        # Get track IDs
        if result.boxes.id is not None:
            track_ids = result.boxes.id.cpu().numpy().astype(int)
        else:
            track_ids = np.arange(len(boxes))

        # Store tracking results
        for box, conf, track_id in zip(boxes, confs, track_ids):
            x1, y1, x2, y2 = box
            # Convert to x, y, w, h format
            x, y, w, h = x1, y1, x2 - x1, y2 - y1

            tracks.append({
                "frame_id": frame_id,
                "track_id": int(track_id),
                "bbox": [float(x), float(y), float(w), float(h)],
                "conf": float(conf),
            })

        frame_id += 1

        # Progress update
        if frame_id % 100 == 0:
            print(f"Processed {frame_id} frames...")

    print(f"Extracted {len(tracks)} tracking detections from {frame_id} frames")
    return tracks


def evaluate_single_video(
    video_path: str | Path,
    gt_path: str | Path | None = None,
    output_dir: str | Path = "output/evaluation",
    tracker_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate tracker on a single video.

    Args:
        video_path: Path to input video
        gt_path: Path to ground truth annotations (MOT format) or None
        output_dir: Directory to save results
        tracker_config: Optional tracker configuration dict

    Returns:
        Dictionary containing evaluation results
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize tracker
    if tracker_config is None:
        tracker_config = {}

    tracker = PersonTracker(**tracker_config)

    # Extract tracking results
    tracks = extract_tracking_results(video_path, tracker)

    # Save to MOT format
    mot_output_path = output_dir / "tracker_results" / f"{video_path.stem}.txt"
    MOTEvaluator.convert_to_mot_format(tracks, mot_output_path, frame_offset=1)

    # Save raw tracking data
    raw_output_path = output_dir / "raw_tracks" / f"{video_path.stem}.json"
    raw_output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(raw_output_path, "w") as f:
        json.dump(tracks, f, indent=2)

    # Evaluate if ground truth is provided
    metrics = {}
    if gt_path is not None:
        gt_path = Path(gt_path)
        if gt_path.exists():
            print("\nEvaluating against ground truth...")

            # Setup evaluator
            gt_dir = output_dir / "ground_truth"
            gt_dir.mkdir(parents=True, exist_ok=True)

            # Copy or link ground truth
            gt_dest = gt_dir / f"{video_path.stem}.txt"
            if not gt_dest.exists():
                import shutil
                shutil.copy(gt_path, gt_dest)

            # Run evaluation
            evaluator = MOTEvaluator(
                gt_folder=gt_dir,
                tracker_folder=mot_output_path.parent,
            )
            metrics = evaluator.evaluate(sequence_name=video_path.stem)

            # Save metrics
            metrics_path = output_dir / "metrics" / f"{video_path.stem}_metrics.json"
            evaluator.save_results(metrics, metrics_path)

            # Print results
            print("\nEvaluation Results:")
            print("-" * 50)
            for key, value in metrics.items():
                if isinstance(value, float):
                    print(f"{key:20s}: {value:.4f}")
                else:
                    print(f"{key:20s}: {value}")
        else:
            print(f"Warning: Ground truth file not found: {gt_path}")

    # Compute basic statistics
    stats = compute_tracking_statistics(tracks)

    results = {
        "video": str(video_path),
        "total_frames": stats["total_frames"],
        "total_detections": len(tracks),
        "unique_tracks": stats["unique_tracks"],
        "avg_detections_per_frame": stats["avg_detections_per_frame"],
        "mot_output": str(mot_output_path),
        "raw_output": str(raw_output_path),
        "metrics": metrics,
    }

    return results


def compute_tracking_statistics(tracks: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute basic statistics from tracking results.

    Args:
        tracks: List of tracking detections

    Returns:
        Dictionary of statistics
    """
    if not tracks:
        return {
            "total_frames": 0,
            "unique_tracks": 0,
            "avg_detections_per_frame": 0.0,
            "track_lengths": {},
        }

    # Count frames and tracks
    frames = set(t["frame_id"] for t in tracks)
    track_ids = set(t["track_id"] for t in tracks)

    # Compute track lengths
    track_lengths = {}
    for track_id in track_ids:
        track_frames = [t["frame_id"] for t in tracks if t["track_id"] == track_id]
        track_lengths[track_id] = {
            "length": len(track_frames),
            "first_frame": min(track_frames),
            "last_frame": max(track_frames),
        }

    return {
        "total_frames": len(frames),
        "unique_tracks": len(track_ids),
        "avg_detections_per_frame": len(tracks) / len(frames) if frames else 0.0,
        "track_lengths": track_lengths,
    }


def evaluate_multiple_videos(
    video_paths: list[str | Path],
    gt_paths: list[str | Path] | None = None,
    output_dir: str | Path = "output/evaluation",
    tracker_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate tracker on multiple videos.

    Args:
        video_paths: List of paths to input videos
        gt_paths: Optional list of paths to ground truth annotations
        output_dir: Directory to save results
        tracker_config: Optional tracker configuration dict

    Returns:
        Dictionary containing aggregated results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if gt_paths is None:
        gt_paths = [None] * len(video_paths)

    results = {}
    all_metrics = []

    for i, (video_path, gt_path) in enumerate(zip(video_paths, gt_paths)):
        print(f"\n{'='*60}")
        print(f"Evaluating video {i+1}/{len(video_paths)}: {Path(video_path).name}")
        print(f"{'='*60}")

        try:
            result = evaluate_single_video(
                video_path=video_path,
                gt_path=gt_path,
                output_dir=output_dir,
                tracker_config=tracker_config,
            )
            results[Path(video_path).stem] = result

            if result["metrics"]:
                all_metrics.append(result["metrics"])

        except Exception as e:
            print(f"Error evaluating {video_path}: {e}")
            import traceback
            traceback.print_exc()

    # Compute aggregate metrics
    aggregate_metrics = {}
    if all_metrics:
        for key in all_metrics[0].keys():
            if isinstance(all_metrics[0][key], (int, float)):
                values = [m[key] for m in all_metrics]
                aggregate_metrics[f"avg_{key}"] = np.mean(values)
                aggregate_metrics[f"std_{key}"] = np.std(values)

    # Save aggregate results
    aggregate_results = {
        "num_videos": len(video_paths),
        "aggregate_metrics": aggregate_metrics,
        "per_video_results": results,
    }

    aggregate_path = output_dir / "aggregate_results.json"
    with open(aggregate_path, "w") as f:
        json.dump(aggregate_results, f, indent=2)

    print(f"\n{'='*60}")
    print("Aggregate Results:")
    print(f"{'='*60}")
    for key, value in aggregate_metrics.items():
        print(f"{key:25s}: {value:.4f}")

    print(f"\nResults saved to: {aggregate_path}")

    return aggregate_results


def main():
    """Main evaluation script."""
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate tracker performance using MOT metrics")
    parser.add_argument("videos", nargs="+", help="Path(s) to input video(s)")
    parser.add_argument("--gt", nargs="+", help="Path(s) to ground truth annotation(s)")
    parser.add_argument("--output-dir", default="output/evaluation", help="Output directory")
    parser.add_argument("--conf-thresh", type=float, default=0.3, help="Detection confidence threshold")
    parser.add_argument("--iou-thresh", type=float, default=0.5, help="IoU threshold")
    parser.add_argument("--tracker-config", default="configs/botsort.yaml", help="Tracker config file")

    args = parser.parse_args()

    # Setup tracker configuration
    tracker_config = {
        "conf_thresh": args.conf_thresh,
        "iou_thresh": args.iou_thresh,
        "tracker_config": args.tracker_config,
    }

    # Run evaluation
    if len(args.videos) == 1:
        # Single video evaluation
        gt_path = args.gt[0] if args.gt else None
        results = evaluate_single_video(
            video_path=args.videos[0],
            gt_path=gt_path,
            output_dir=args.output_dir,
            tracker_config=tracker_config,
        )
        print("\nEvaluation complete!")
        print(f"Results: {json.dumps(results, indent=2)}")
    else:
        # Multiple video evaluation
        results = evaluate_multiple_videos(
            video_paths=args.videos,
            gt_paths=args.gt,
            output_dir=args.output_dir,
            tracker_config=tracker_config,
        )
        print("\nBatch evaluation complete!")


if __name__ == "__main__":
    main()
