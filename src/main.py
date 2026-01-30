#!/usr/bin/env python3
"""
Human Detection, Tracking, and Occlusion Handling Solution.

This module provides a complete pipeline for detecting, tracking, and
handling occlusions of humans in video streams. Optimized for challenging
scenarios like dance videos with frequent person crossings.

Usage:
    python -m src.main <video_path> [options]
    python -m src.main input_video/1.mp4 --save --show

Features:
    - YOLOv11n-based person detection
    - BoT-SORT tracking with ReID for occlusion handling
    - Configurable track buffer for long occlusions
    - Real-time visualization with trails
    - Performance benchmarking
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Human Detection, Tracking, and Occlusion Handling Solution",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Process video and save result
    python -m src.main input_video/1.mp4 --save

    # Process video with live display
    python -m src.main input_video/1.mp4 --show

    # Run benchmark
    python -m src.main input_video/1.mp4 --benchmark

    # Custom output path
    python -m src.main input_video/1.mp4 --output output/result.mp4
        """,
    )

    parser.add_argument(
        "video",
        type=str,
        nargs="?",
        default=None,
        help="Path to input video file",
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Path to output video file",
    )

    parser.add_argument(
        "--show", "-s",
        action="store_true",
        help="Display video while processing",
    )

    parser.add_argument(
        "--save",
        action="store_true",
        default=True,
        help="Save output video (default: True)",
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save output video",
    )

    parser.add_argument(
        "--benchmark", "-b",
        action="store_true",
        help="Run benchmark mode",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="YOLO model path (default: yolo11n.pt)",
    )

    parser.add_argument(
        "--tracker-config",
        type=str,
        default="configs/botsort.yaml",
        help="Tracker config file (default: configs/botsort.yaml)",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.3,
        help="Detection confidence threshold (default: 0.3)",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device to run on (cpu, cuda, mps, or empty for auto)",
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    # Import here to avoid slow startup when just checking help
    from .tracker import PersonTracker
    from .benchmark import Benchmarker

    # If no video specified, use default
    if args.video is None:
        # Check for default videos
        default_videos = ["input_video/1.mp4", "input_video/2.mp4"]
        for v in default_videos:
            if Path(v).exists():
                args.video = v
                print(f"Using default video: {v}")
                break

        if args.video is None:
            print("Error: No video specified and no default videos found.")
            print("Usage: python -m src.main <video_path>")
            sys.exit(1)

    # Validate video exists
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: Video not found: {video_path}")
        sys.exit(1)

    # Initialize tracker
    print("Initializing tracker...")
    tracker = PersonTracker(
        model_path=args.model,
        tracker_config=args.tracker_config,
        conf_thresh=args.conf,
        device=args.device,
    )

    if args.benchmark:
        # Benchmark mode
        print("\n=== Benchmark Mode ===\n")
        benchmarker = Benchmarker()
        result = benchmarker.run(tracker, video_path)
        print(result)

        # Save benchmark results
        import json
        benchmark_output = Path("output") / "benchmark_results.json"
        benchmark_output.parent.mkdir(parents=True, exist_ok=True)
        with open(benchmark_output, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
        print(f"Benchmark results saved to: {benchmark_output}")

    else:
        # Normal processing mode
        save = args.save and not args.no_save
        stats = tracker.process_video(
            source=video_path,
            output_path=args.output,
            show=args.show,
            save=save,
        )

        # Print summary
        print("\n=== Processing Summary ===")
        print(f"Video: {video_path.name}")
        print(f"Frames processed: {stats['total_frames']}")
        print(f"Unique track IDs: {stats['unique_track_ids']}")
        print(f"Average FPS: {stats['avg_fps']:.2f}")

        if stats.get('output_path'):
            print(f"Output saved to: {stats['output_path']}")


def process_all_videos() -> None:
    """Process all videos in input_video directory."""
    from .tracker import PersonTracker

    input_dir = Path("input_video")
    if not input_dir.exists():
        print("Error: input_video directory not found")
        return

    videos = list(input_dir.glob("*.mp4"))
    if not videos:
        print("No MP4 videos found in input_video/")
        return

    tracker = PersonTracker()

    for video in videos:
        print(f"\n{'='*50}")
        print(f"Processing: {video.name}")
        print('='*50)

        try:
            stats = tracker.process_video(video)
            print(f"Completed: {stats['unique_track_ids']} tracks, {stats['avg_fps']:.1f} FPS")
        except Exception as e:
            print(f"Error processing {video.name}: {e}")


if __name__ == "__main__":
    main()
