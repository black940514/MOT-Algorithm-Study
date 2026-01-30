#!/usr/bin/env python3
"""
Generate Pseudo Ground Truth from High-Confidence YOLO Detections.

This script generates pseudo-GT by running YOLO with high confidence threshold
and BoT-SORT tracking, then exports results in MOT Challenge format.

Methodology:
    1. YOLO11n detection with conf >= 0.7 (person class only)
    2. BoT-SORT tracking for stable IDs (Motion + ReID + CMC)
    3. Export in MOT format: frame_id,track_id,x,y,w,h,conf,class,visibility

Usage:
    # Generate GT for video_2.mp4
    python tools/generate_pseudo_gt.py \
        --video input_video/2.mp4 \
        --output data/gt/video_2/gt.txt \
        --conf-threshold 0.7

    # Use custom YOLO model
    python tools/generate_pseudo_gt.py \
        --video input_video/2.mp4 \
        --output data/gt/video_2/gt.txt \
        --model yolo11n.pt \
        --conf-threshold 0.7
"""

import argparse
from pathlib import Path
from typing import TextIO

import cv2
import numpy as np
from ultralytics import YOLO


def write_mot_line(
    file: TextIO,
    frame_id: int,
    track_id: int,
    bbox: tuple[float, float, float, float],
    conf: float = 1.0,
) -> None:
    """
    Write a single line in MOT format.

    Args:
        file: Output file handle
        frame_id: Frame number (1-indexed)
        track_id: Track ID (1-indexed)
        bbox: Bounding box (x1, y1, x2, y2)
        conf: Confidence score (default 1.0 for GT)
    """
    x1, y1, x2, y2 = bbox
    # Convert to top-left corner + width/height
    x = x1
    y = y1
    w = x2 - x1
    h = y2 - y1

    # MOT format: frame,id,x,y,w,h,conf,class,visibility
    # For GT: conf=1, class=-1, visibility=-1
    line = f"{frame_id},{track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf},-1,-1\n"
    file.write(line)


def generate_pseudo_gt(
    video_path: str,
    output_path: str,
    model_path: str = "yolo11n.pt",
    conf_threshold: float = 0.7,
    tracker_config: str = "configs/botsort.yaml",
    verbose: bool = True,
) -> dict:
    """
    Generate pseudo ground truth using high-confidence YOLO + BoT-SORT.

    Args:
        video_path: Path to input video
        output_path: Path to output GT file (MOT format)
        model_path: Path to YOLO model weights
        conf_threshold: Confidence threshold for detections (0.7 recommended)
        tracker_config: Path to BoT-SORT config file
        verbose: Print progress information

    Returns:
        Statistics dictionary with counts and metadata
    """
    video_path = Path(video_path)
    output_path = Path(output_path)

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load YOLO model
    if verbose:
        print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    # Get video metadata
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if verbose:
        print(f"\nVideo: {video_path.name}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps:.1f}")
        print(f"  Total frames: {total_frames}")
        print(f"\nGenerating Pseudo-GT:")
        print(f"  Confidence threshold: {conf_threshold}")
        print(f"  Tracker: {tracker_config}")

    # Run tracking
    results = model.track(
        source=str(video_path),
        tracker=tracker_config,
        classes=[0],  # Person only
        conf=conf_threshold,  # High confidence for clean GT
        persist=True,
        stream=True,
        verbose=False,
    )

    # Statistics
    stats = {
        "total_frames": 0,
        "frames_with_detections": 0,
        "total_detections": 0,
        "unique_track_ids": set(),
    }

    # Write MOT format
    with open(output_path, "w") as f:
        frame_id = 1  # MOT uses 1-indexed frames

        for result in results:
            has_detections = False

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                track_ids = result.boxes.id.cpu().numpy().astype(int)
                confidences = result.boxes.conf.cpu().numpy()

                for bbox, track_id, conf in zip(boxes, track_ids, confidences):
                    write_mot_line(f, frame_id, track_id, bbox, conf=1.0)
                    stats["unique_track_ids"].add(track_id)
                    stats["total_detections"] += 1
                    has_detections = True

                if has_detections:
                    stats["frames_with_detections"] += 1

            stats["total_frames"] += 1
            frame_id += 1

            # Progress indicator
            if verbose and frame_id % 100 == 0:
                print(f"  Processed {frame_id}/{total_frames} frames...", end="\r")

    # Final statistics
    num_unique_ids = len(stats["unique_track_ids"])
    detection_rate = stats["frames_with_detections"] / stats["total_frames"] * 100

    if verbose:
        print(f"\n\n✅ Pseudo-GT generated: {output_path}")
        print(f"\nStatistics:")
        print(f"  Total frames: {stats['total_frames']}")
        print(f"  Frames with detections: {stats['frames_with_detections']} ({detection_rate:.1f}%)")
        print(f"  Total detections: {stats['total_detections']}")
        print(f"  Unique track IDs: {num_unique_ids}")
        print(f"  Avg detections/frame: {stats['total_detections']/stats['total_frames']:.2f}")

    # Convert set to count for return
    stats["unique_track_ids"] = num_unique_ids

    return stats


def verify_mot_format(gt_path: str, num_lines: int = 10) -> None:
    """
    Verify MOT format of generated GT file.

    Args:
        gt_path: Path to GT file
        num_lines: Number of lines to display for verification
    """
    gt_path = Path(gt_path)

    if not gt_path.exists():
        print(f"❌ File not found: {gt_path}")
        return

    print(f"\n📄 MOT Format Verification ({gt_path.name}):")
    print("=" * 80)
    print(f"{'Frame':<8} {'ID':<6} {'X':<10} {'Y':<10} {'W':<10} {'H':<10} {'Conf':<6}")
    print("-" * 80)

    with open(gt_path) as f:
        for i, line in enumerate(f):
            if i >= num_lines:
                break

            parts = line.strip().split(",")
            if len(parts) >= 7:
                frame_id, track_id, x, y, w, h, conf = parts[:7]
                print(
                    f"{frame_id:<8} {track_id:<6} {float(x):<10.2f} {float(y):<10.2f} "
                    f"{float(w):<10.2f} {float(h):<10.2f} {float(conf):<6.2f}"
                )

    print("=" * 80)

    # Count statistics
    with open(gt_path) as f:
        lines = f.readlines()
        total_lines = len(lines)
        unique_frames = len(set(line.split(",")[0] for line in lines))
        unique_ids = len(set(line.split(",")[1] for line in lines))

    print(f"\nFile Statistics:")
    print(f"  Total lines: {total_lines}")
    print(f"  Unique frames: {unique_frames}")
    print(f"  Unique track IDs: {unique_ids}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate pseudo-GT from high-confidence YOLO detections",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python tools/generate_pseudo_gt.py --video input_video/2.mp4 --output data/gt/video_2/gt.txt

  # Custom confidence threshold
  python tools/generate_pseudo_gt.py --video input_video/2.mp4 --output data/gt/video_2/gt.txt --conf-threshold 0.8

  # Verify generated GT
  python tools/generate_pseudo_gt.py --verify data/gt/video_2/gt.txt
        """,
    )

    parser.add_argument(
        "--video",
        type=str,
        help="Path to input video file",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to output GT file (MOT format)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Path to YOLO model weights (default: yolo11n.pt)",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.7,
        help="Detection confidence threshold (default: 0.7)",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="configs/botsort.yaml",
        help="Path to tracker config (default: configs/botsort.yaml)",
    )
    parser.add_argument(
        "--verify",
        type=str,
        help="Verify MOT format of existing GT file",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    args = parser.parse_args()

    # Verify mode
    if args.verify:
        verify_mot_format(args.verify)
        return

    # Generation mode (requires video and output)
    if not args.video or not args.output:
        parser.error("--video and --output are required (or use --verify to check existing GT)")

    # Generate pseudo-GT
    stats = generate_pseudo_gt(
        video_path=args.video,
        output_path=args.output,
        model_path=args.model,
        conf_threshold=args.conf_threshold,
        tracker_config=args.tracker,
        verbose=not args.quiet,
    )

    # Verify generated file
    if not args.quiet:
        verify_mot_format(args.output, num_lines=20)


if __name__ == "__main__":
    main()
