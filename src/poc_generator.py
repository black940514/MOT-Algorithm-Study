#!/usr/bin/env python3
"""Generate POC comparison video with multiple trackers side-by-side."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


class POCVideoGenerator:
    """Generate side-by-side tracker comparison video."""

    LAYOUT: list[list[str]] = [
        ["sort", "bytetrack", "ocsort"],
        ["strongsort", "deepocsort", "botsort"],
    ]

    TRACKER_COLORS: dict[str, tuple[int, int, int]] = {
        "sort": (128, 128, 128),
        "bytetrack": (255, 0, 0),
        "ocsort": (0, 165, 255),
        "strongsort": (255, 0, 255),
        "deepocsort": (255, 128, 0),
        "botsort": (0, 255, 0),
    }

    video_paths: dict[str, Path]
    output_path: Path
    cell_size: tuple[int, int]
    captures: dict[str, cv2.VideoCapture]
    fps: int

    def __init__(
        self,
        video_paths: dict[str, Path],
        output_path: Path,
        cell_size: tuple[int, int] = (640, 360),
    ) -> None:
        """Initialize POC video generator.

        Args:
            video_paths: Dictionary mapping tracker name to video path
            output_path: Path to save output comparison video
            cell_size: Size of each cell in the grid (width, height)
        """
        self.video_paths = video_paths
        self.output_path = output_path
        self.cell_size = cell_size
        self.captures = {}
        self.fps = 30  # Default FPS

    def generate(self) -> Path:
        """Generate the comparison video.

        Returns:
            Path to the generated comparison video
        """
        print(f"Generating POC comparison video to {self.output_path}")

        # Open all video captures
        for tracker_name, video_path in self.video_paths.items():
            if not video_path.exists():
                raise FileNotFoundError(f"Video not found: {video_path}")
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {video_path}")
            self.captures[tracker_name] = cap

        # Get video properties from first capture
        first_cap = next(iter(self.captures.values()))
        self.fps = int(first_cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(first_cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Calculate output video size (2x3 grid)
        grid_width = self.cell_size[0] * 3
        grid_height = self.cell_size[1] * 2

        # Initialize video writer with H.264 codec
        # Try avc1 (H.264) first, fallback to mp4v
        temp_path = self.output_path.with_suffix('.tmp.mp4')
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        out = cv2.VideoWriter(
            str(temp_path),
            fourcc,
            self.fps,
            (grid_width, grid_height),
        )

        # Fallback to mp4v if avc1 fails
        if not out.isOpened():
            print("Warning: H.264 (avc1) not available, using mp4v codec")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(
                str(temp_path),
                fourcc,
                self.fps,
                (grid_width, grid_height),
            )
        use_ffmpeg_convert = fourcc == cv2.VideoWriter_fourcc(*"mp4v")

        frame_num = 0
        print(f"Processing {total_frames} frames at {self.fps} FPS...")

        while True:
            frames = {}
            all_valid = True

            # Read frame from each video
            for tracker_name, cap in self.captures.items():
                ret, frame = cap.read()
                if not ret:
                    all_valid = False
                    break
                frames[tracker_name] = frame

            if not all_valid:
                break

            # Create grid frame
            grid_frame = self._create_grid_frame(frames, frame_num)

            # Write to output
            out.write(grid_frame)

            frame_num += 1
            if frame_num % 30 == 0:
                print(f"Processed {frame_num}/{total_frames} frames ({frame_num/total_frames*100:.1f}%)")

        # Cleanup
        for cap in self.captures.values():
            cap.release()
        out.release()

        # Convert to H.264 using ffmpeg if needed
        if use_ffmpeg_convert:
            print("Converting to H.264 with ffmpeg...")
            import subprocess
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-i", str(temp_path),
                        "-c:v", "libx264",
                        "-preset", "medium",
                        "-crf", "23",
                        "-pix_fmt", "yuv420p",
                        "-y",
                        str(self.output_path),
                    ],
                    check=True,
                    capture_output=True,
                )
                temp_path.unlink()  # Delete temp file
                print("✓ Converted to H.264")
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                print(f"Warning: ffmpeg conversion failed: {e}")
                print("Keeping mp4v version instead")
                temp_path.rename(self.output_path)
        else:
            temp_path.rename(self.output_path)

        print(f"✓ Generated comparison video: {self.output_path}")
        print(f"  Total frames: {frame_num}")
        print(f"  Duration: {frame_num/self.fps:.1f}s")
        print(f"  Resolution: {grid_width}x{grid_height}")

        return self.output_path

    def _create_grid_frame(
        self,
        frames: dict[str, np.ndarray],
        frame_num: int,
    ) -> np.ndarray:
        """Create a 2x3 grid frame from individual tracker frames.

        Args:
            frames: Dictionary mapping tracker name to frame
            frame_num: Current frame number

        Returns:
            Grid frame as numpy array
        """
        rows = []

        for row_trackers in self.LAYOUT:
            row_cells = []

            for tracker_name in row_trackers:
                frame = frames[tracker_name]

                # Resize to cell size
                cell = cv2.resize(frame, self.cell_size)

                # Add tracker name overlay
                self._add_overlay(cell, tracker_name, frame_num)

                row_cells.append(cell)

            # Concatenate cells horizontally
            row = np.hstack(row_cells)
            rows.append(row)

        # Concatenate rows vertically
        grid_frame = np.vstack(rows)

        return grid_frame

    def _add_overlay(
        self,
        frame: np.ndarray,
        tracker_name: str,
        frame_num: int,
    ) -> None:
        """Add overlay information to frame (in-place).

        Args:
            frame: Frame to add overlay to
            tracker_name: Name of tracker
            frame_num: Current frame number
        """
        height, width = frame.shape[:2]
        color = self.TRACKER_COLORS.get(tracker_name, (255, 255, 255))

        # Add semi-transparent header
        header_height = 40
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, header_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Add tracker name
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        tracker_label = tracker_name.upper()
        (text_width, text_height), _ = cv2.getTextSize(
            tracker_label, font, font_scale, thickness
        )
        text_x = (width - text_width) // 2
        text_y = (header_height + text_height) // 2
        cv2.putText(
            frame,
            tracker_label,
            (text_x, text_y),
            font,
            font_scale,
            color,
            thickness,
        )

        # Add frame counter in bottom right
        frame_label = f"Frame: {frame_num}"
        font_scale_small = 0.5
        thickness_small = 1
        (counter_width, counter_height), _ = cv2.getTextSize(
            frame_label, font, font_scale_small, thickness_small
        )
        counter_x = width - counter_width - 10
        counter_y = height - 10
        cv2.putText(
            frame,
            frame_label,
            (counter_x, counter_y),
            font,
            font_scale_small,
            (255, 255, 255),
            thickness_small,
        )

        # Add FPS indicator in bottom left
        fps_label = f"FPS: {self.fps}"
        fps_x = 10
        fps_y = height - 10
        cv2.putText(
            frame,
            fps_label,
            (fps_x, fps_y),
            font,
            font_scale_small,
            (255, 255, 255),
            thickness_small,
        )


def main() -> int:
    """CLI interface for POC video generator."""
    parser = argparse.ArgumentParser(
        description="Generate side-by-side tracker comparison video"
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=Path("experiments/results/evolution/video2_full/videos"),
        help="Directory containing tracker videos",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/poc/comparison.mp4"),
        help="Output video path",
    )
    parser.add_argument(
        "--cell-width",
        type=int,
        default=640,
        help="Width of each cell in pixels",
    )
    parser.add_argument(
        "--cell-height",
        type=int,
        default=360,
        help="Height of each cell in pixels",
    )
    parser.add_argument(
        "--video-prefix",
        type=str,
        default="2",
        help="Prefix for video files (e.g., '2' for 2_sort.mp4)",
    )

    args = parser.parse_args()

    # Build video paths dictionary
    video_paths = {}
    trackers = ["sort", "bytetrack", "ocsort", "strongsort", "deepocsort", "botsort"]

    for tracker in trackers:
        video_file = args.video_dir / f"{args.video_prefix}_{tracker}.mp4"
        if not video_file.exists():
            print(f"Warning: Video not found: {video_file}")
            continue
        video_paths[tracker] = video_file

    if len(video_paths) != 6:
        print(f"Error: Expected 6 videos, found {len(video_paths)}")
        print(f"Available videos: {list(video_paths.keys())}")
        return 1

    # Create output directory
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Generate comparison video
    generator = POCVideoGenerator(
        video_paths=video_paths,
        output_path=args.output,
        cell_size=(args.cell_width, args.cell_height),
    )

    try:
        generator.generate()
        print(f"\n✓ Success! Comparison video saved to: {args.output}")
        return 0
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
