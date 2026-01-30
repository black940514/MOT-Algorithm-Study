"""
Visualization utilities for tracking results.

Provides functions for drawing tracking results, trails, and statistics.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


class TrackVisualizer:
    """
    Advanced visualization for tracking results.

    Provides enhanced visualization with trails, statistics overlay,
    and ID persistence indicators.
    """

    trail_length: int
    track_history: dict[int, list[tuple[int, int]]]
    id_colors: dict[int, tuple[int, int, int]]
    frame_count: int
    detection_count: int
    active_tracks: set[int]
    all_track_ids: set[int]

    def __init__(self, trail_length: int = 30) -> None:
        """
        Initialize the visualizer.

        Args:
            trail_length: Number of frames to show in trail
        """
        self.trail_length = trail_length
        self.track_history: dict[int, list[tuple[int, int]]] = {}
        self.id_colors: dict[int, tuple[int, int, int]] = {}

        # Statistics
        self.frame_count = 0
        self.detection_count = 0
        self.active_tracks: set[int] = set()
        self.all_track_ids: set[int] = set()

    def get_color(self, track_id: int) -> tuple[int, int, int]:
        """
        Get consistent color for a track ID.

        Args:
            track_id: Track identifier

        Returns:
            BGR color tuple
        """
        if track_id not in self.id_colors:
            # Generate consistent color from ID
            hue = (track_id * 67) % 180  # Spread hues
            hsv = np.uint8([[[hue, 255, 200]]])
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
            self.id_colors[track_id] = tuple(map(int, bgr))
        return self.id_colors[track_id]

    def draw_detection(
        self,
        frame: NDArray[np.uint8],
        box: NDArray[np.floating[Any]],
        track_id: int,
        conf: float,
    ) -> NDArray[np.uint8]:
        """
        Draw a single detection with ID and confidence.

        Args:
            frame: Input frame
            box: Bounding box [x1, y1, x2, y2]
            track_id: Track ID
            conf: Detection confidence

        Returns:
            Frame with drawn detection
        """
        x1, y1, x2, y2 = map(int, box)
        color = self.get_color(track_id)

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label
        label = f"ID:{track_id}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)

        # Label background
        cv2.rectangle(
            frame,
            (x1, y1 - label_size[1] - 10),
            (x1 + label_size[0], y1),
            color,
            -1,
        )

        # Label text
        cv2.putText(
            frame,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # Update history
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        if track_id not in self.track_history:
            self.track_history[track_id] = []
        self.track_history[track_id].append(center)
        if len(self.track_history[track_id]) > self.trail_length:
            self.track_history[track_id].pop(0)

        return frame

    def draw_trail(
        self, frame: NDArray[np.uint8], track_id: int
    ) -> NDArray[np.uint8]:
        """
        Draw movement trail for a track.

        Args:
            frame: Input frame
            track_id: Track ID

        Returns:
            Frame with drawn trail
        """
        if track_id not in self.track_history:
            return frame

        points = self.track_history[track_id]
        if len(points) < 2:
            return frame

        color = self.get_color(track_id)

        # Draw trail with fading thickness
        for i in range(1, len(points)):
            alpha = i / len(points)
            thickness = max(1, int(3 * alpha))
            cv2.line(frame, points[i - 1], points[i], color, thickness)

        return frame

    def draw_stats_overlay(
        self,
        frame: NDArray[np.uint8],
        fps: float,
        num_detections: int,
        num_tracks: int,
    ) -> NDArray[np.uint8]:
        """
        Draw statistics overlay on frame.

        Args:
            frame: Input frame
            fps: Current FPS
            num_detections: Number of detections in current frame
            num_tracks: Number of unique tracks so far

        Returns:
            Frame with stats overlay
        """
        h, w = frame.shape[:2]

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (200, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Statistics text
        stats = [
            f"FPS: {fps:.1f}",
            f"Detections: {num_detections}",
            f"Total IDs: {num_tracks}",
        ]

        for i, text in enumerate(stats):
            cv2.putText(
                frame,
                text,
                (20, 35 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        return frame

    def annotate_frame(
        self,
        frame: NDArray[np.uint8],
        boxes: NDArray[np.floating[Any]],
        track_ids: NDArray[np.integer[Any]],
        confs: NDArray[np.floating[Any]],
        fps: float = 0.0,
    ) -> NDArray[np.uint8]:
        """
        Fully annotate a frame with all tracking information.

        Args:
            frame: Input frame
            boxes: Bounding boxes [N, 4]
            track_ids: Track IDs [N]
            confs: Confidences [N]
            fps: Current FPS for overlay

        Returns:
            Fully annotated frame
        """
        annotated = frame.copy()

        # Update statistics
        self.frame_count += 1
        self.detection_count += len(boxes)
        self.active_tracks = set(track_ids.tolist())
        self.all_track_ids.update(self.active_tracks)

        # Draw trails first (under boxes)
        for track_id in track_ids:
            annotated = self.draw_trail(annotated, int(track_id))

        # Draw detections
        for box, track_id, conf in zip(boxes, track_ids, confs):
            annotated = self.draw_detection(annotated, box, int(track_id), float(conf))

        # Draw stats overlay
        annotated = self.draw_stats_overlay(
            annotated,
            fps,
            len(boxes),
            len(self.all_track_ids),
        )

        return annotated

    def reset(self) -> None:
        """Reset all tracking state."""
        self.track_history.clear()
        self.frame_count = 0
        self.detection_count = 0
        self.active_tracks.clear()
        self.all_track_ids.clear()
