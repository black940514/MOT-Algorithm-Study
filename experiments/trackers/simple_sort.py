"""
SORT: Simple Online and Realtime Tracking.

Original paper: "Simple Online and Realtime Tracking" (Bewley et al., 2016)
https://arxiv.org/abs/1602.00763

Implementation based on the original SORT algorithm:
- Kalman Filter for state estimation
- Hungarian Algorithm for data association
- IoU-based cost matrix

This is a minimal implementation for comparison purposes.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """
    Compute IoU between two sets of bounding boxes.

    Args:
        bb_test: (N, 4) array of [x1, y1, x2, y2]
        bb_gt: (M, 4) array of [x1, y1, x2, y2]

    Returns:
        (N, M) IoU matrix
    """
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    intersection = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])

    union = area_test + area_gt - intersection
    iou = intersection / np.maximum(union, 1e-10)

    return iou


def convert_bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """
    Convert [x1, y1, x2, y2] to [cx, cy, s, r] where:
    - cx, cy: center coordinates
    - s: scale (area)
    - r: aspect ratio
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.0
    y = bbox[1] + h / 2.0
    s = w * h
    r = w / float(h) if h > 0 else 1.0
    return np.array([x, y, s, r]).reshape((4, 1))


def convert_z_to_bbox(z: np.ndarray) -> np.ndarray:
    """
    Convert [cx, cy, s, r] back to [x1, y1, x2, y2].
    """
    w = np.sqrt(z[2] * z[3])
    h = z[2] / w if w > 0 else 0
    return np.array([
        z[0] - w / 2.0,
        z[1] - h / 2.0,
        z[0] + w / 2.0,
        z[1] + h / 2.0,
    ]).reshape((1, 4))


class KalmanBoxTracker:
    """
    Kalman Filter based tracker for a single bounding box.

    State vector: [cx, cy, s, r, vx, vy, vs]
    - cx, cy: center position
    - s: scale (area)
    - r: aspect ratio (constant)
    - vx, vy, vs: velocities
    """

    count = 0

    def __init__(self, bbox: np.ndarray):
        """
        Initialize tracker with initial bounding box.

        Args:
            bbox: [x1, y1, x2, y2] initial bounding box
        """
        # State transition matrix (constant velocity model)
        self.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ])

        # Measurement matrix
        self.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ])

        # Measurement noise
        self.R = np.eye(4) * 10.0
        self.R[2, 2] = 100.0  # Scale uncertainty

        # Process noise
        self.Q = np.eye(7)
        self.Q[-1, -1] = 0.01
        self.Q[4:, 4:] *= 0.01

        # Error covariance
        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 1000.0

        # Initial state
        z = convert_bbox_to_z(bbox)
        self.x = np.zeros((7, 1))
        self.x[:4] = z

        # Track management
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def update(self, bbox: np.ndarray) -> None:
        """Update state with observed bbox."""
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1

        z = convert_bbox_to_z(bbox)

        # Kalman update
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def predict(self) -> np.ndarray:
        """Predict next state and return predicted bbox."""
        # Prevent negative area
        if self.x[6] + self.x[2] <= 0:
            self.x[6] = 0

        # Kalman predict
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(convert_z_to_bbox(self.x[:4]))

        return self.history[-1]

    def get_state(self) -> np.ndarray:
        """Return current state as bbox [x1, y1, x2, y2]."""
        return convert_z_to_bbox(self.x[:4])


def associate_detections_to_trackers(
    detections: np.ndarray,
    trackers: np.ndarray,
    iou_threshold: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Assign detections to tracked objects using Hungarian algorithm.

    Args:
        detections: (N, 5) array of [x1, y1, x2, y2, conf]
        trackers: (M, 4) array of predicted tracker bboxes
        iou_threshold: minimum IoU for valid match

    Returns:
        matches: (K, 2) array of [detection_idx, tracker_idx]
        unmatched_detections: array of detection indices
        unmatched_trackers: array of tracker indices
    """
    if len(trackers) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(len(detections)),
            np.empty((0,), dtype=int),
        )

    if len(detections) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.empty((0,), dtype=int),
            np.arange(len(trackers)),
        )

    # Compute IoU cost matrix
    iou_matrix = iou_batch(detections[:, :4], trackers)

    # Hungarian algorithm (minimize negative IoU)
    if min(iou_matrix.shape) > 0:
        row_indices, col_indices = linear_sum_assignment(-iou_matrix)
        matched_indices = np.stack([row_indices, col_indices], axis=1)
    else:
        matched_indices = np.empty((0, 2), dtype=int)

    # Filter low IoU matches
    unmatched_detections = []
    for d in range(len(detections)):
        if d not in matched_indices[:, 0]:
            unmatched_detections.append(d)

    unmatched_trackers = []
    for t in range(len(trackers)):
        if t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)

    # Filter matches with low IoU
    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))

    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return (
        matches,
        np.array(unmatched_detections),
        np.array(unmatched_trackers),
    )


class SORT:
    """
    SORT: Simple Online and Realtime Tracking.

    Key features:
    - Kalman filter for motion prediction
    - Hungarian algorithm for detection-track association
    - IoU-based cost matrix (no appearance features)
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ):
        """
        Initialize SORT tracker.

        Args:
            max_age: Maximum frames to keep track without detection
            min_hits: Minimum hits to confirm track
            iou_threshold: Minimum IoU for valid association
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0

        # Reset global ID counter
        KalmanBoxTracker.count = 0

    def update(
        self,
        detections: np.ndarray,
        img: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Update tracker with new detections.

        Args:
            detections: (N, 5+) array of [x1, y1, x2, y2, conf, ...]
            img: Optional frame image (not used in SORT)

        Returns:
            (M, 5) array of [x1, y1, x2, y2, track_id] for active tracks
        """
        self.frame_count += 1

        # Ensure detections is 2D
        if len(detections) == 0:
            detections = np.empty((0, 5))
        elif detections.ndim == 1:
            detections = detections.reshape(1, -1)

        # Get predicted locations from existing trackers
        trks = np.zeros((len(self.trackers), 4))
        to_del = []

        for t, trk in enumerate(self.trackers):
            pos = trk.predict()[0]
            trks[t, :] = pos

            # Mark invalid predictions for deletion
            if np.any(np.isnan(pos)):
                to_del.append(t)

        # Remove invalid trackers
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)

        # Associate detections with trackers
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            detections, trks, self.iou_threshold
        )

        # Update matched trackers
        for m in matched:
            self.trackers[m[1]].update(detections[m[0], :4])

        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(detections[i, :4])
            self.trackers.append(trk)

        # Build output
        ret = []
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]

            # Only return confirmed tracks
            if (trk.time_since_update < 1) and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                ret.append(np.concatenate((d, [trk.id])).reshape(1, -1))

            # Remove dead tracks
            if trk.time_since_update > self.max_age:
                self.trackers.remove(trk)

        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 5))

    def reset(self) -> None:
        """Reset tracker state."""
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0
