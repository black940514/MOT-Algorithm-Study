"""Pytest fixtures for testing the Object Tracking project."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock

import cv2
import numpy as np
import pytest


@pytest.fixture
def mock_yolo_result():
    """Create a mock YOLO detection result.

    Returns a mock object with boxes attribute containing:
    - xyxy: Bounding boxes in [x1, y1, x2, y2] format
    - conf: Confidence scores
    - id: Track IDs (for tracked results)
    """
    result = Mock()
    result.boxes = Mock()

    # Mock bounding boxes
    result.boxes.xyxy = Mock()
    result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
        [100, 100, 200, 300],  # person 1
        [300, 150, 400, 350],  # person 2
    ])

    # Mock confidence scores
    result.boxes.conf = Mock()
    result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95, 0.87])

    # Mock track IDs
    result.boxes.id = Mock()
    result.boxes.id.cpu.return_value.numpy.return_value = np.array([1, 2])

    return result


@pytest.fixture
def mock_video_frame():
    """Create a mock video frame (720p).

    Returns a numpy array representing a blank 1280x720 BGR image.
    """
    return np.zeros((720, 1280, 3), dtype=np.uint8)


@pytest.fixture
def mock_video_frame_small():
    """Create a small mock video frame (480p) for faster tests.

    Returns a numpy array representing a blank 640x480 BGR image.
    """
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_detections():
    """Sample detection data for testing.

    Returns a list of detections in [x1, y1, x2, y2, conf] format.
    """
    return np.array([
        [100, 100, 200, 300, 0.95],
        [300, 150, 400, 350, 0.87],
        [500, 200, 600, 400, 0.92],
    ])


@pytest.fixture
def sample_mot_tracks():
    """Sample tracking data in internal format.

    Returns a list of track dictionaries with frame_id, track_id, bbox, and conf.
    """
    return [
        {"frame_id": 0, "track_id": 1, "bbox": [100, 100, 100, 200], "conf": 0.95},
        {"frame_id": 0, "track_id": 2, "bbox": [300, 150, 100, 200], "conf": 0.87},
        {"frame_id": 1, "track_id": 1, "bbox": [105, 102, 100, 200], "conf": 0.93},
        {"frame_id": 1, "track_id": 2, "bbox": [305, 152, 100, 200], "conf": 0.89},
        {"frame_id": 2, "track_id": 1, "bbox": [110, 104, 100, 200], "conf": 0.94},
        {"frame_id": 2, "track_id": 2, "bbox": [310, 154, 100, 200], "conf": 0.88},
    ]


@pytest.fixture
def sample_mot_format():
    """Sample tracking data in MOT Challenge format.

    Returns a string in MOT format: <frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,<conf>,<x>,<y>,<z>
    """
    return """1,1,100,100,100,200,0.95,-1,-1,-1
1,2,300,150,100,200,0.87,-1,-1,-1
2,1,105,102,100,200,0.93,-1,-1,-1
2,2,305,152,100,200,0.89,-1,-1,-1
3,1,110,104,100,200,0.94,-1,-1,-1
3,2,310,154,100,200,0.88,-1,-1,-1"""


@pytest.fixture
def mock_track_data(tmp_path):
    """Create a temporary MOT format tracking file.

    Args:
        tmp_path: pytest temporary directory fixture

    Returns:
        Path to the temporary tracking file
    """
    track_file = tmp_path / "tracks.txt"
    track_file.write_text("""1,1,100,100,100,200,0.95,-1,-1,-1
1,2,300,150,100,200,0.87,-1,-1,-1
2,1,105,102,100,200,0.93,-1,-1,-1
2,2,305,152,100,200,0.89,-1,-1,-1
3,1,110,104,100,200,0.94,-1,-1,-1
3,2,310,154,100,200,0.88,-1,-1,-1""")
    return track_file


@pytest.fixture
def temp_video_path(tmp_path):
    """Create a temporary test video file.

    Creates a 1-second video (30 frames at 30 fps) with two moving rectangles
    to simulate people moving in opposite directions.

    Args:
        tmp_path: pytest temporary directory fixture

    Returns:
        Path to the temporary video file
    """
    video_path = tmp_path / "test_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))

    # Write 30 frames (1 second at 30 fps)
    for i in range(30):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Add moving rectangles to simulate people
        # Person 1: moving right
        cv2.rectangle(
            frame,
            (100 + i * 2, 100),
            (200 + i * 2, 300),
            (255, 255, 255),
            -1
        )

        # Person 2: moving left
        cv2.rectangle(
            frame,
            (300 - i, 150),
            (400 - i, 350),
            (200, 200, 200),
            -1
        )

        out.write(frame)

    out.release()
    return video_path


@pytest.fixture
def mock_tracker():
    """Create a mock PersonTracker for testing.

    Returns a mock tracker with process_video method that returns an empty iterator.
    """
    tracker = Mock()
    tracker.process_video = Mock(return_value=iter([]))
    tracker.tracks = []
    return tracker


@pytest.fixture
def mock_yolo_model():
    """Create a mock YOLO model.

    Returns a mock model that can be used in place of the actual YOLO model.
    """
    model = MagicMock()
    model.track = Mock(return_value=[Mock()])
    model.predict = Mock(return_value=[Mock()])
    return model


@pytest.fixture
def sample_ground_truth(tmp_path):
    """Create sample ground truth data for evaluation.

    Args:
        tmp_path: pytest temporary directory fixture

    Returns:
        Path to the temporary ground truth file
    """
    gt_file = tmp_path / "gt.txt"
    gt_file.write_text("""1,1,100,100,100,200,1,1,-1,-1
1,2,300,150,100,200,1,1,-1,-1
2,1,105,102,100,200,1,1,-1,-1
2,2,305,152,100,200,1,1,-1,-1
3,1,110,104,100,200,1,1,-1,-1
3,2,310,154,100,200,1,1,-1,-1""")
    return gt_file


@pytest.fixture
def sample_iou_matches():
    """Sample IoU matching data for testing.

    Returns a list of tuples (det_idx, gt_idx, iou).
    """
    return [
        (0, 0, 0.85),
        (1, 1, 0.78),
    ]


@pytest.fixture
def mock_mot_evaluator():
    """Create a mock MOT evaluator.

    Returns a mock evaluator with compute method that returns sample metrics.
    """
    evaluator = Mock()
    evaluator.compute = Mock(return_value={
        "HOTA": 0.75,
        "MOTA": 0.85,
        "IDF1": 0.80,
        "num_frames": 100,
        "num_tracks": 10,
        "num_gt": 12,
    })
    return evaluator
