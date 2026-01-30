"""Test the pytest fixtures to verify infrastructure setup."""

import numpy as np
import pytest
from pathlib import Path


def test_mock_yolo_result(mock_yolo_result):
    """Test the mock_yolo_result fixture."""
    boxes = mock_yolo_result.boxes.xyxy.cpu().numpy()
    assert boxes.shape == (2, 4)
    assert boxes[0][0] == 100  # x1 of first box

    conf = mock_yolo_result.boxes.conf.cpu().numpy()
    assert len(conf) == 2
    assert conf[0] == 0.95

    ids = mock_yolo_result.boxes.id.cpu().numpy()
    assert len(ids) == 2
    assert ids[0] == 1


def test_mock_video_frame(mock_video_frame):
    """Test the mock_video_frame fixture."""
    assert mock_video_frame.shape == (720, 1280, 3)
    assert mock_video_frame.dtype == np.uint8


def test_mock_video_frame_small(mock_video_frame_small):
    """Test the mock_video_frame_small fixture."""
    assert mock_video_frame_small.shape == (480, 640, 3)
    assert mock_video_frame_small.dtype == np.uint8


def test_sample_detections(sample_detections):
    """Test the sample_detections fixture."""
    assert sample_detections.shape == (3, 5)
    assert sample_detections[0][4] == 0.95  # First detection confidence


def test_sample_mot_tracks(sample_mot_tracks):
    """Test the sample_mot_tracks fixture."""
    assert len(sample_mot_tracks) == 6
    assert sample_mot_tracks[0]["frame_id"] == 0
    assert sample_mot_tracks[0]["track_id"] == 1
    assert len(sample_mot_tracks[0]["bbox"]) == 4


def test_sample_mot_format(sample_mot_format):
    """Test the sample_mot_format fixture."""
    lines = sample_mot_format.strip().split('\n')
    assert len(lines) == 6
    assert lines[0].startswith("1,1,")


def test_mock_track_data(mock_track_data):
    """Test the mock_track_data fixture."""
    assert mock_track_data.exists()
    content = mock_track_data.read_text()
    lines = content.strip().split('\n')
    assert len(lines) == 6


@pytest.mark.slow
def test_temp_video_path(temp_video_path):
    """Test the temp_video_path fixture."""
    assert temp_video_path.exists()
    assert temp_video_path.suffix == ".mp4"
    # Verify it's a valid video file (basic check)
    assert temp_video_path.stat().st_size > 0


def test_mock_tracker(mock_tracker):
    """Test the mock_tracker fixture."""
    assert hasattr(mock_tracker, 'process_video')
    assert hasattr(mock_tracker, 'tracks')
    result = list(mock_tracker.process_video())
    assert result == []


def test_mock_yolo_model(mock_yolo_model):
    """Test the mock_yolo_model fixture."""
    assert hasattr(mock_yolo_model, 'track')
    assert hasattr(mock_yolo_model, 'predict')


def test_sample_ground_truth(sample_ground_truth):
    """Test the sample_ground_truth fixture."""
    assert sample_ground_truth.exists()
    content = sample_ground_truth.read_text()
    lines = content.strip().split('\n')
    assert len(lines) == 6


def test_sample_iou_matches(sample_iou_matches):
    """Test the sample_iou_matches fixture."""
    assert len(sample_iou_matches) == 2
    assert sample_iou_matches[0][0] == 0
    assert sample_iou_matches[0][2] == 0.85


def test_mock_mot_evaluator(mock_mot_evaluator):
    """Test the mock_mot_evaluator fixture."""
    result = mock_mot_evaluator.compute()
    assert "HOTA" in result
    assert result["HOTA"] == 0.75
