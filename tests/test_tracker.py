"""Comprehensive unit tests for src/tracker.py PersonTracker class."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
import pytest

from src.tracker import PersonTracker


class TestPersonTrackerInit:
    """Test PersonTracker initialization."""

    def test_init_default_parameters(self, mock_yolo_model):
        """Test initialization with default parameters."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            assert tracker.model == mock_yolo_model
            assert tracker.tracker_config == "configs/botsort.yaml"
            assert tracker.conf_thresh == 0.3
            assert tracker.iou_thresh == 0.5
            assert tracker.device == ""
            assert tracker.track_history == {}
            assert tracker.max_history_length == 30

    def test_init_custom_parameters(self, mock_yolo_model):
        """Test initialization with custom parameters."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker(
                model_path="yolo11x.pt",
                tracker_config="custom_config.yaml",
                conf_thresh=0.5,
                iou_thresh=0.7,
                device="cuda",
            )

            assert tracker.tracker_config == "custom_config.yaml"
            assert tracker.conf_thresh == 0.5
            assert tracker.iou_thresh == 0.7
            assert tracker.device == "cuda"

    def test_init_calls_yolo_constructor(self):
        """Test that YOLO constructor is called with correct model path."""
        with patch("src.tracker.YOLO") as mock_yolo_class:
            PersonTracker(model_path="custom_model.pt")
            mock_yolo_class.assert_called_once_with("custom_model.pt")


class TestProcessVideo:
    """Test process_video method."""

    def test_process_video_file_not_found(self, mock_yolo_model):
        """Test that FileNotFoundError is raised for non-existent video."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            with pytest.raises(FileNotFoundError, match="Video not found"):
                tracker.process_video("nonexistent_video.mp4")

    def test_process_video_default_output_path(self, temp_video_path, mock_yolo_model):
        """Test that default output path is created."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Mock the _track_generator to return empty results
            with patch.object(tracker, "_track_generator", return_value=iter([])):
                stats = tracker.process_video(temp_video_path, save=True)

                assert stats["output_path"] is not None
                assert "output/tracked_videos" in stats["output_path"]
                assert "tracked_" in stats["output_path"]

    def test_process_video_custom_output_path(self, temp_video_path, mock_yolo_model, tmp_path):
        """Test process_video with custom output path."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()
            output_path = tmp_path / "custom_output.mp4"

            with patch.object(tracker, "_track_generator", return_value=iter([])):
                stats = tracker.process_video(temp_video_path, output_path=output_path, save=True)

                assert stats["output_path"] == str(output_path)

    def test_process_video_statistics(self, temp_video_path, mock_yolo_model, mock_yolo_result, mock_video_frame):
        """Test that statistics are correctly collected during video processing."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Fix mock to support len() by adding __len__ method
            mock_yolo_result.boxes.__len__ = lambda self: 2

            # Mock track generator to return 3 frames with detections
            mock_frames = [
                (mock_video_frame.copy(), mock_yolo_result),
                (mock_video_frame.copy(), mock_yolo_result),
                (mock_video_frame.copy(), mock_yolo_result),
            ]

            with patch.object(tracker, "_track_generator", return_value=iter(mock_frames)):
                with patch.object(tracker, "_draw_tracks", side_effect=lambda f, r: f):
                    stats = tracker.process_video(temp_video_path, save=False)

                    assert stats["total_frames"] == 3
                    assert stats["total_detections"] == 6  # 2 detections per frame * 3 frames
                    assert stats["unique_track_ids"] == 2  # Track IDs 1 and 2
                    assert len(stats["processing_times"]) == 3
                    assert stats["avg_fps"] > 0

    def test_process_video_no_save(self, temp_video_path, mock_yolo_model):
        """Test process_video with save=False."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            with patch.object(tracker, "_track_generator", return_value=iter([])):
                stats = tracker.process_video(temp_video_path, save=False)

                assert stats["output_path"] is None

    def test_process_video_clears_track_history(self, temp_video_path, mock_yolo_model):
        """Test that track history is cleared at the start of video processing."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()
            tracker.track_history = {1: [(100, 100)], 2: [(200, 200)]}

            with patch.object(tracker, "_track_generator", return_value=iter([])):
                tracker.process_video(temp_video_path, save=False)

                assert tracker.track_history == {}

    def test_process_video_with_no_detections(self, temp_video_path, mock_yolo_model, mock_video_frame):
        """Test processing video with frames containing no detections."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Mock result with no boxes
            mock_result = Mock()
            mock_result.boxes = None

            mock_frames = [
                (mock_video_frame.copy(), mock_result),
                (mock_video_frame.copy(), mock_result),
            ]

            with patch.object(tracker, "_track_generator", return_value=iter(mock_frames)):
                with patch.object(tracker, "_draw_tracks", side_effect=lambda f, r: f):
                    stats = tracker.process_video(temp_video_path, save=False)

                    assert stats["total_frames"] == 2
                    assert stats["total_detections"] == 0
                    assert stats["unique_track_ids"] == 0

    def test_process_video_with_no_track_ids(self, temp_video_path, mock_yolo_model, mock_video_frame):
        """Test processing video with detections but no track IDs."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Mock result with boxes but no IDs
            mock_result = Mock()
            mock_result.boxes = Mock()
            mock_result.boxes.id = None
            mock_result.boxes.__len__ = lambda self: 2

            mock_frames = [(mock_video_frame.copy(), mock_result)]

            with patch.object(tracker, "_track_generator", return_value=iter(mock_frames)):
                with patch.object(tracker, "_draw_tracks", side_effect=lambda f, r: f):
                    stats = tracker.process_video(temp_video_path, save=False)

                    assert stats["total_frames"] == 1
                    assert stats["unique_track_ids"] == 0


class TestTrackGenerator:
    """Test _track_generator method."""

    def test_track_generator_calls_model_track(self, temp_video_path, mock_yolo_model):
        """Test that _track_generator calls model.track with correct parameters."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker(
                tracker_config="custom.yaml",
                conf_thresh=0.4,
                iou_thresh=0.6,
                device="cuda",
            )

            # Mock the model.track to return an empty list
            mock_yolo_model.track.return_value = []

            # Mock cv2.VideoCapture
            mock_cap = Mock()
            mock_cap.read.return_value = (False, None)
            mock_cap.release = Mock()

            with patch("cv2.VideoCapture", return_value=mock_cap):
                list(tracker._track_generator(temp_video_path))

                mock_yolo_model.track.assert_called_once_with(
                    source=str(temp_video_path),
                    tracker="custom.yaml",
                    classes=[0],
                    conf=0.4,
                    iou=0.6,
                    persist=True,
                    stream=True,
                    verbose=False,
                    device="cuda",
                )

    def test_track_generator_yields_frames_and_results(self, temp_video_path, mock_yolo_model, mock_video_frame):
        """Test that _track_generator yields correct frame and result pairs."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Mock results
            mock_result1 = Mock()
            mock_result2 = Mock()
            mock_yolo_model.track.return_value = [mock_result1, mock_result2]

            # Mock cv2.VideoCapture
            mock_cap = Mock()
            frames = [
                (True, mock_video_frame.copy()),
                (True, mock_video_frame.copy()),
                (False, None),
            ]
            mock_cap.read.side_effect = frames
            mock_cap.release = Mock()

            with patch("cv2.VideoCapture", return_value=mock_cap):
                results = list(tracker._track_generator(temp_video_path))

                assert len(results) == 2
                assert results[0][1] == mock_result1
                assert results[1][1] == mock_result2
                assert isinstance(results[0][0], np.ndarray)
                assert isinstance(results[1][0], np.ndarray)

    def test_track_generator_releases_capture(self, temp_video_path, mock_yolo_model):
        """Test that VideoCapture is properly released."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            mock_yolo_model.track.return_value = []

            mock_cap = Mock()
            mock_cap.read.return_value = (False, None)
            mock_cap.release = Mock()

            with patch("cv2.VideoCapture", return_value=mock_cap):
                list(tracker._track_generator(temp_video_path))

                mock_cap.release.assert_called_once()

    def test_track_generator_stops_on_read_failure(self, temp_video_path, mock_yolo_model):
        """Test that generator stops when video read fails."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Create many mock results but video should stop reading earlier
            mock_results = [Mock() for _ in range(10)]
            mock_yolo_model.track.return_value = mock_results

            mock_cap = Mock()
            # Only succeed on first read, then fail
            mock_cap.read.side_effect = [
                (True, np.zeros((480, 640, 3), dtype=np.uint8)),
                (False, None),
            ]
            mock_cap.release = Mock()

            with patch("cv2.VideoCapture", return_value=mock_cap):
                results = list(tracker._track_generator(temp_video_path))

                # Should only yield 1 result despite having 10 mock results
                assert len(results) == 1


class TestDrawTracks:
    """Test _draw_tracks method."""

    def test_draw_tracks_with_no_boxes(self, mock_yolo_model, mock_video_frame):
        """Test that _draw_tracks returns original frame when no boxes."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            mock_result = Mock()
            mock_result.boxes = None

            result = tracker._draw_tracks(mock_video_frame, mock_result)

            # Should return a copy of the original frame
            assert result.shape == mock_video_frame.shape
            assert np.array_equal(result, mock_video_frame)

    def test_draw_tracks_with_empty_boxes(self, mock_yolo_model, mock_video_frame):
        """Test that _draw_tracks returns original frame when boxes are empty."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            mock_result = Mock()
            mock_result.boxes = Mock()
            mock_result.boxes.__len__ = lambda self: 0

            result = tracker._draw_tracks(mock_video_frame, mock_result)

            assert result.shape == mock_video_frame.shape

    def test_draw_tracks_with_detections(self, mock_yolo_model, mock_video_frame):
        """Test that _draw_tracks correctly draws bounding boxes and labels."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Create mock result with boxes
            mock_result = Mock()
            mock_result.boxes = Mock()
            mock_result.boxes.__len__ = lambda self: 2

            # Mock box coordinates
            mock_result.boxes.xyxy = Mock()
            mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                [100, 100, 200, 300],
                [300, 150, 400, 350],
            ])

            # Mock confidence scores
            mock_result.boxes.conf = Mock()
            mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95, 0.87])

            # Mock track IDs
            mock_result.boxes.id = Mock()
            mock_result.boxes.id.cpu.return_value.numpy.return_value = np.array([1, 2])

            with patch.object(tracker, "_draw_trail"):
                result = tracker._draw_tracks(mock_video_frame, mock_result)

                # Verify that the frame was modified (not equal to original)
                assert not np.array_equal(result, mock_video_frame)
                assert result.shape == mock_video_frame.shape

    def test_draw_tracks_updates_track_history(self, mock_yolo_model, mock_video_frame):
        """Test that _draw_tracks updates track history correctly."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            mock_result = Mock()
            mock_result.boxes = Mock()
            mock_result.boxes.__len__ = lambda self: 1

            mock_result.boxes.xyxy = Mock()
            mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[100, 100, 200, 300]])

            mock_result.boxes.conf = Mock()
            mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95])

            mock_result.boxes.id = Mock()
            mock_result.boxes.id.cpu.return_value.numpy.return_value = np.array([1])

            with patch.object(tracker, "_draw_trail"):
                tracker._draw_tracks(mock_video_frame, mock_result)

                # Check that track history was updated
                assert 1 in tracker.track_history
                assert len(tracker.track_history[1]) == 1
                assert tracker.track_history[1][0] == (150, 200)  # Center of box

    def test_draw_tracks_limits_history_length(self, mock_yolo_model, mock_video_frame):
        """Test that track history is limited to max_history_length."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()
            tracker.max_history_length = 5

            # Pre-fill history with 5 points
            tracker.track_history[1] = [(i, i) for i in range(5)]

            mock_result = Mock()
            mock_result.boxes = Mock()
            mock_result.boxes.__len__ = lambda self: 1

            mock_result.boxes.xyxy = Mock()
            mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[100, 100, 200, 300]])

            mock_result.boxes.conf = Mock()
            mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95])

            mock_result.boxes.id = Mock()
            mock_result.boxes.id.cpu.return_value.numpy.return_value = np.array([1])

            with patch.object(tracker, "_draw_trail"):
                tracker._draw_tracks(mock_video_frame, mock_result)

                # History should still be limited to 5
                assert len(tracker.track_history[1]) == 5
                # First point should be removed
                assert tracker.track_history[1][0] == (1, 1)

    def test_draw_tracks_without_track_ids(self, mock_yolo_model, mock_video_frame):
        """Test _draw_tracks when no track IDs are available."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            mock_result = Mock()
            mock_result.boxes = Mock()
            mock_result.boxes.__len__ = lambda self: 2

            mock_result.boxes.xyxy = Mock()
            mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                [100, 100, 200, 300],
                [300, 150, 400, 350],
            ])

            mock_result.boxes.conf = Mock()
            mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95, 0.87])

            # No track IDs
            mock_result.boxes.id = None

            with patch.object(tracker, "_draw_trail"):
                result = tracker._draw_tracks(mock_video_frame, mock_result)

                # Should still draw boxes with indices 0, 1 as IDs
                assert 0 in tracker.track_history
                assert 1 in tracker.track_history


class TestDrawTrail:
    """Test _draw_trail method."""

    def test_draw_trail_no_history(self, mock_yolo_model, mock_video_frame):
        """Test that _draw_trail does nothing when track has no history."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            original = mock_video_frame.copy()
            tracker._draw_trail(mock_video_frame, track_id=999, color=(255, 0, 0))

            # Frame should be unchanged
            assert np.array_equal(mock_video_frame, original)

    def test_draw_trail_single_point(self, mock_yolo_model, mock_video_frame):
        """Test that _draw_trail does nothing with only one point."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()
            tracker.track_history[1] = [(100, 100)]

            original = mock_video_frame.copy()
            tracker._draw_trail(mock_video_frame, track_id=1, color=(255, 0, 0))

            # Frame should be unchanged
            assert np.array_equal(mock_video_frame, original)

    def test_draw_trail_multiple_points(self, mock_yolo_model, mock_video_frame):
        """Test that _draw_trail draws lines for multiple points."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()
            tracker.track_history[1] = [(100, 100), (110, 110), (120, 120)]

            original = mock_video_frame.copy()
            tracker._draw_trail(mock_video_frame, track_id=1, color=(255, 0, 0))

            # Frame should be modified
            assert not np.array_equal(mock_video_frame, original)


class TestGetColorPalette:
    """Test _get_color_palette method."""

    def test_get_color_palette_returns_list(self, mock_yolo_model):
        """Test that _get_color_palette returns a list of colors."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            colors = tracker._get_color_palette()

            assert isinstance(colors, list)
            assert len(colors) > 0

    def test_get_color_palette_returns_tuples(self, mock_yolo_model):
        """Test that each color is a tuple of 3 integers."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            colors = tracker._get_color_palette()

            for color in colors:
                assert isinstance(color, tuple)
                assert len(color) == 3
                assert all(isinstance(c, int) for c in color)

    def test_get_color_palette_has_sufficient_colors(self, mock_yolo_model):
        """Test that palette has at least 10 distinct colors."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            colors = tracker._get_color_palette()

            assert len(colors) >= 10
            # Check that colors are distinct
            assert len(set(colors)) == len(colors)


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_video_handling(self, tmp_path, mock_yolo_model):
        """Test handling of empty video file."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Create an empty video file (0 frames)
            empty_video = tmp_path / "empty.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(empty_video), fourcc, 30.0, (640, 480))
            out.release()

            mock_yolo_model.track.return_value = []

            stats = tracker.process_video(empty_video, save=False)

            assert stats["total_frames"] == 0
            assert stats["total_detections"] == 0
            assert stats["unique_track_ids"] == 0

    def test_video_with_no_detections_entire_video(self, temp_video_path, mock_yolo_model, mock_video_frame):
        """Test processing a video where no persons are detected in any frame."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Mock empty results for all frames
            empty_result = Mock()
            empty_result.boxes = None

            mock_frames = [(mock_video_frame.copy(), empty_result) for _ in range(5)]

            with patch.object(tracker, "_track_generator", return_value=iter(mock_frames)):
                with patch.object(tracker, "_draw_tracks", side_effect=lambda f, r: f):
                    stats = tracker.process_video(temp_video_path, save=False)

                    assert stats["total_frames"] == 5
                    assert stats["total_detections"] == 0
                    assert stats["unique_track_ids"] == 0
                    assert stats["avg_fps"] > 0

    def test_path_object_handling(self, temp_video_path, mock_yolo_model):
        """Test that Path objects are handled correctly."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Test with Path object instead of string
            path_obj = Path(temp_video_path)

            with patch.object(tracker, "_track_generator", return_value=iter([])):
                stats = tracker.process_video(path_obj, save=False)

                assert stats is not None

    def test_track_id_overflow(self, mock_yolo_model, mock_video_frame):
        """Test handling of large track IDs."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Mock result with very large track ID
            mock_result = Mock()
            mock_result.boxes = Mock()
            mock_result.boxes.__len__ = lambda self: 1

            mock_result.boxes.xyxy = Mock()
            mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[100, 100, 200, 300]])

            mock_result.boxes.conf = Mock()
            mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95])

            mock_result.boxes.id = Mock()
            mock_result.boxes.id.cpu.return_value.numpy.return_value = np.array([999999])

            with patch.object(tracker, "_draw_trail"):
                result = tracker._draw_tracks(mock_video_frame, mock_result)

                # Should handle large IDs without error
                assert 999999 in tracker.track_history

    def test_concurrent_track_history_management(self, mock_yolo_model, mock_video_frame):
        """Test that track history is managed correctly with multiple tracks."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()
            tracker.max_history_length = 3

            # Process multiple frames with different tracks
            for frame_idx in range(5):
                mock_result = Mock()
                mock_result.boxes = Mock()
                mock_result.boxes.__len__ = lambda self: 2

                mock_result.boxes.xyxy = Mock()
                mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                    [100 + frame_idx * 10, 100, 200, 300],
                    [300 + frame_idx * 10, 150, 400, 350],
                ])

                mock_result.boxes.conf = Mock()
                mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95, 0.87])

                mock_result.boxes.id = Mock()
                mock_result.boxes.id.cpu.return_value.numpy.return_value = np.array([1, 2])

                with patch.object(tracker, "_draw_trail"):
                    tracker._draw_tracks(mock_video_frame, mock_result)

            # Each track should have exactly max_history_length points
            assert len(tracker.track_history[1]) == 3
            assert len(tracker.track_history[2]) == 3
