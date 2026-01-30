"""Unit tests for the benchmark module."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import numpy as np
import pytest

from src.benchmark import BenchmarkResult, Benchmarker, run_benchmark


class TestBenchmarkResult:
    """Test suite for BenchmarkResult dataclass."""

    def test_initialization(self):
        """Test BenchmarkResult initialization."""
        result = BenchmarkResult(
            video_name="test.mp4",
            total_frames=100,
            total_time=10.0,
            avg_fps=30.0,
            min_fps=25.0,
            max_fps=35.0,
            avg_latency_ms=33.33,
            p95_latency_ms=40.0,
            p99_latency_ms=45.0,
            unique_track_ids=5,
            total_detections=150,
        )

        assert result.video_name == "test.mp4"
        assert result.total_frames == 100
        assert result.total_time == 10.0
        assert result.avg_fps == 30.0
        assert result.unique_track_ids == 5
        assert result.total_detections == 150
        assert result.frame_times == []

    def test_initialization_with_frame_times(self):
        """Test BenchmarkResult initialization with frame times."""
        frame_times = [0.033, 0.034, 0.032]
        result = BenchmarkResult(
            video_name="test.mp4",
            total_frames=3,
            total_time=0.099,
            avg_fps=30.0,
            min_fps=29.0,
            max_fps=31.0,
            avg_latency_ms=33.0,
            p95_latency_ms=34.0,
            p99_latency_ms=34.5,
            unique_track_ids=2,
            total_detections=6,
            frame_times=frame_times,
        )

        assert result.frame_times == frame_times
        assert len(result.frame_times) == 3

    def test_to_dict(self):
        """Test converting BenchmarkResult to dictionary."""
        result = BenchmarkResult(
            video_name="test.mp4",
            total_frames=100,
            total_time=10.12345,
            avg_fps=30.56789,
            min_fps=25.12345,
            max_fps=35.98765,
            avg_latency_ms=33.33333,
            p95_latency_ms=40.12345,
            p99_latency_ms=45.67890,
            unique_track_ids=5,
            total_detections=150,
        )

        result_dict = result.to_dict()

        # Check keys present
        assert "video_name" in result_dict
        assert "total_frames" in result_dict
        assert "total_time" in result_dict
        assert "avg_fps" in result_dict
        assert "unique_track_ids" in result_dict
        assert "total_detections" in result_dict

        # Check rounding to 2 decimal places
        assert result_dict["total_time"] == 10.12
        assert result_dict["avg_fps"] == 30.57
        assert result_dict["min_fps"] == 25.12
        assert result_dict["max_fps"] == 35.99
        assert result_dict["avg_latency_ms"] == 33.33
        assert result_dict["p95_latency_ms"] == 40.12
        assert result_dict["p99_latency_ms"] == 45.68

        # Frame times should not be in dict
        assert "frame_times" not in result_dict

    def test_str_representation(self):
        """Test string representation of BenchmarkResult."""
        result = BenchmarkResult(
            video_name="test_video.mp4",
            total_frames=100,
            total_time=10.0,
            avg_fps=30.0,
            min_fps=25.0,
            max_fps=35.0,
            avg_latency_ms=33.33,
            p95_latency_ms=40.0,
            p99_latency_ms=45.0,
            unique_track_ids=5,
            total_detections=150,
        )

        result_str = str(result)

        # Check key information is present
        assert "test_video.mp4" in result_str
        assert "100" in result_str  # total_frames
        assert "30.00" in result_str  # avg_fps
        assert "5" in result_str  # unique_track_ids
        assert "150" in result_str  # total_detections
        assert "Benchmark Results" in result_str


class TestBenchmarker:
    """Test suite for Benchmarker class."""

    def test_initialization_default(self):
        """Test Benchmarker initialization with defaults."""
        benchmarker = Benchmarker()
        assert benchmarker.warmup_frames == 10

    def test_initialization_custom_warmup(self):
        """Test Benchmarker initialization with custom warmup."""
        benchmarker = Benchmarker(warmup_frames=5)
        assert benchmarker.warmup_frames == 5

    def test_initialization_zero_warmup(self):
        """Test Benchmarker initialization with zero warmup."""
        benchmarker = Benchmarker(warmup_frames=0)
        assert benchmarker.warmup_frames == 0

    def test_run_video_not_found(self):
        """Test run method with non-existent video."""
        benchmarker = Benchmarker()
        mock_tracker = Mock()

        with pytest.raises(FileNotFoundError, match="Video not found"):
            benchmarker.run(mock_tracker, "/nonexistent/video.mp4")

    @pytest.mark.slow
    def test_run_success(self, temp_video_path):
        """Test successful benchmark run."""
        # Create mock tracker with proper generator
        mock_tracker = Mock()
        mock_tracker.track_history = {}

        # Create mock results
        mock_boxes = Mock()
        mock_boxes.xyxy = Mock()
        mock_boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[100, 100, 200, 300]])
        mock_boxes.id = Mock()
        mock_boxes.id.cpu.return_value.numpy.return_value = np.array([1])
        mock_boxes.__len__ = lambda self: 1

        mock_result = Mock()
        mock_result.boxes = mock_boxes

        # Create test frame
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Mock _track_generator to yield a few frames
        def mock_track_generator(video_path):
            for i in range(15):  # 15 frames (5 after warmup)
                yield test_frame, mock_result

        mock_tracker._track_generator = mock_track_generator
        mock_tracker._draw_tracks = Mock(return_value=test_frame)

        benchmarker = Benchmarker(warmup_frames=10)
        result = benchmarker.run(mock_tracker, temp_video_path)

        # Verify result
        assert isinstance(result, BenchmarkResult)
        assert result.video_name == temp_video_path.name
        assert result.total_frames == 30  # Total frames in video
        assert result.total_time > 0
        assert result.avg_fps > 0
        assert result.unique_track_ids >= 0
        assert result.total_detections >= 0

    @pytest.mark.slow
    def test_run_multiple_iterations(self, temp_video_path):
        """Test benchmark with multiple iterations."""
        mock_tracker = Mock()
        mock_tracker.track_history = {}

        # Create mock result
        mock_boxes = Mock()
        mock_boxes.xyxy = Mock()
        mock_boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[100, 100, 200, 300]])
        mock_boxes.id = Mock()
        mock_boxes.id.cpu.return_value.numpy.return_value = np.array([1])
        mock_boxes.__len__ = lambda self: 1

        mock_result = Mock()
        mock_result.boxes = mock_boxes

        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        def mock_track_generator(video_path):
            for i in range(15):
                yield test_frame, mock_result

        mock_tracker._track_generator = mock_track_generator
        mock_tracker._draw_tracks = Mock(return_value=test_frame)

        benchmarker = Benchmarker(warmup_frames=5)
        result = benchmarker.run(mock_tracker, temp_video_path, iterations=2)

        # Should process 2x the frames
        assert result.total_frames == 60  # 30 frames * 2 iterations

    def test_run_with_no_detections(self, temp_video_path):
        """Test benchmark with no detections."""
        mock_tracker = Mock()
        mock_tracker.track_history = {}

        # Mock result with no boxes
        mock_result = Mock()
        mock_result.boxes = None

        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        def mock_track_generator(video_path):
            for i in range(15):
                yield test_frame, mock_result

        mock_tracker._track_generator = mock_track_generator
        mock_tracker._draw_tracks = Mock(return_value=test_frame)

        benchmarker = Benchmarker(warmup_frames=5)
        result = benchmarker.run(mock_tracker, temp_video_path)

        assert result.unique_track_ids == 0
        assert result.total_detections == 0

    def test_run_warmup_frames_applied(self, temp_video_path):
        """Test that warmup frames are skipped correctly."""
        mock_tracker = Mock()
        mock_tracker.track_history = {}

        mock_result = Mock()
        mock_result.boxes = None

        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        frame_count = 0

        def mock_track_generator(video_path):
            nonlocal frame_count
            for i in range(20):
                frame_count += 1
                yield test_frame, mock_result

        mock_tracker._track_generator = mock_track_generator
        mock_tracker._draw_tracks = Mock(return_value=test_frame)

        benchmarker = Benchmarker(warmup_frames=10)
        result = benchmarker.run(mock_tracker, temp_video_path)

        # Should have frame times for frames after warmup
        assert len(result.frame_times) == 10  # 20 total - 10 warmup

    def test_compare_configs_single_config(self, temp_video_path):
        """Test compare_configs with a single configuration."""
        mock_tracker_class = Mock()
        mock_tracker_instance = Mock()
        mock_tracker_instance.track_history = {}

        # Mock result
        mock_result = Mock()
        mock_result.boxes = None

        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        def mock_track_generator(video_path):
            for i in range(15):
                yield test_frame, mock_result

        mock_tracker_instance._track_generator = mock_track_generator
        mock_tracker_instance._draw_tracks = Mock(return_value=test_frame)

        mock_tracker_class.return_value = mock_tracker_instance

        benchmarker = Benchmarker(warmup_frames=5)
        configs = [{"conf_thresh": 0.5}]

        results = benchmarker.compare_configs(mock_tracker_class, temp_video_path, configs)

        assert len(results) == 1
        assert isinstance(results[0], BenchmarkResult)
        mock_tracker_class.assert_called_once_with(conf_thresh=0.5)

    def test_compare_configs_multiple_configs(self, temp_video_path):
        """Test compare_configs with multiple configurations."""
        mock_tracker_class = Mock()

        def create_mock_tracker(**kwargs):
            mock_tracker = Mock()
            mock_tracker.track_history = {}
            mock_result = Mock()
            mock_result.boxes = None
            test_frame = np.zeros((480, 640, 3), dtype=np.uint8)

            def mock_track_generator(video_path):
                for i in range(15):
                    yield test_frame, mock_result

            mock_tracker._track_generator = mock_track_generator
            mock_tracker._draw_tracks = Mock(return_value=test_frame)
            return mock_tracker

        mock_tracker_class.side_effect = create_mock_tracker

        benchmarker = Benchmarker(warmup_frames=5)
        configs = [
            {"conf_thresh": 0.3},
            {"conf_thresh": 0.5},
            {"conf_thresh": 0.7},
        ]

        results = benchmarker.compare_configs(mock_tracker_class, temp_video_path, configs)

        assert len(results) == 3
        assert all(isinstance(r, BenchmarkResult) for r in results)
        assert mock_tracker_class.call_count == 3


class TestRunBenchmark:
    """Test suite for run_benchmark function."""

    def test_run_benchmark_default_videos(self):
        """Test run_benchmark with default video paths."""
        with patch("src.tracker.PersonTracker") as mock_tracker_class, \
             patch("src.benchmark.Benchmarker.run") as mock_run, \
             patch("src.benchmark.Path.exists", return_value=False):

            mock_tracker = Mock()
            mock_tracker_class.return_value = mock_tracker

            results = run_benchmark()

            # Default videos don't exist, so results should be empty
            assert results == []

    def test_run_benchmark_custom_videos(self, temp_video_path):
        """Test run_benchmark with custom video paths."""
        with patch("src.tracker.PersonTracker") as mock_tracker_class:
            mock_tracker = Mock()
            mock_tracker_class.return_value = mock_tracker

            # Create mock benchmark result
            mock_result = BenchmarkResult(
                video_name="test.mp4",
                total_frames=100,
                total_time=10.0,
                avg_fps=30.0,
                min_fps=25.0,
                max_fps=35.0,
                avg_latency_ms=33.33,
                p95_latency_ms=40.0,
                p99_latency_ms=45.0,
                unique_track_ids=5,
                total_detections=150,
            )

            with patch("src.benchmark.Benchmarker.run", return_value=mock_result):
                results = run_benchmark(video_paths=[str(temp_video_path)])

                assert len(results) == 1
                assert results[0]["video_name"] == "test.mp4"
                assert results[0]["avg_fps"] == 30.0

    def test_run_benchmark_with_output_file(self, temp_video_path, tmp_path):
        """Test run_benchmark with output file."""
        output_file = tmp_path / "benchmark_results.json"

        with patch("src.tracker.PersonTracker") as mock_tracker_class:
            mock_tracker = Mock()
            mock_tracker_class.return_value = mock_tracker

            mock_result = BenchmarkResult(
                video_name="test.mp4",
                total_frames=100,
                total_time=10.0,
                avg_fps=30.0,
                min_fps=25.0,
                max_fps=35.0,
                avg_latency_ms=33.33,
                p95_latency_ms=40.0,
                p99_latency_ms=45.0,
                unique_track_ids=5,
                total_detections=150,
            )

            with patch("src.benchmark.Benchmarker.run", return_value=mock_result):
                results = run_benchmark(
                    video_paths=[str(temp_video_path)],
                    output_file=str(output_file)
                )

                assert output_file.exists()

                # Verify JSON contents
                with open(output_file, "r") as f:
                    saved_results = json.load(f)

                assert len(saved_results) == 1
                assert saved_results[0]["video_name"] == "test.mp4"

    def test_run_benchmark_skip_missing_videos(self):
        """Test run_benchmark skips missing videos."""
        with patch("src.tracker.PersonTracker") as mock_tracker_class:
            mock_tracker = Mock()
            mock_tracker_class.return_value = mock_tracker

            results = run_benchmark(video_paths=[
                "/nonexistent/video1.mp4",
                "/nonexistent/video2.mp4",
            ])

            # All videos should be skipped
            assert results == []

    def test_run_benchmark_mixed_existing_missing(self, temp_video_path):
        """Test run_benchmark with mix of existing and missing videos."""
        with patch("src.tracker.PersonTracker") as mock_tracker_class:
            mock_tracker = Mock()
            mock_tracker_class.return_value = mock_tracker

            mock_result = BenchmarkResult(
                video_name="test.mp4",
                total_frames=100,
                total_time=10.0,
                avg_fps=30.0,
                min_fps=25.0,
                max_fps=35.0,
                avg_latency_ms=33.33,
                p95_latency_ms=40.0,
                p99_latency_ms=45.0,
                unique_track_ids=5,
                total_detections=150,
            )

            with patch("src.benchmark.Benchmarker.run", return_value=mock_result):
                results = run_benchmark(video_paths=[
                    str(temp_video_path),
                    "/nonexistent/video.mp4",
                ])

                # Only existing video should be processed
                assert len(results) == 1


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_benchmark_result_zero_values(self):
        """Test BenchmarkResult with zero values."""
        result = BenchmarkResult(
            video_name="empty.mp4",
            total_frames=0,
            total_time=0.0,
            avg_fps=0.0,
            min_fps=0.0,
            max_fps=0.0,
            avg_latency_ms=0.0,
            p95_latency_ms=0.0,
            p99_latency_ms=0.0,
            unique_track_ids=0,
            total_detections=0,
        )

        result_dict = result.to_dict()
        assert result_dict["total_frames"] == 0
        assert result_dict["avg_fps"] == 0.0
        assert result_dict["unique_track_ids"] == 0

    def test_benchmark_result_large_values(self):
        """Test BenchmarkResult with large values."""
        result = BenchmarkResult(
            video_name="long_video.mp4",
            total_frames=100000,
            total_time=3600.0,
            avg_fps=120.0,
            min_fps=100.0,
            max_fps=150.0,
            avg_latency_ms=8.33,
            p95_latency_ms=10.0,
            p99_latency_ms=12.0,
            unique_track_ids=500,
            total_detections=500000,
        )

        assert result.total_frames == 100000
        assert result.unique_track_ids == 500
        assert result.total_detections == 500000

    def test_benchmarker_large_warmup(self):
        """Test Benchmarker with very large warmup."""
        benchmarker = Benchmarker(warmup_frames=1000)
        assert benchmarker.warmup_frames == 1000

    def test_benchmark_result_special_characters_in_name(self):
        """Test BenchmarkResult with special characters in video name."""
        result = BenchmarkResult(
            video_name="test-video_123 (copy).mp4",
            total_frames=100,
            total_time=10.0,
            avg_fps=30.0,
            min_fps=25.0,
            max_fps=35.0,
            avg_latency_ms=33.33,
            p95_latency_ms=40.0,
            p99_latency_ms=45.0,
            unique_track_ids=5,
            total_detections=150,
        )

        assert result.video_name == "test-video_123 (copy).mp4"
        result_dict = result.to_dict()
        assert result_dict["video_name"] == "test-video_123 (copy).mp4"
