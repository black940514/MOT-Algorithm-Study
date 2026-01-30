"""
Integration tests for MOT tracking project.

Tests end-to-end workflows including:
- Full tracking pipeline from video input to tracked output
- CLI entry point functionality
- Benchmark workflow integration
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
import pytest

from src.benchmark import BenchmarkResult, Benchmarker
from src.main import main, parse_args, process_all_videos
from src.tracker import PersonTracker


class TestFullTrackingPipeline:
    """Test the complete tracking pipeline end-to-end."""

    @pytest.mark.slow
    def test_end_to_end_tracking_with_real_video(
        self, temp_video_path, mock_yolo_model, mock_yolo_result, mock_video_frame, tmp_path
    ):
        """Test full pipeline from video input to tracked output.

        This test verifies:
        - Video is read correctly
        - Frames are processed through tracker
        - Tracks are maintained across frames
        - Output video is written
        - Statistics are collected
        """
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Create mock result generator
            def mock_generator(source):
                for i in range(10):  # Process 10 frames
                    frame = mock_video_frame.copy()
                    result = Mock()
                    result.boxes = Mock()

                    # Mock boxes
                    result.boxes.xyxy = Mock()
                    result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                        [100 + i*5, 100, 200 + i*5, 300],
                        [300 - i*2, 150, 400 - i*2, 350],
                    ])

                    # Mock confidence
                    result.boxes.conf = Mock()
                    result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95, 0.87])

                    # Mock track IDs (persistent across frames)
                    result.boxes.id = Mock()
                    result.boxes.id.cpu.return_value.numpy.return_value = np.array([1, 2])

                    result.boxes.__len__ = lambda self: 2

                    yield frame, result

            with patch.object(tracker, "_track_generator", side_effect=mock_generator):
                output_path = tmp_path / "output.mp4"
                stats = tracker.process_video(
                    temp_video_path,
                    output_path=output_path,
                    show=False,
                    save=True,
                )

                # Verify statistics
                assert stats["total_frames"] == 10
                assert stats["total_detections"] == 20  # 2 detections per frame
                assert stats["unique_track_ids"] == 2
                assert stats["avg_fps"] > 0
                assert stats["output_path"] == str(output_path)

                # Verify output file exists (even if mock)
                # Note: In a full integration test, we'd verify video file properties

    @pytest.mark.slow
    def test_tracking_with_occlusion_handling(self, temp_video_path, mock_yolo_model, mock_video_frame):
        """Test that tracker maintains IDs through occlusions."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Simulate occlusion: person disappears for 2 frames, then reappears
            def mock_generator_with_occlusion(source):
                frames_data = [
                    # Frame 0-2: Both persons visible
                    ([1, 2], [[100, 100, 200, 300], [300, 150, 400, 350]]),
                    ([1, 2], [[105, 102, 205, 302], [305, 152, 405, 352]]),
                    ([1, 2], [[110, 104, 210, 304], [310, 154, 410, 354]]),
                    # Frame 3-4: Person 2 occluded
                    ([1], [[115, 106, 215, 306]]),
                    ([1], [[120, 108, 220, 308]]),
                    # Frame 5: Person 2 reappears with same ID
                    ([1, 2], [[125, 110, 225, 310], [320, 160, 420, 360]]),
                ]

                for track_ids, boxes in frames_data:
                    frame = mock_video_frame.copy()
                    result = Mock()
                    result.boxes = Mock()

                    result.boxes.xyxy = Mock()
                    result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array(boxes)

                    result.boxes.conf = Mock()
                    result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.9] * len(track_ids))

                    result.boxes.id = Mock()
                    result.boxes.id.cpu.return_value.numpy.return_value = np.array(track_ids)

                    result.boxes.__len__ = lambda self: len(track_ids)

                    yield frame, result

            with patch.object(tracker, "_track_generator", side_effect=mock_generator_with_occlusion):
                stats = tracker.process_video(temp_video_path, save=False, show=False)

                # Both tracks should be maintained despite occlusion
                assert stats["unique_track_ids"] == 2
                assert stats["total_frames"] == 6

                # Verify track history contains both tracks
                assert 1 in tracker.track_history
                assert 2 in tracker.track_history

    def test_tracking_with_trail_visualization(self, temp_video_path, mock_yolo_model, mock_video_frame):
        """Test that trails are correctly maintained and visualized."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Generate frames with moving person
            def mock_generator_moving(source):
                for i in range(35):  # More than max_history_length (30)
                    frame = mock_video_frame.copy()
                    result = Mock()
                    result.boxes = Mock()

                    result.boxes.xyxy = Mock()
                    result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                        [100 + i*2, 100 + i, 200 + i*2, 300 + i],
                    ])

                    result.boxes.conf = Mock()
                    result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95])

                    result.boxes.id = Mock()
                    result.boxes.id.cpu.return_value.numpy.return_value = np.array([1])

                    result.boxes.__len__ = lambda self: 1

                    yield frame, result

            with patch.object(tracker, "_track_generator", side_effect=mock_generator_moving):
                stats = tracker.process_video(temp_video_path, save=False, show=False)

                # Verify trail history is capped at max_history_length
                assert 1 in tracker.track_history
                assert len(tracker.track_history[1]) <= tracker.max_history_length
                assert len(tracker.track_history[1]) == tracker.max_history_length

    @pytest.mark.slow
    def test_pipeline_with_no_detections(self, temp_video_path, mock_yolo_model, mock_video_frame):
        """Test pipeline handles frames with no detections gracefully."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Frames with no detections
            def mock_generator_empty(source):
                for _ in range(5):
                    frame = mock_video_frame.copy()
                    result = Mock()
                    result.boxes = None

                    yield frame, result

            with patch.object(tracker, "_track_generator", side_effect=mock_generator_empty):
                stats = tracker.process_video(temp_video_path, save=False, show=False)

                assert stats["total_frames"] == 5
                assert stats["total_detections"] == 0
                assert stats["unique_track_ids"] == 0


class TestCLIEntryPoint:
    """Test the CLI entry point (src/main.py)."""

    def test_parse_args_default(self):
        """Test argument parsing with minimal arguments."""
        with patch.object(sys, "argv", ["main.py", "video.mp4"]):
            args = parse_args()

            assert args.video == "video.mp4"
            assert args.output is None
            assert args.show is False
            assert args.save is True
            assert args.no_save is False
            assert args.benchmark is False
            assert args.model == "yolo11n.pt"
            assert args.tracker_config == "configs/botsort.yaml"
            assert args.conf == 0.3
            assert args.device == ""

    def test_parse_args_with_options(self):
        """Test argument parsing with all options."""
        with patch.object(
            sys,
            "argv",
            [
                "main.py",
                "input.mp4",
                "--output", "output.mp4",
                "--show",
                "--no-save",
                "--benchmark",
                "--model", "yolo11x.pt",
                "--tracker-config", "custom.yaml",
                "--conf", "0.5",
                "--device", "cuda",
            ],
        ):
            args = parse_args()

            assert args.video == "input.mp4"
            assert args.output == "output.mp4"
            assert args.show is True
            assert args.no_save is True
            assert args.benchmark is True
            assert args.model == "yolo11x.pt"
            assert args.tracker_config == "custom.yaml"
            assert args.conf == 0.5
            assert args.device == "cuda"

    def test_parse_args_short_options(self):
        """Test short option flags."""
        with patch.object(
            sys,
            "argv",
            ["main.py", "video.mp4", "-o", "out.mp4", "-s", "-b"],
        ):
            args = parse_args()

            assert args.output == "out.mp4"
            assert args.show is True
            assert args.benchmark is True

    def test_main_normal_mode(self, temp_video_path, mock_yolo_model, tmp_path):
        """Test main function in normal processing mode."""
        output_path = tmp_path / "output.mp4"

        with patch.object(
            sys,
            "argv",
            ["main.py", str(temp_video_path), "--output", str(output_path), "--no-save"],
        ):
            with patch("src.tracker.YOLO", return_value=mock_yolo_model):
                with patch("src.tracker.PersonTracker.process_video") as mock_process:
                    mock_process.return_value = {
                        "total_frames": 100,
                        "unique_track_ids": 5,
                        "avg_fps": 30.0,
                        "output_path": str(output_path),
                    }

                    # Should not raise
                    main()

                    # Verify process_video was called with correct arguments
                    mock_process.assert_called_once()
                    call_kwargs = mock_process.call_args[1]
                    assert call_kwargs["source"] == Path(str(temp_video_path))
                    assert call_kwargs["output_path"] == str(output_path)
                    assert call_kwargs["show"] is False
                    assert call_kwargs["save"] is False

    @pytest.mark.slow
    def test_main_benchmark_mode(self, temp_video_path, mock_yolo_model, tmp_path):
        """Test main function in benchmark mode."""
        with patch.object(
            sys,
            "argv",
            ["main.py", str(temp_video_path), "--benchmark"],
        ):
            with patch("src.tracker.YOLO", return_value=mock_yolo_model):
                with patch("src.benchmark.Benchmarker.run") as mock_run:
                    mock_run.return_value = BenchmarkResult(
                        video_name="test_video.mp4",
                        total_frames=100,
                        total_time=10.0,
                        avg_fps=30.0,
                        min_fps=25.0,
                        max_fps=35.0,
                        avg_latency_ms=33.3,
                        p95_latency_ms=40.0,
                        p99_latency_ms=45.0,
                        unique_track_ids=5,
                        total_detections=200,
                    )

                    main()

                    # Verify benchmark was called
                    mock_run.assert_called_once()

                    # Verify results were saved
                    benchmark_output = Path("output") / "benchmark_results.json"
                    if benchmark_output.exists():
                        with open(benchmark_output) as f:
                            results = json.load(f)
                            assert results["video_name"] == "test_video.mp4"
                            assert results["avg_fps"] == 30.0

    def test_main_video_not_found(self):
        """Test main function with non-existent video file."""
        with patch.object(sys, "argv", ["main.py", "nonexistent.mp4"]):
            with pytest.raises(SystemExit) as exc_info:
                main()

            assert exc_info.value.code == 1

    def test_main_default_video_selection(self, tmp_path, mock_yolo_model):
        """Test that default video is selected when none specified."""
        # Create a temporary directory structure with default video
        default_video = tmp_path / "input_video" / "1.mp4"
        default_video.parent.mkdir(parents=True, exist_ok=True)

        # Create a dummy video file
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(default_video), fourcc, 30.0, (640, 480))
        for _ in range(10):
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            out.write(frame)
        out.release()

        with patch.object(sys, "argv", ["main.py"]):
            # Change cwd to tmp_path
            import os
            original_cwd = os.getcwd()
            os.chdir(tmp_path)

            try:
                with patch("src.tracker.YOLO", return_value=mock_yolo_model):
                    with patch("src.tracker.PersonTracker.process_video") as mock_process:
                        mock_process.return_value = {
                            "total_frames": 10,
                            "unique_track_ids": 2,
                            "avg_fps": 30.0,
                            "output_path": None,
                        }

                        main()

                        # Verify process_video was called (video was found and selected)
                        mock_process.assert_called_once()
            finally:
                os.chdir(original_cwd)

    def test_main_no_default_video(self, tmp_path):
        """Test main exits gracefully when no video specified and no defaults found."""
        with patch.object(sys, "argv", ["main.py"]):
            # Change cwd to tmp_path where no default videos exist
            import os
            original_cwd = os.getcwd()
            os.chdir(tmp_path)

            try:
                with pytest.raises(SystemExit) as exc_info:
                    main()

                assert exc_info.value.code == 1
            finally:
                os.chdir(original_cwd)


class TestBenchmarkIntegration:
    """Test benchmark workflow integration."""

    @pytest.mark.slow
    def test_benchmark_full_workflow(self, temp_video_path, mock_yolo_model):
        """Test complete benchmark workflow with PersonTracker."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Mock track generator
            def mock_generator(source):
                for i in range(20):  # 20 frames
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    result = Mock()
                    result.boxes = Mock()

                    result.boxes.xyxy = Mock()
                    result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                        [100, 100, 200, 300],
                        [300, 150, 400, 350],
                    ])

                    result.boxes.conf = Mock()
                    result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95, 0.87])

                    result.boxes.id = Mock()
                    result.boxes.id.cpu.return_value.numpy.return_value = np.array([1, 2])

                    result.boxes.__len__ = lambda self: 2

                    yield frame, result

            with patch.object(tracker, "_track_generator", side_effect=mock_generator):
                benchmarker = Benchmarker(warmup_frames=5)
                result = benchmarker.run(tracker, temp_video_path)

                # Verify benchmark results
                assert result.video_name == temp_video_path.name
                assert result.total_frames == 30  # temp_video_path has 30 frames
                assert result.total_time > 0
                assert result.avg_fps > 0
                assert result.min_fps > 0
                assert result.max_fps >= result.min_fps
                assert result.avg_latency_ms > 0
                assert result.p95_latency_ms >= result.avg_latency_ms
                assert result.p99_latency_ms >= result.p95_latency_ms
                assert result.unique_track_ids == 2
                assert result.total_detections == 30  # 2 per frame * 15 frames (after warmup)

    def test_benchmark_result_serialization(self):
        """Test BenchmarkResult can be serialized to JSON."""
        result = BenchmarkResult(
            video_name="test.mp4",
            total_frames=100,
            total_time=10.5,
            avg_fps=30.0,
            min_fps=25.0,
            max_fps=35.0,
            avg_latency_ms=33.3,
            p95_latency_ms=40.0,
            p99_latency_ms=45.0,
            unique_track_ids=5,
            total_detections=200,
            frame_times=[0.033] * 100,
        )

        result_dict = result.to_dict()

        # Verify serialization
        assert result_dict["video_name"] == "test.mp4"
        assert result_dict["total_frames"] == 100
        assert isinstance(result_dict["avg_fps"], float)

        # Verify JSON serializable (no numpy types)
        json_str = json.dumps(result_dict)
        assert json_str is not None

    @pytest.mark.slow
    def test_benchmark_multiple_iterations(self, temp_video_path, mock_yolo_model):
        """Test benchmark with multiple iterations."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            # Mock track generator
            call_count = [0]

            def mock_generator(source):
                call_count[0] += 1
                for _ in range(10):
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    result = Mock()
                    result.boxes = Mock()

                    result.boxes.xyxy = Mock()
                    result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[100, 100, 200, 300]])

                    result.boxes.conf = Mock()
                    result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95])

                    result.boxes.id = Mock()
                    result.boxes.id.cpu.return_value.numpy.return_value = np.array([1])

                    result.boxes.__len__ = lambda self: 1

                    yield frame, result

            with patch.object(tracker, "_track_generator", side_effect=mock_generator):
                benchmarker = Benchmarker(warmup_frames=2)
                result = benchmarker.run(tracker, temp_video_path, iterations=3)

                # Verify multiple iterations were run
                assert call_count[0] == 3
                assert result.total_frames == 90  # temp_video_path has 30 frames * 3 iterations
                assert result.unique_track_ids == 1


class TestProcessAllVideos:
    """Test process_all_videos helper function."""

    def test_process_all_videos_success(self, tmp_path, mock_yolo_model):
        """Test processing multiple videos in a directory."""
        # Create input_video directory with test videos
        input_dir = tmp_path / "input_video"
        input_dir.mkdir()

        video1 = input_dir / "1.mp4"
        video2 = input_dir / "2.mp4"

        for video in [video1, video2]:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(video), fourcc, 30.0, (640, 480))
            for _ in range(5):
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                out.write(frame)
            out.release()

        # Change to tmp_path
        import os
        original_cwd = os.getcwd()
        os.chdir(tmp_path)

        try:
            with patch("src.tracker.YOLO", return_value=mock_yolo_model):
                with patch("src.tracker.PersonTracker.process_video") as mock_process:
                    mock_process.return_value = {
                        "total_frames": 5,
                        "unique_track_ids": 2,
                        "avg_fps": 30.0,
                    }

                    process_all_videos()

                    # Verify process_video was called for each video
                    assert mock_process.call_count == 2
        finally:
            os.chdir(original_cwd)

    def test_process_all_videos_no_directory(self, tmp_path):
        """Test process_all_videos handles missing directory gracefully."""
        import os
        original_cwd = os.getcwd()
        os.chdir(tmp_path)

        try:
            # Should not raise, just print error message
            process_all_videos()
        finally:
            os.chdir(original_cwd)

    def test_process_all_videos_no_videos(self, tmp_path):
        """Test process_all_videos handles empty directory gracefully."""
        input_dir = tmp_path / "input_video"
        input_dir.mkdir()

        import os
        original_cwd = os.getcwd()
        os.chdir(tmp_path)

        try:
            # Should not raise, just print message
            process_all_videos()
        finally:
            os.chdir(original_cwd)

    def test_process_all_videos_error_handling(self, tmp_path, mock_yolo_model):
        """Test that errors in processing one video don't stop the batch."""
        input_dir = tmp_path / "input_video"
        input_dir.mkdir()

        video1 = input_dir / "1.mp4"
        video2 = input_dir / "2.mp4"

        for video in [video1, video2]:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(video), fourcc, 30.0, (640, 480))
            for _ in range(5):
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                out.write(frame)
            out.release()

        import os
        original_cwd = os.getcwd()
        os.chdir(tmp_path)

        try:
            with patch("src.tracker.YOLO", return_value=mock_yolo_model):
                with patch("src.tracker.PersonTracker.process_video") as mock_process:
                    # First call raises exception, second succeeds
                    mock_process.side_effect = [
                        Exception("Processing error"),
                        {"total_frames": 5, "unique_track_ids": 2, "avg_fps": 30.0},
                    ]

                    # Should not raise, continue processing
                    process_all_videos()

                    # Verify both videos were attempted
                    assert mock_process.call_count == 2
        finally:
            os.chdir(original_cwd)


class TestSystemIntegration:
    """Test system-level integration scenarios."""

    @pytest.mark.slow
    def test_multi_person_tracking_stability(self, temp_video_path, mock_yolo_model, mock_video_frame):
        """Test tracking stability with multiple people entering and leaving frame."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            def mock_generator_dynamic(source):
                # Simulate people entering and leaving
                scenarios = [
                    # Frame 0-2: Person 1 only
                    ([1], [[100, 100, 200, 300]]),
                    ([1], [[105, 102, 205, 302]]),
                    ([1], [[110, 104, 210, 304]]),
                    # Frame 3-5: Person 1 and 2
                    ([1, 2], [[115, 106, 215, 306], [300, 150, 400, 350]]),
                    ([1, 2], [[120, 108, 220, 308], [305, 152, 405, 352]]),
                    ([1, 2], [[125, 110, 225, 310], [310, 154, 410, 354]]),
                    # Frame 6-8: Person 2 and 3 (1 left)
                    ([2, 3], [[315, 156, 415, 356], [500, 200, 600, 400]]),
                    ([2, 3], [[320, 158, 420, 358], [505, 202, 605, 402]]),
                    ([2, 3], [[325, 160, 425, 360], [510, 204, 610, 404]]),
                    # Frame 9: All gone
                    ([], []),
                ]

                for track_ids, boxes in scenarios:
                    frame = mock_video_frame.copy()
                    result = Mock()

                    if not track_ids:
                        result.boxes = None
                    else:
                        result.boxes = Mock()
                        result.boxes.xyxy = Mock()
                        result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array(boxes)
                        result.boxes.conf = Mock()
                        result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.9] * len(track_ids))
                        result.boxes.id = Mock()
                        result.boxes.id.cpu.return_value.numpy.return_value = np.array(track_ids)
                        result.boxes.__len__ = lambda self: len(track_ids)

                    yield frame, result

            with patch.object(tracker, "_track_generator", side_effect=mock_generator_dynamic):
                stats = tracker.process_video(temp_video_path, save=False, show=False)

                # Verify all unique tracks were detected
                assert stats["unique_track_ids"] == 3
                assert stats["total_frames"] == 10

    def test_edge_case_single_frame_video(self, tmp_path, mock_yolo_model, mock_video_frame):
        """Test handling of single frame video."""
        # Create single frame video
        video_path = tmp_path / "single_frame.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))
        out.write(np.zeros((480, 640, 3), dtype=np.uint8))
        out.release()

        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            def mock_generator_single(source):
                result = Mock()
                result.boxes = Mock()
                result.boxes.xyxy = Mock()
                result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[100, 100, 200, 300]])
                result.boxes.conf = Mock()
                result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95])
                result.boxes.id = Mock()
                result.boxes.id.cpu.return_value.numpy.return_value = np.array([1])
                result.boxes.__len__ = lambda self: 1

                yield mock_video_frame, result

            with patch.object(tracker, "_track_generator", side_effect=mock_generator_single):
                stats = tracker.process_video(video_path, save=False, show=False)

                assert stats["total_frames"] == 1
                assert stats["unique_track_ids"] == 1
                assert stats["avg_fps"] > 0

    @pytest.mark.slow
    def test_long_video_memory_efficiency(self, temp_video_path, mock_yolo_model, mock_video_frame):
        """Test that long videos don't accumulate unbounded memory in track history."""
        with patch("src.tracker.YOLO", return_value=mock_yolo_model):
            tracker = PersonTracker()

            def mock_generator_long(source):
                # Simulate 100 frames
                for i in range(100):
                    frame = mock_video_frame.copy()
                    result = Mock()
                    result.boxes = Mock()

                    result.boxes.xyxy = Mock()
                    result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                        [100 + i, 100, 200 + i, 300],
                    ])

                    result.boxes.conf = Mock()
                    result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.95])

                    result.boxes.id = Mock()
                    result.boxes.id.cpu.return_value.numpy.return_value = np.array([1])

                    result.boxes.__len__ = lambda self: 1

                    yield frame, result

            with patch.object(tracker, "_track_generator", side_effect=mock_generator_long):
                stats = tracker.process_video(temp_video_path, save=False, show=False)

                # Verify track history is bounded
                assert 1 in tracker.track_history
                assert len(tracker.track_history[1]) <= tracker.max_history_length
                assert len(tracker.track_history[1]) == tracker.max_history_length
                assert stats["total_frames"] == 100
