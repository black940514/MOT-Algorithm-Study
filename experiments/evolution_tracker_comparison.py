#!/usr/bin/env python3
"""
Object Tracking Algorithm Evolution Comparison.

Compares tracking algorithms in their historical evolution order:
1. SORT (2016) - Kalman Filter + Hungarian
2. DeepSORT/StrongSORT (2017/2023) - + ReID Features
3. ByteTrack (2021) - Low-confidence detection utilization
4. OC-SORT (2022) - Observation-Centric approach
5. FairMOT (2020) - Joint Detection + ReID
6. Deep OC-SORT (2023) - Adaptive ReID
7. BoT-SORT (2022) - CMC + ReID + Bag of Tricks

Usage:
    python experiments/evolution_tracker_comparison.py --video input_video/2.mp4
    python experiments/evolution_tracker_comparison.py --video input_video/2.mp4 --trackers sort,bytetrack,botsort
    python experiments/evolution_tracker_comparison.py --help
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np


@dataclass
class EvolutionResult:
    """Comprehensive tracker evaluation result."""

    tracker_name: str
    tracker_type: Literal["motion_only", "motion_reid", "joint_det_reid"]
    tracker_year: int
    video_name: str

    # Frame statistics
    total_frames: int
    processed_frames: int

    # ID metrics
    unique_track_ids: int
    id_switch_estimate: int
    id_fragmentation_score: float

    # Track quality
    avg_track_length: float
    max_track_length: int
    track_continuity: float
    track_survival_rate: float
    coverage_rate: float

    # Performance
    avg_fps: float
    latency_stats: dict = field(default_factory=dict)

    # Raw data
    processing_times: list = field(default_factory=list)
    track_lengths: list = field(default_factory=list)

    def to_dict(self) -> dict:
        times = np.array(self.processing_times) if self.processing_times else np.array([1.0])
        return {
            "tracker_info": {
                "name": self.tracker_name,
                "type": self.tracker_type,
                "year": self.tracker_year,
            },
            "video": self.video_name,
            "id_metrics": {
                "unique_ids": self.unique_track_ids,
                "id_switches_estimate": self.id_switch_estimate,
                "fragmentation_score": round(self.id_fragmentation_score, 4),
            },
            "track_quality": {
                "avg_length_frames": round(self.avg_track_length, 2),
                "max_length_frames": self.max_track_length,
                "continuity": round(self.track_continuity, 4),
                "survival_rate_30f": round(self.track_survival_rate, 4),
                "coverage_rate": round(self.coverage_rate, 2),
            },
            "performance": {
                "avg_fps": round(self.avg_fps, 2),
                "latency_mean_ms": round(float(np.mean(times)) * 1000, 2),
                "latency_p50_ms": round(float(np.percentile(times, 50)) * 1000, 2),
                "latency_p95_ms": round(float(np.percentile(times, 95)) * 1000, 2),
                "latency_p99_ms": round(float(np.percentile(times, 99)) * 1000, 2),
            },
            "frames": {
                "total": self.total_frames,
                "processed": self.processed_frames,
            },
        }


class EvolutionTrackerComparison:
    """
    Multi-tracker comparison framework following evolution order.

    Supports:
    - Custom trackers (SORT)
    - BoxMOT trackers (ByteTrack, OC-SORT, StrongSORT, DeepOCSORT, HybridSORT)
    - Ultralytics trackers (BoT-SORT)
    - FairMOT wrapper
    """

    TRACKER_REGISTRY = {
        # Stage 1: Pure motion-based
        "sort": {
            "library": "custom",
            "type": "motion_only",
            "year": 2016,
            "description": "Kalman Filter + Hungarian Algorithm",
        },
        "bytetrack": {
            "library": "boxmot",
            "class": "bytetrack",
            "type": "motion_only",
            "year": 2021,
            "needs_reid": False,
            "description": "Low-confidence detection utilization",
        },
        "ocsort": {
            "library": "boxmot",
            "class": "ocsort",
            "type": "motion_only",
            "year": 2022,
            "needs_reid": False,
            "description": "Observation-Centric SORT",
        },
        # Stage 2: Motion + ReID
        "strongsort": {
            "library": "boxmot",
            "class": "strongsort",
            "type": "motion_reid",
            "year": 2023,
            "needs_reid": True,
            "description": "DeepSORT evolution with stronger features",
        },
        "deepocsort": {
            "library": "boxmot",
            "class": "deepocsort",
            "type": "motion_reid",
            "year": 2023,
            "needs_reid": True,
            "description": "OC-SORT + Adaptive ReID",
        },
        "botsort": {
            "library": "ultralytics",
            "config": "configs/botsort.yaml",
            "type": "motion_reid",
            "year": 2022,
            "description": "Camera Motion Compensation + ReID",
        },
        "hybridsort": {
            "library": "boxmot",
            "class": "hybridsort",
            "type": "motion_reid",
            "year": 2023,
            "needs_reid": True,
            "description": "Hybrid motion and appearance",
        },
        # Stage 3: Joint Detection + ReID
        "fairmot": {
            "library": "fairmot",
            "type": "joint_det_reid",
            "year": 2020,
            "description": "Joint Detection + ReID (CenterNet)",
        },
    }

    EVOLUTION_ORDER = [
        "sort",
        "bytetrack",
        "ocsort",
        "strongsort",
        "fairmot",
        "deepocsort",
        "botsort",
    ]

    TRACKER_COLORS = {
        "sort": (128, 128, 128),       # Gray
        "bytetrack": (255, 0, 0),      # Blue
        "ocsort": (0, 165, 255),       # Orange
        "strongsort": (255, 0, 255),   # Magenta
        "fairmot": (0, 255, 255),      # Yellow
        "deepocsort": (255, 128, 0),   # Light Blue
        "botsort": (0, 255, 0),        # Green
        "hybridsort": (128, 0, 255),   # Purple
    }

    def __init__(
        self,
        video_path: str,
        model_path: str = "yolo11n.pt",
        reid_weights: str = "osnet_x0_25_msmt17.pt",
        output_dir: str = "experiments/results/evolution",
        expected_persons: int = 5,
        save_videos: bool = False,
    ):
        self.video_path = Path(video_path)
        self.model_path = model_path
        self.reid_weights = Path(reid_weights)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.expected_persons = expected_persons
        self.save_videos = save_videos

        # Video info
        cap = cv2.VideoCapture(str(self.video_path))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        # Video output
        self.video_output_dir = self.output_dir / "videos"
        if save_videos:
            self.video_output_dir.mkdir(parents=True, exist_ok=True)

    def _compute_metrics(
        self,
        tracker_name: str,
        config: dict,
        track_history: dict[int, list[int]],
        detections_per_frame: list[int],
        processing_times: list[float],
        iterations: int,
    ) -> EvolutionResult:
        """Compute comprehensive metrics from collected data."""

        unique_ids = len(track_history)
        id_switch_estimate = max(0, unique_ids - self.expected_persons)
        fragmentation = (
            (unique_ids - self.expected_persons) / max(unique_ids, 1)
            if unique_ids > 0
            else 0
        )

        track_lengths = [len(frames) for frames in track_history.values()] if track_history else [0]
        avg_track_length = np.mean(track_lengths) if track_lengths else 0
        max_track_length = max(track_lengths) if track_lengths else 0

        long_tracks = sum(1 for length in track_lengths if length > 30)
        survival_rate = long_tracks / max(len(track_lengths), 1)

        sorted_lengths = sorted(track_lengths, reverse=True)[: self.expected_persons]
        continuity = np.mean(sorted_lengths) / self.total_frames if sorted_lengths else 0

        coverage_rate = np.mean(detections_per_frame) if detections_per_frame else 0

        avg_fps = 1.0 / np.mean(processing_times) if processing_times else 0

        return EvolutionResult(
            tracker_name=tracker_name,
            tracker_type=config.get("type", "unknown"),
            tracker_year=config.get("year", 0),
            video_name=self.video_path.name,
            total_frames=self.total_frames,
            processed_frames=self.total_frames * iterations,
            unique_track_ids=unique_ids,
            id_switch_estimate=id_switch_estimate,
            id_fragmentation_score=max(0, fragmentation),
            avg_track_length=avg_track_length,
            max_track_length=max_track_length,
            track_continuity=continuity,
            track_survival_rate=survival_rate,
            coverage_rate=coverage_rate,
            avg_fps=avg_fps,
            processing_times=processing_times,
            track_lengths=track_lengths,
        )

    def _draw_tracks(
        self,
        frame: np.ndarray,
        tracks: np.ndarray,
        tracker_name: str,
        frame_num: int,
    ) -> np.ndarray:
        """Draw tracking results on frame."""
        color = self.TRACKER_COLORS.get(tracker_name, (0, 255, 0))
        annotated = frame.copy()

        cv2.putText(
            annotated,
            f"{tracker_name.upper()} | Frame {frame_num}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
        )

        for track in tracks:
            x1, y1, x2, y2 = map(int, track[:4])
            track_id = int(track[4])

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = f"ID:{track_id}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1 - h - 10), (x1 + w + 5, y1), color, -1)
            cv2.putText(
                annotated, label, (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )

        return annotated

    def _run_sort_tracker(
        self,
        tracker_name: str,
        config: dict,
        iterations: int = 3,
    ) -> EvolutionResult:
        """Run custom SORT tracker."""
        from ultralytics import YOLO

        from experiments.trackers.simple_sort import SORT

        all_times = []
        track_history: dict[int, list[int]] = defaultdict(list)
        detections_per_frame: list[int] = []

        video_writer = None
        if self.save_videos:
            output_path = self.video_output_dir / f"{self.video_path.stem}_{tracker_name}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(
                str(output_path), fourcc, self.fps, (self.width, self.height)
            )

        for i in range(iterations):
            print(f"  Iteration {i + 1}/{iterations}")
            is_last = (i == iterations - 1)

            model = YOLO(self.model_path)
            tracker = SORT(max_age=30, min_hits=3, iou_threshold=0.3)

            cap = cv2.VideoCapture(str(self.video_path))
            frame_num = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                start = time.perf_counter()

                results = model(frame, classes=[0], verbose=False)
                detections = results[0].boxes

                if detections is not None and len(detections) > 0:
                    dets = np.hstack([
                        detections.xyxy.cpu().numpy(),
                        detections.conf.cpu().numpy().reshape(-1, 1),
                    ])

                    tracks = tracker.update(dets, frame)

                    if len(tracks) > 0:
                        for track in tracks:
                            track_id = int(track[4])
                            track_history[track_id].append(frame_num)
                        detections_per_frame.append(len(tracks))

                        if video_writer and is_last:
                            annotated = self._draw_tracks(frame, tracks, tracker_name, frame_num)
                            video_writer.write(annotated)
                    else:
                        detections_per_frame.append(0)
                        if video_writer and is_last:
                            video_writer.write(frame)
                else:
                    detections_per_frame.append(0)
                    if video_writer and is_last:
                        video_writer.write(frame)

                elapsed = time.perf_counter() - start
                all_times.append(elapsed)
                frame_num += 1

            cap.release()

        if video_writer:
            video_writer.release()

        return self._compute_metrics(
            tracker_name, config, track_history, detections_per_frame, all_times, iterations
        )

    def _run_boxmot_tracker(
        self,
        tracker_name: str,
        config: dict,
        iterations: int = 3,
    ) -> EvolutionResult:
        """Run BoxMOT-based tracker."""
        try:
            from boxmot import TRACKERS, create_tracker
            from ultralytics import YOLO
        except ImportError:
            print(f"  BoxMOT not installed. Skipping {tracker_name}")
            return self._empty_result(tracker_name, config)

        all_times = []
        track_history: dict[int, list[int]] = defaultdict(list)
        detections_per_frame: list[int] = []

        video_writer = None
        if self.save_videos:
            output_path = self.video_output_dir / f"{self.video_path.stem}_{tracker_name}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(
                str(output_path), fourcc, self.fps, (self.width, self.height)
            )

        for i in range(iterations):
            print(f"  Iteration {i + 1}/{iterations}")
            is_last = (i == iterations - 1)

            model = YOLO(self.model_path)

            tracker_class = config["class"]
            if tracker_class.lower() not in TRACKERS:
                print(f"  Tracker {tracker_class} not found. Available: {TRACKERS}")
                break

            tracker_kwargs = {"tracker_type": tracker_class.lower()}
            if config.get("needs_reid"):
                tracker_kwargs["reid_weights"] = self.reid_weights

            tracker = create_tracker(**tracker_kwargs)

            cap = cv2.VideoCapture(str(self.video_path))
            frame_num = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                start = time.perf_counter()
                current_tracks = np.array([])

                try:
                    results = model(frame, classes=[0], verbose=False)
                    detections = results[0].boxes

                    if detections is not None and len(detections) > 0:
                        dets = np.ascontiguousarray(
                            np.hstack([
                                detections.xyxy.cpu().numpy(),
                                detections.conf.cpu().numpy().reshape(-1, 1),
                                detections.cls.cpu().numpy().reshape(-1, 1),
                            ]),
                            dtype=np.float64,
                        )

                        tracks = tracker.update(dets, frame)
                        current_tracks = tracks

                        if len(tracks) > 0:
                            for track in tracks:
                                track_id = int(track[4])
                                track_history[track_id].append(frame_num)
                            detections_per_frame.append(len(tracks))
                        else:
                            detections_per_frame.append(0)
                    else:
                        detections_per_frame.append(0)

                except Exception:
                    detections_per_frame.append(0)

                elapsed = time.perf_counter() - start
                all_times.append(elapsed)

                if video_writer and is_last:
                    if len(current_tracks) > 0:
                        annotated = self._draw_tracks(frame, current_tracks, tracker_name, frame_num)
                        video_writer.write(annotated)
                    else:
                        video_writer.write(frame)

                frame_num += 1

            cap.release()

        if video_writer:
            video_writer.release()

        return self._compute_metrics(
            tracker_name, config, track_history, detections_per_frame, all_times, iterations
        )

    def _run_ultralytics_tracker(
        self,
        tracker_name: str,
        config: dict,
        iterations: int = 3,
    ) -> EvolutionResult:
        """Run Ultralytics native tracker (BoT-SORT)."""
        from ultralytics import YOLO

        all_times = []
        track_history: dict[int, list[int]] = defaultdict(list)
        detections_per_frame: list[int] = []

        video_writer = None
        if self.save_videos:
            output_path = self.video_output_dir / f"{self.video_path.stem}_{tracker_name}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(
                str(output_path), fourcc, self.fps, (self.width, self.height)
            )

        for i in range(iterations):
            print(f"  Iteration {i + 1}/{iterations}")
            is_last = (i == iterations - 1)

            model = YOLO(self.model_path)

            results = model.track(
                source=str(self.video_path),
                tracker=config["config"],
                classes=[0],
                persist=True,
                stream=True,
                verbose=False,
            )

            frame_num = 0
            for result in results:
                if hasattr(result, "speed") and result.speed:
                    total_ms = sum(result.speed.values())
                    all_times.append(total_ms / 1000.0)

                if result.boxes is not None and result.boxes.id is not None:
                    ids = result.boxes.id.cpu().numpy().astype(int)

                    for track_id in ids:
                        track_history[track_id].append(frame_num)

                    detections_per_frame.append(len(ids))

                    if video_writer and is_last:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        tracks = np.hstack([boxes, ids.reshape(-1, 1)])
                        frame = result.orig_img
                        annotated = self._draw_tracks(frame, tracks, tracker_name, frame_num)
                        video_writer.write(annotated)
                else:
                    detections_per_frame.append(0)
                    if video_writer and is_last and result.orig_img is not None:
                        video_writer.write(result.orig_img)

                frame_num += 1

        if video_writer:
            video_writer.release()

        return self._compute_metrics(
            tracker_name, config, track_history, detections_per_frame, all_times, iterations
        )

    def _run_fairmot_tracker(
        self,
        tracker_name: str,
        config: dict,
        iterations: int = 3,
    ) -> EvolutionResult:
        """Run FairMOT tracker."""
        from experiments.trackers.fairmot_wrapper import get_fairmot_tracker

        tracker = get_fairmot_tracker()

        if not tracker.is_available():
            print(f"  FairMOT not available. Using HybridSORT as fallback.")
            return self._run_boxmot_tracker(
                "hybridsort",
                self.TRACKER_REGISTRY["hybridsort"],
                iterations,
            )

        all_times = []
        track_history: dict[int, list[int]] = defaultdict(list)
        detections_per_frame: list[int] = []

        video_writer = None
        if self.save_videos:
            output_path = self.video_output_dir / f"{self.video_path.stem}_{tracker_name}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(
                str(output_path), fourcc, self.fps, (self.width, self.height)
            )

        for i in range(iterations):
            print(f"  Iteration {i + 1}/{iterations}")
            is_last = (i == iterations - 1)

            tracker.reset()
            cap = cv2.VideoCapture(str(self.video_path))
            frame_num = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                start = time.perf_counter()

                # FairMOT does its own detection
                tracks = tracker.update(None, frame)

                elapsed = time.perf_counter() - start
                all_times.append(elapsed)

                if len(tracks) > 0:
                    for track in tracks:
                        track_id = int(track[4])
                        track_history[track_id].append(frame_num)
                    detections_per_frame.append(len(tracks))

                    if video_writer and is_last:
                        annotated = self._draw_tracks(frame, tracks, tracker_name, frame_num)
                        video_writer.write(annotated)
                else:
                    detections_per_frame.append(0)
                    if video_writer and is_last:
                        video_writer.write(frame)

                frame_num += 1

            cap.release()

        if video_writer:
            video_writer.release()

        return self._compute_metrics(
            tracker_name, config, track_history, detections_per_frame, all_times, iterations
        )

    def _empty_result(self, tracker_name: str, config: dict) -> EvolutionResult:
        """Return empty result for failed tracker."""
        return EvolutionResult(
            tracker_name=tracker_name,
            tracker_type=config.get("type", "unknown"),
            tracker_year=config.get("year", 0),
            video_name=self.video_path.name,
            total_frames=self.total_frames,
            processed_frames=0,
            unique_track_ids=0,
            id_switch_estimate=0,
            id_fragmentation_score=0,
            avg_track_length=0,
            max_track_length=0,
            track_continuity=0,
            track_survival_rate=0,
            coverage_rate=0,
            avg_fps=0,
        )

    def run_tracker(
        self,
        tracker_name: str,
        iterations: int = 3,
    ) -> EvolutionResult:
        """Run a single tracker."""
        if tracker_name not in self.TRACKER_REGISTRY:
            available = list(self.TRACKER_REGISTRY.keys())
            raise ValueError(f"Unknown tracker: {tracker_name}. Available: {available}")

        config = self.TRACKER_REGISTRY[tracker_name]
        print(f"\n>>> {tracker_name.upper()} ({config['year']}): {config['description']}")

        library = config.get("library", "")

        if library == "custom":
            return self._run_sort_tracker(tracker_name, config, iterations)
        elif library == "boxmot":
            return self._run_boxmot_tracker(tracker_name, config, iterations)
        elif library == "ultralytics":
            return self._run_ultralytics_tracker(tracker_name, config, iterations)
        elif library == "fairmot":
            return self._run_fairmot_tracker(tracker_name, config, iterations)
        else:
            print(f"  Unknown library: {library}")
            return self._empty_result(tracker_name, config)

    def compare_trackers(
        self,
        trackers: list[str] | None = None,
        iterations: int = 3,
    ) -> dict:
        """Run comparison for multiple trackers."""
        if trackers is None or trackers == ["all"]:
            trackers = self.EVOLUTION_ORDER

        print(f"\n{'=' * 70}")
        print("OBJECT TRACKING ALGORITHM EVOLUTION COMPARISON")
        print(f"{'=' * 70}")
        print(f"Video: {self.video_path.name} ({self.width}x{self.height})")
        print(f"Frames: {self.total_frames}, FPS: {self.fps:.1f}")
        print(f"Expected persons: {self.expected_persons}")
        print(f"Trackers: {', '.join(trackers)}")
        print(f"{'=' * 70}")

        results = {}

        for tracker_name in trackers:
            result = self.run_tracker(tracker_name, iterations)
            results[tracker_name] = result.to_dict()

            print(f"    Unique IDs: {result.unique_track_ids}")
            print(f"    ID Switches (est): {result.id_switch_estimate}")
            print(f"    Continuity: {result.track_continuity:.4f}")
            print(f"    FPS: {result.avg_fps:.1f}")

        # Save results
        output_file = self.output_dir / f"evolution_comparison_{self.video_path.stem}.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n Results saved to: {output_file}")

        return results


def print_evolution_table(results: dict) -> None:
    """Print formatted comparison table."""
    print("\n" + "=" * 100)
    print("TRACKER EVOLUTION COMPARISON RESULTS")
    print("=" * 100)

    headers = ["Tracker", "Year", "Type", "Unique IDs", "ID Sw", "Continuity", "FPS", "P95(ms)"]
    fmt = "{:<12} {:>6} {:>12} {:>10} {:>6} {:>10} {:>8} {:>10}"
    print(fmt.format(*headers))
    print("-" * 100)

    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1]["tracker_info"]["year"],
    )

    for tracker_name, r in sorted_results:
        info = r["tracker_info"]
        id_m = r["id_metrics"]
        track_q = r["track_quality"]
        perf = r["performance"]

        type_short = {
            "motion_only": "Motion",
            "motion_reid": "+ReID",
            "joint_det_reid": "Joint",
        }.get(info["type"], info["type"])

        row = [
            tracker_name,
            str(info["year"]),
            type_short,
            str(id_m["unique_ids"]),
            str(id_m["id_switches_estimate"]),
            f"{track_q['continuity']:.4f}",
            f"{perf['avg_fps']:.1f}",
            f"{perf['latency_p95_ms']:.1f}",
        ]
        print(fmt.format(*row))

    print("=" * 100)
    print("ID Sw = ID Switches (lower is better)")
    print("Continuity = Track Continuity (higher is better)")
    print("FPS = Processing Speed (higher is better)")


def print_ranking(results: dict, expected_persons: int) -> None:
    """Print ranking summary."""
    print("\n RANKING BY METRIC")
    print("-" * 60)

    tracker_names = list(results.keys())

    # ID Switches (lower is better)
    id_switches = {name: results[name]["id_metrics"]["id_switches_estimate"] for name in tracker_names}
    sorted_id = sorted(tracker_names, key=lambda x: id_switches[x])
    print(f"ID Switches (lower):    {' > '.join(sorted_id)}")

    # Continuity (higher is better)
    continuity = {name: results[name]["track_quality"]["continuity"] for name in tracker_names}
    sorted_cont = sorted(tracker_names, key=lambda x: continuity[x], reverse=True)
    print(f"Continuity (higher):    {' > '.join(sorted_cont)}")

    # FPS (higher is better)
    fps = {name: results[name]["performance"]["avg_fps"] for name in tracker_names}
    sorted_fps = sorted(tracker_names, key=lambda x: fps[x], reverse=True)
    print(f"FPS (higher):           {' > '.join(sorted_fps)}")

    # Composite score
    print("\n COMPOSITE SCORE (0.3*ID + 0.3*Continuity + 0.2*FPS + 0.2*Coverage)")
    print("-" * 60)

    scores = {}
    for name in tracker_names:
        r = results[name]

        # Normalize metrics
        max_switches = max(id_switches.values()) if id_switches.values() else 1
        id_score = 1 - (id_switches[name] / max(max_switches, 1))

        cont_score = continuity[name]

        fps_score = min(fps[name] / 30, 1.0)

        coverage = r["track_quality"]["coverage_rate"]
        coverage_diff = abs(coverage - expected_persons)
        coverage_score = 1 - (coverage_diff / expected_persons) if expected_persons > 0 else 0

        score = 0.3 * id_score + 0.3 * cont_score + 0.2 * fps_score + 0.2 * max(0, coverage_score)
        scores[name] = round(score, 4)

    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    medals = ["", "", "", "  "]
    for i, (name, score) in enumerate(sorted_scores):
        medal = medals[min(i, 3)]
        year = results[name]["tracker_info"]["year"]
        print(f"  {medal} {i + 1}. {name} ({year}): {score:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Object Tracking Algorithm Evolution Comparison",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python experiments/evolution_tracker_comparison.py --video input_video/2.mp4
  python experiments/evolution_tracker_comparison.py --video input_video/2.mp4 --trackers sort,bytetrack,botsort
  python experiments/evolution_tracker_comparison.py --video input_video/2.mp4 --trackers all --iterations 3
        """,
    )
    parser.add_argument("--video", type=str, required=True, help="Input video path")
    parser.add_argument(
        "--trackers",
        type=str,
        default="sort,bytetrack,ocsort,strongsort,deepocsort,botsort",
        help="Comma-separated tracker names or 'all'",
    )
    parser.add_argument("--iterations", type=int, default=3, help="Iterations per tracker")
    parser.add_argument("--expected-persons", type=int, default=5, help="Expected persons in video")
    parser.add_argument("--output", type=str, default="experiments/results/evolution", help="Output directory")
    parser.add_argument("--save-videos", action="store_true", help="Save annotated output videos")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO model path")

    args = parser.parse_args()

    if args.trackers.lower() == "all":
        trackers = EvolutionTrackerComparison.EVOLUTION_ORDER
    else:
        trackers = [t.strip() for t in args.trackers.split(",")]

    comparison = EvolutionTrackerComparison(
        video_path=args.video,
        model_path=args.model,
        output_dir=args.output,
        expected_persons=args.expected_persons,
        save_videos=args.save_videos,
    )

    results = comparison.compare_trackers(trackers=trackers, iterations=args.iterations)

    print_evolution_table(results)
    print_ranking(results, args.expected_persons)


if __name__ == "__main__":
    main()
