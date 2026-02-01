#!/usr/bin/env python3
"""
Multi-Tracker Comparison Framework.

2025년 SOTA 트래커 비교 실험:
- BoT-SORT (Baseline): Motion + ReID + CMC
- Deep OC-SORT: Adaptive ReID Integration
- UCMCTrack: Pure Motion with Camera Compensation

사용법:
    python experiments/tracker_comparison.py --video input_video/2.mp4
    python experiments/tracker_comparison.py --video input_video/2.mp4 --trackers botsort,deepocsort
"""

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


@dataclass
class TrackerResult:
    """단일 트래커 실험 결과."""

    tracker_name: str
    video_name: str
    total_frames: int
    unique_track_ids: int
    avg_fps: float
    id_switches_estimate: int
    processing_times: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        times_array = np.array(self.processing_times)
        return {
            "tracker_name": self.tracker_name,
            "video_name": self.video_name,
            "total_frames": self.total_frames,
            "unique_track_ids": self.unique_track_ids,
            "avg_fps": round(self.avg_fps, 2),
            "id_switches_estimate": self.id_switches_estimate,
            "latency": {
                "mean_ms": round(np.mean(times_array) * 1000, 2),
                "p50_ms": round(np.percentile(times_array, 50) * 1000, 2),
                "p95_ms": round(np.percentile(times_array, 95) * 1000, 2),
                "p99_ms": round(np.percentile(times_array, 99) * 1000, 2),
            },
        }


class TrackerComparison:
    """
    다중 트래커 비교 프레임워크.

    지원 트래커:
    - botsort: BoT-SORT (Ultralytics 내장)
    - deepocsort: Deep OC-SORT (BoxMOT)
    - ocsort: OC-SORT (BoxMOT)
    - bytetrack: ByteTrack (BoxMOT)
    """

    # 트래커별 설정
    TRACKER_CONFIGS = {
        "botsort": {
            "type": "ultralytics",
            "config": "configs/botsort.yaml",
            "description": "Motion + ReID + CMC (Baseline)",
        },
        "deepocsort": {
            "type": "boxmot",
            "class": "deepocsort",
            "needs_reid": True,
            "description": "Adaptive ReID Integration",
        },
        "ocsort": {
            "type": "boxmot",
            "class": "ocsort",
            "needs_reid": False,
            "description": "Pure Motion (Observation-Centric)",
        },
        "bytetrack": {
            "type": "boxmot",
            "class": "bytetrack",
            "needs_reid": False,
            "description": "Low-confidence Detection Utilization",
        },
    }

    # 트래커별 색상 (시각적 구분용)
    TRACKER_COLORS = {
        "botsort": (0, 255, 0),      # Green
        "bytetrack": (255, 0, 0),    # Blue
        "ocsort": (0, 165, 255),     # Orange
        "deepocsort": (255, 0, 255), # Magenta
    }

    def __init__(
        self,
        video_path: str,
        model_path: str = "yolo11n.pt",
        output_dir: str = "experiments/results",
        save_videos: bool = True,
    ):
        self.video_path = Path(video_path)
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.save_videos = save_videos

        # 비디오 출력 디렉토리
        self.video_output_dir = self.output_dir / "videos"
        if save_videos:
            self.video_output_dir.mkdir(parents=True, exist_ok=True)

        # 비디오 정보
        cap = cv2.VideoCapture(str(self.video_path))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    def _draw_tracks(
        self,
        frame: np.ndarray,
        tracks: np.ndarray,
        tracker_name: str,
        frame_num: int,
    ) -> np.ndarray:
        """트래킹 결과를 프레임에 시각화."""
        color = self.TRACKER_COLORS.get(tracker_name, (0, 255, 0))
        annotated = frame.copy()

        # 트래커 이름 표시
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

            # 바운딩 박스
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # ID 라벨
            label = f"ID:{track_id}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1 - h - 10), (x1 + w + 5, y1), color, -1)
            cv2.putText(
                annotated, label, (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )

        return annotated

    def _run_ultralytics_tracker(
        self,
        tracker_name: str,
        config_path: str,
        iterations: int = 3,
    ) -> TrackerResult:
        """Ultralytics 내장 트래커 실행 (BoT-SORT)."""
        from ultralytics import YOLO

        all_times = []
        all_track_ids = set()

        # 비디오 저장 설정 (마지막 iteration만 저장)
        video_writer = None
        if self.save_videos:
            video_stem = self.video_path.stem
            output_path = self.video_output_dir / f"{video_stem}_{tracker_name}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(
                str(output_path), fourcc, self.fps, (self.width, self.height)
            )

        for i in range(iterations):
            print(f"  Iteration {i + 1}/{iterations}")
            model = YOLO(self.model_path)
            is_last_iteration = (i == iterations - 1)

            results = model.track(
                source=str(self.video_path),
                tracker=config_path,
                classes=[0],  # Person only
                persist=True,
                stream=True,
                verbose=False,
            )

            frame_num = 0
            for result in results:
                # Ultralytics result.speed 사용 (ms 단위): preprocess, inference, postprocess
                if hasattr(result, "speed") and result.speed:
                    # 전체 처리 시간 (ms → s)
                    total_ms = sum(result.speed.values())
                    all_times.append(total_ms / 1000.0)

                if result.boxes is not None and result.boxes.id is not None:
                    ids = result.boxes.id.cpu().numpy().astype(int)
                    all_track_ids.update(ids.tolist())

                    # 마지막 iteration에서 비디오 저장
                    if video_writer and is_last_iteration:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        tracks = np.hstack([
                            boxes,
                            ids.reshape(-1, 1),
                        ])
                        frame = result.orig_img
                        annotated = self._draw_tracks(frame, tracks, tracker_name, frame_num)
                        video_writer.write(annotated)

                frame_num += 1

        if video_writer:
            video_writer.release()
            print(f"  📹 Video saved: {output_path}")

        # 추정 ID Switches (실제 댄서 수 - 감지된 고유 ID)
        estimated_persons = 5
        id_switches = max(0, len(all_track_ids) - estimated_persons)

        return TrackerResult(
            tracker_name=tracker_name,
            video_name=self.video_path.name,
            total_frames=self.total_frames * iterations,
            unique_track_ids=len(all_track_ids),
            avg_fps=1.0 / np.mean(all_times) if all_times else 0,
            id_switches_estimate=id_switches,
            processing_times=all_times,
        )

    def _run_boxmot_tracker(
        self,
        tracker_name: str,
        tracker_class: str,
        needs_reid: bool = False,
        iterations: int = 3,
    ) -> TrackerResult:
        """BoxMOT 기반 트래커 실행 (Deep OC-SORT, OC-SORT, ByteTrack)."""
        try:
            from boxmot import TRACKERS, create_tracker
            from ultralytics import YOLO
        except ImportError:
            print(f"  ⚠️ BoxMOT not installed. Skipping {tracker_name}")
            print("  Install with: pip install boxmot")
            return TrackerResult(
                tracker_name=tracker_name,
                video_name=self.video_path.name,
                total_frames=0,
                unique_track_ids=0,
                avg_fps=0,
                id_switches_estimate=0,
                processing_times=[],
            )

        all_times = []
        all_track_ids = set()

        # 비디오 저장 설정 (마지막 iteration만 저장)
        video_writer = None
        output_path = None
        if self.save_videos:
            video_stem = self.video_path.stem
            output_path = self.video_output_dir / f"{video_stem}_{tracker_name}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(
                str(output_path), fourcc, self.fps, (self.width, self.height)
            )

        for i in range(iterations):
            print(f"  Iteration {i + 1}/{iterations}")
            is_last_iteration = (i == iterations - 1)

            # YOLO 모델
            model = YOLO(self.model_path)

            # BoxMOT 트래커 초기화 (create_tracker 사용)
            if tracker_class.lower() not in TRACKERS:
                print(f"  ⚠️ Tracker {tracker_class} not found. Available: {TRACKERS}")
                break

            # ReID 트래커는 reid_weights 필요 (자동 다운로드됨)
            tracker_kwargs = {
                "tracker_type": tracker_class.lower(),
                "device": "cpu",
            }
            if needs_reid:
                # BoxMOT이 자동으로 osnet 가중치를 다운로드함
                tracker_kwargs["reid_weights"] = Path("osnet_x0_25_msmt17.pt")

            tracker = create_tracker(**tracker_kwargs)

            # 비디오 처리
            cap = cv2.VideoCapture(str(self.video_path))

            frame_count = 0
            error_occurred = False

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                start = time.perf_counter()
                current_tracks = np.array([])

                try:
                    # YOLO 검출
                    results = model(frame, classes=[0], verbose=False)
                    detections = results[0].boxes

                    if detections is not None and len(detections) > 0:
                        # BoxMOT 형식으로 변환 [x1, y1, x2, y2, conf, cls]
                        # ascontiguousarray + float64로 BoxMOT Kalman 버그 방지
                        dets = np.ascontiguousarray(
                            np.hstack([
                                detections.xyxy.cpu().numpy(),
                                detections.conf.cpu().numpy().reshape(-1, 1),
                                detections.cls.cpu().numpy().reshape(-1, 1),
                            ]),
                            dtype=np.float64,
                        )

                        # 트래킹
                        tracks = tracker.update(dets, frame)
                        current_tracks = tracks

                        # ID 수집
                        if len(tracks) > 0:
                            for track in tracks:
                                track_id = int(track[4])  # [x1, y1, x2, y2, id, conf, cls, idx]
                                all_track_ids.add(track_id)

                except Exception as e:
                    if not error_occurred:
                        print(f"    ⚠️ Tracker error at frame {frame_count}: {type(e).__name__}")
                        error_occurred = True
                    continue

                elapsed = time.perf_counter() - start
                all_times.append(elapsed)

                # 마지막 iteration에서 비디오 저장
                if video_writer and is_last_iteration and len(current_tracks) > 0:
                    annotated = self._draw_tracks(frame, current_tracks, tracker_name, frame_count)
                    video_writer.write(annotated)
                elif video_writer and is_last_iteration:
                    video_writer.write(frame)

                frame_count += 1

            cap.release()

            if error_occurred:
                print(f"    ⚠️ Some frames had errors (BoxMOT known issue in v16.x)")

        if video_writer:
            video_writer.release()
            print(f"  📹 Video saved: {output_path}")

        # 추정 ID Switches
        estimated_persons = 5
        id_switches = max(0, len(all_track_ids) - estimated_persons)

        return TrackerResult(
            tracker_name=tracker_name,
            video_name=self.video_path.name,
            total_frames=self.total_frames * iterations,
            unique_track_ids=len(all_track_ids),
            avg_fps=1.0 / np.mean(all_times) if all_times else 0,
            id_switches_estimate=id_switches,
            processing_times=all_times,
        )

    def run_tracker(
        self,
        tracker_name: str,
        iterations: int = 3,
    ) -> TrackerResult:
        """단일 트래커 실행."""
        if tracker_name not in self.TRACKER_CONFIGS:
            available = list(self.TRACKER_CONFIGS.keys())
            raise ValueError(f"Unknown tracker: {tracker_name}. Available: {available}")

        config = self.TRACKER_CONFIGS[tracker_name]
        print(f"\n🔄 Running {tracker_name}: {config['description']}")

        if config["type"] == "ultralytics":
            return self._run_ultralytics_tracker(
                tracker_name=tracker_name,
                config_path=config["config"],
                iterations=iterations,
            )
        else:  # boxmot
            return self._run_boxmot_tracker(
                tracker_name=tracker_name,
                tracker_class=config["class"],
                needs_reid=config.get("needs_reid", False),
                iterations=iterations,
            )

    def compare_trackers(
        self,
        trackers: list[str] | None = None,
        iterations: int = 3,
    ) -> dict:
        """다중 트래커 비교 실행."""
        if trackers is None:
            trackers = ["botsort", "deepocsort", "ocsort"]

        print(f"\n{'=' * 60}")
        print(f"Multi-Tracker Comparison")
        print(f"Video: {self.video_path.name} ({self.width}x{self.height})")
        print(f"Frames: {self.total_frames}, FPS: {self.fps:.1f}")
        print(f"Trackers: {', '.join(trackers)}")
        print(f"{'=' * 60}")

        results = {}

        for tracker_name in trackers:
            result = self.run_tracker(tracker_name, iterations)
            results[tracker_name] = result.to_dict()

        # 결과 저장
        output_file = self.output_dir / f"comparison_{self.video_path.stem}.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n✅ Results saved to: {output_file}")

        return results

    def run_statistical_analysis(self, results: dict) -> dict:
        """통계적 유의성 분석."""
        from scipy import stats

        analysis = {}

        tracker_names = list(results.keys())
        if len(tracker_names) < 2:
            return {"error": "Need at least 2 trackers for comparison"}

        # 기준 트래커 (BoT-SORT)
        baseline = "botsort" if "botsort" in results else tracker_names[0]

        for tracker in tracker_names:
            if tracker == baseline:
                continue

            baseline_result = results[baseline]
            compare_result = results[tracker]

            # FPS 비교
            fps_diff = compare_result["avg_fps"] - baseline_result["avg_fps"]
            fps_improvement = (fps_diff / baseline_result["avg_fps"]) * 100

            # ID Switches 비교
            id_diff = baseline_result["id_switches_estimate"] - compare_result["id_switches_estimate"]

            analysis[f"{baseline}_vs_{tracker}"] = {
                "fps_difference": round(fps_diff, 2),
                "fps_improvement_percent": round(fps_improvement, 2),
                "id_switches_difference": id_diff,
                "latency_p95_diff_ms": round(
                    compare_result["latency"]["p95_ms"] - baseline_result["latency"]["p95_ms"],
                    2,
                ),
            }

        return analysis


def print_comparison_table(results: dict):
    """비교 결과 테이블 출력."""
    print("\n" + "=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)

    header = f"{'Tracker':<15} {'FPS':>8} {'Unique IDs':>12} {'ID Switches':>12} {'P95 (ms)':>10}"
    print(header)
    print("-" * 80)

    for tracker_name, result in results.items():
        row = (
            f"{tracker_name:<15} "
            f"{result['avg_fps']:>8.1f} "
            f"{result['unique_track_ids']:>12} "
            f"{result['id_switches_estimate']:>12} "
            f"{result['latency']['p95_ms']:>10.1f}"
        )
        print(row)

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Multi-Tracker Comparison")
    parser.add_argument("--video", type=str, default="input_video/2.mp4")
    parser.add_argument(
        "--trackers",
        type=str,
        default="botsort,deepocsort,ocsort",
        help="Comma-separated tracker names",
    )
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--output", type=str, default="experiments/results")
    parser.add_argument(
        "--no-save-videos",
        action="store_true",
        help="Disable saving output videos for each tracker",
    )
    args = parser.parse_args()

    trackers = [t.strip() for t in args.trackers.split(",")]

    comparison = TrackerComparison(
        video_path=args.video,
        output_dir=args.output,
        save_videos=not args.no_save_videos,
    )

    results = comparison.compare_trackers(
        trackers=trackers,
        iterations=args.iterations,
    )

    print_comparison_table(results)

    # 통계 분석
    analysis = comparison.run_statistical_analysis(results)
    if analysis:
        print("\n📊 Statistical Analysis:")
        print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()
