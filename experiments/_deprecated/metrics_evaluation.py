"""
Quantitative Metrics Evaluation for Object Tracking.

GT(Ground Truth) 없이 측정 가능한 정량적 지표들을 계산합니다.

측정 지표:
1. ID 관련
   - Unique ID Count: 고유 트랙 ID 수
   - ID Switch Estimate: 추정 ID 전환 수
   - ID Fragmentation: 동일 객체가 여러 ID를 받은 정도

2. Track 품질
   - Avg Track Length: 평균 트랙 지속 프레임
   - Track Continuity: 트랙 연속성 (끊김 없는 비율)
   - Coverage Rate: 프레임당 평균 검출 수

3. 성능
   - FPS: 초당 처리 프레임
   - Latency: 처리 시간 분포

Usage:
    python experiments/metrics_evaluation.py --video input_video/2.mp4
    python experiments/metrics_evaluation.py --video input_video/2.mp4 --expected-persons 5
"""

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class TrackMetrics:
    """단일 트래커의 메트릭 결과."""

    tracker_name: str
    video_name: str
    total_frames: int
    expected_persons: int

    # ID 관련 메트릭
    unique_id_count: int = 0
    id_switch_estimate: int = 0
    id_fragmentation_score: float = 0.0  # 0~1, 낮을수록 좋음

    # Track 품질 메트릭
    avg_track_length: float = 0.0  # 평균 트랙 지속 프레임
    max_track_length: int = 0
    min_track_length: int = 0
    track_continuity: float = 0.0  # 0~1, 높을수록 좋음
    coverage_rate: float = 0.0  # 프레임당 평균 검출 수

    # 성능 메트릭
    avg_fps: float = 0.0
    latency_mean_ms: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_p99_ms: float = 0.0

    # 상세 데이터
    track_lengths: list = field(default_factory=list)
    detections_per_frame: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "tracker_name": self.tracker_name,
            "video_name": self.video_name,
            "total_frames": self.total_frames,
            "expected_persons": self.expected_persons,
            "id_metrics": {
                "unique_id_count": self.unique_id_count,
                "id_switch_estimate": self.id_switch_estimate,
                "id_fragmentation_score": round(self.id_fragmentation_score, 4),
            },
            "track_quality": {
                "avg_track_length": round(self.avg_track_length, 2),
                "max_track_length": self.max_track_length,
                "min_track_length": self.min_track_length,
                "track_continuity": round(self.track_continuity, 4),
                "coverage_rate": round(self.coverage_rate, 2),
            },
            "performance": {
                "avg_fps": round(self.avg_fps, 2),
                "latency_mean_ms": round(self.latency_mean_ms, 2),
                "latency_p50_ms": round(self.latency_p50_ms, 2),
                "latency_p95_ms": round(self.latency_p95_ms, 2),
                "latency_p99_ms": round(self.latency_p99_ms, 2),
            },
        }


class MetricsEvaluator:
    """트래커별 정량적 메트릭 평가기."""

    TRACKERS = {
        "botsort": {"type": "ultralytics", "config": "botsort.yaml"},
        "bytetrack": {"type": "ultralytics", "config": "bytetrack.yaml"},
        "ocsort": {"type": "boxmot", "class": "ocsort"},
        "deepocsort": {"type": "boxmot", "class": "deepocsort"},
    }

    def __init__(
        self,
        video_path: str,
        expected_persons: int = 5,
        output_dir: str = "experiments/results",
    ):
        self.video_path = Path(video_path)
        self.expected_persons = expected_persons
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 비디오 정보
        cap = cv2.VideoCapture(str(self.video_path))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        # YOLO 모델
        self.model = YOLO("yolo11n.pt")

    def _calculate_metrics(
        self,
        tracker_name: str,
        track_history: dict[int, list[int]],  # track_id -> [frame_numbers]
        detections_per_frame: list[int],
        processing_times: list[float],
    ) -> TrackMetrics:
        """수집된 데이터로 메트릭 계산."""

        metrics = TrackMetrics(
            tracker_name=tracker_name,
            video_name=self.video_path.name,
            total_frames=self.total_frames,
            expected_persons=self.expected_persons,
        )

        # === ID 관련 메트릭 ===
        metrics.unique_id_count = len(track_history)
        metrics.id_switch_estimate = max(
            0, metrics.unique_id_count - self.expected_persons
        )

        # ID Fragmentation Score: 이상적으로는 expected_persons개의 ID만 있어야 함
        # fragmentation = (unique_ids - expected) / unique_ids
        if metrics.unique_id_count > 0:
            metrics.id_fragmentation_score = max(
                0,
                (metrics.unique_id_count - self.expected_persons)
                / metrics.unique_id_count,
            )

        # === Track 품질 메트릭 ===
        if track_history:
            track_lengths = []
            for track_id, frames in track_history.items():
                # 연속된 프레임 시퀀스 길이 계산
                if frames:
                    track_lengths.append(len(frames))

            metrics.track_lengths = track_lengths
            metrics.avg_track_length = np.mean(track_lengths) if track_lengths else 0
            metrics.max_track_length = max(track_lengths) if track_lengths else 0
            metrics.min_track_length = min(track_lengths) if track_lengths else 0

            # Track Continuity: 상위 N개 트랙의 평균 지속률
            # (expected_persons 개의 주요 트랙이 전체 프레임의 몇 %를 커버하는지)
            sorted_lengths = sorted(track_lengths, reverse=True)
            top_n_lengths = sorted_lengths[: self.expected_persons]
            if top_n_lengths:
                metrics.track_continuity = np.mean(top_n_lengths) / self.total_frames

        # Coverage Rate: 프레임당 평균 검출 수
        metrics.detections_per_frame = detections_per_frame
        metrics.coverage_rate = (
            np.mean(detections_per_frame) if detections_per_frame else 0
        )

        # === 성능 메트릭 ===
        if processing_times:
            times_ms = np.array(processing_times) * 1000
            metrics.avg_fps = 1.0 / np.mean(processing_times)
            metrics.latency_mean_ms = np.mean(times_ms)
            metrics.latency_p50_ms = np.percentile(times_ms, 50)
            metrics.latency_p95_ms = np.percentile(times_ms, 95)
            metrics.latency_p99_ms = np.percentile(times_ms, 99)

        return metrics

    def evaluate_ultralytics_tracker(self, tracker_name: str) -> TrackMetrics:
        """Ultralytics 내장 트래커 평가."""
        print(f"\n📊 Evaluating {tracker_name} (Ultralytics)...")

        config = self.TRACKERS[tracker_name]
        config_path = f"configs/{config['config']}"

        track_history: dict[int, list[int]] = defaultdict(list)
        detections_per_frame: list[int] = []
        processing_times: list[float] = []

        cap = cv2.VideoCapture(str(self.video_path))
        frame_num = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            start_time = time.perf_counter()

            results = self.model.track(
                frame,
                tracker=config_path,
                persist=True,
                verbose=False,
                classes=[0],  # person only
            )

            elapsed = time.perf_counter() - start_time
            processing_times.append(elapsed)

            # 트래킹 결과 수집
            if results[0].boxes.id is not None:
                ids = results[0].boxes.id.cpu().numpy().astype(int)
                detections_per_frame.append(len(ids))

                for track_id in ids:
                    track_history[track_id].append(frame_num)
            else:
                detections_per_frame.append(0)

            frame_num += 1

            if frame_num % 200 == 0:
                print(f"  Frame {frame_num}/{self.total_frames}")

        cap.release()

        return self._calculate_metrics(
            tracker_name, track_history, detections_per_frame, processing_times
        )

    def evaluate_boxmot_tracker(self, tracker_name: str) -> TrackMetrics:
        """BoxMOT 트래커 평가."""
        print(f"\n📊 Evaluating {tracker_name} (BoxMOT)...")

        try:
            from boxmot import create_tracker
        except ImportError:
            print(f"  ⚠️ BoxMOT not installed. Skipping {tracker_name}")
            return TrackMetrics(
                tracker_name=tracker_name,
                video_name=self.video_path.name,
                total_frames=self.total_frames,
                expected_persons=self.expected_persons,
            )

        config = self.TRACKERS[tracker_name]
        tracker_class = config["class"]

        # 트래커 초기화
        tracker_kwargs = {"tracker_type": tracker_class.lower(), "per_class": False}
        if tracker_class == "deepocsort":
            tracker_kwargs["reid_weights"] = Path("osnet_x0_25_msmt17.pt")

        tracker = create_tracker(**tracker_kwargs)

        track_history: dict[int, list[int]] = defaultdict(list)
        detections_per_frame: list[int] = []
        processing_times: list[float] = []

        cap = cv2.VideoCapture(str(self.video_path))
        frame_num = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            start_time = time.perf_counter()

            # Detection
            results = self.model(frame, verbose=False, classes=[0])

            # BoxMOT 트래킹
            if len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                clss = results[0].boxes.cls.cpu().numpy()
                dets = np.hstack([boxes, confs.reshape(-1, 1), clss.reshape(-1, 1)])

                try:
                    tracks = tracker.update(dets, frame)
                    elapsed = time.perf_counter() - start_time
                    processing_times.append(elapsed)

                    if len(tracks) > 0:
                        detections_per_frame.append(len(tracks))
                        for track in tracks:
                            track_id = int(track[4])
                            track_history[track_id].append(frame_num)
                    else:
                        detections_per_frame.append(0)
                except Exception as e:
                    elapsed = time.perf_counter() - start_time
                    processing_times.append(elapsed)
                    detections_per_frame.append(0)
                    if frame_num % 100 == 0:
                        print(f"  ⚠️ Error at frame {frame_num}: {e}")
            else:
                elapsed = time.perf_counter() - start_time
                processing_times.append(elapsed)
                detections_per_frame.append(0)

            frame_num += 1

            if frame_num % 200 == 0:
                print(f"  Frame {frame_num}/{self.total_frames}")

        cap.release()

        return self._calculate_metrics(
            tracker_name, track_history, detections_per_frame, processing_times
        )

    def evaluate_tracker(self, tracker_name: str) -> TrackMetrics:
        """트래커 평가 (타입에 따라 분기)."""
        if tracker_name not in self.TRACKERS:
            raise ValueError(f"Unknown tracker: {tracker_name}")

        config = self.TRACKERS[tracker_name]

        if config["type"] == "ultralytics":
            return self.evaluate_ultralytics_tracker(tracker_name)
        else:
            return self.evaluate_boxmot_tracker(tracker_name)

    def evaluate_all(
        self, trackers: list[str] | None = None
    ) -> dict[str, TrackMetrics]:
        """모든 트래커 평가."""
        if trackers is None:
            trackers = list(self.TRACKERS.keys())

        print("=" * 60)
        print(f"🎯 Quantitative Metrics Evaluation")
        print(f"Video: {self.video_path.name}")
        print(f"Frames: {self.total_frames}, Expected Persons: {self.expected_persons}")
        print(f"Trackers: {', '.join(trackers)}")
        print("=" * 60)

        results = {}
        for tracker_name in trackers:
            metrics = self.evaluate_tracker(tracker_name)
            results[tracker_name] = metrics

        return results

    def generate_comparison_report(
        self, results: dict[str, TrackMetrics]
    ) -> dict:
        """비교 리포트 생성."""
        report = {
            "video": self.video_path.name,
            "total_frames": self.total_frames,
            "expected_persons": self.expected_persons,
            "trackers": {},
            "ranking": {},
            "summary": {},
        }

        # 각 트래커 결과 저장
        for name, metrics in results.items():
            report["trackers"][name] = metrics.to_dict()

        # 랭킹 계산 (각 메트릭별)
        tracker_names = list(results.keys())

        # ID Switch (낮을수록 좋음)
        id_switches = {
            name: results[name].id_switch_estimate for name in tracker_names
        }
        report["ranking"]["id_switch"] = sorted(
            tracker_names, key=lambda x: id_switches[x]
        )

        # Track Continuity (높을수록 좋음)
        continuity = {name: results[name].track_continuity for name in tracker_names}
        report["ranking"]["track_continuity"] = sorted(
            tracker_names, key=lambda x: continuity[x], reverse=True
        )

        # FPS (높을수록 좋음)
        fps_scores = {name: results[name].avg_fps for name in tracker_names}
        report["ranking"]["fps"] = sorted(
            tracker_names, key=lambda x: fps_scores[x], reverse=True
        )

        # Coverage Rate (expected_persons에 가까울수록 좋음)
        coverage_diff = {
            name: abs(results[name].coverage_rate - self.expected_persons)
            for name in tracker_names
        }
        report["ranking"]["coverage"] = sorted(
            tracker_names, key=lambda x: coverage_diff[x]
        )

        # 종합 점수 계산 (가중치 적용)
        weights = {
            "id_switch": 0.3,  # ID 일관성 중요
            "track_continuity": 0.3,  # 트랙 연속성 중요
            "fps": 0.2,  # 실시간성
            "coverage": 0.2,  # 검출률
        }

        composite_scores = {}
        for name in tracker_names:
            score = 0

            # ID Switch 점수 (낮을수록 좋음, 정규화)
            max_switches = max(id_switches.values()) if id_switches.values() else 1
            id_score = 1 - (id_switches[name] / max(max_switches, 1))
            score += weights["id_switch"] * id_score

            # Continuity 점수 (이미 0~1)
            score += weights["track_continuity"] * continuity[name]

            # FPS 점수 (30 FPS 기준 정규화)
            fps_score = min(fps_scores[name] / 30, 1.0)
            score += weights["fps"] * fps_score

            # Coverage 점수 (expected에 가까울수록 좋음)
            max_diff = max(coverage_diff.values()) if coverage_diff.values() else 1
            coverage_score = 1 - (coverage_diff[name] / max(max_diff, 1))
            score += weights["coverage"] * coverage_score

            composite_scores[name] = round(score, 4)

        report["ranking"]["composite"] = sorted(
            tracker_names, key=lambda x: composite_scores[x], reverse=True
        )
        report["summary"]["composite_scores"] = composite_scores
        report["summary"]["best_tracker"] = report["ranking"]["composite"][0]
        report["summary"]["weights"] = weights

        return report


def print_comparison_table(results: dict[str, TrackMetrics], expected_persons: int):
    """결과 비교 테이블 출력."""
    print("\n" + "=" * 100)
    print("📊 QUANTITATIVE METRICS COMPARISON")
    print("=" * 100)

    # 헤더
    headers = [
        "Tracker",
        "Unique IDs",
        "ID Switch",
        "Frag Score",
        "Avg Track",
        "Continuity",
        "Coverage",
        "FPS",
        "P95(ms)",
    ]
    header_fmt = "{:<12} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8} {:>10}"
    print(header_fmt.format(*headers))
    print("-" * 100)

    # 데이터
    for name, m in results.items():
        row = [
            name,
            f"{m.unique_id_count}",
            f"{m.id_switch_estimate}",
            f"{m.id_fragmentation_score:.3f}",
            f"{m.avg_track_length:.1f}",
            f"{m.track_continuity:.3f}",
            f"{m.coverage_rate:.2f}",
            f"{m.avg_fps:.1f}",
            f"{m.latency_p95_ms:.1f}",
        ]
        print(header_fmt.format(*row))

    print("-" * 100)
    print(f"Expected Persons: {expected_persons}")
    print(
        "낮을수록 좋음: ID Switch, Frag Score | 높을수록 좋음: Avg Track, Continuity, FPS"
    )
    print(f"Coverage: {expected_persons}에 가까울수록 좋음")
    print("=" * 100)


def print_ranking(report: dict):
    """랭킹 출력."""
    print("\n📈 RANKING BY METRIC")
    print("-" * 50)

    ranking = report["ranking"]

    print(f"🥇 ID Switch (낮을수록 좋음):    {' > '.join(ranking['id_switch'])}")
    print(f"🥇 Track Continuity (높을수록):  {' > '.join(ranking['track_continuity'])}")
    print(f"🥇 FPS (높을수록 좋음):          {' > '.join(ranking['fps'])}")
    print(f"🥇 Coverage (정확할수록):        {' > '.join(ranking['coverage'])}")

    print("\n🏆 COMPOSITE SCORE (종합)")
    print("-" * 50)
    for i, name in enumerate(ranking["composite"], 1):
        score = report["summary"]["composite_scores"][name]
        medal = ["🥇", "🥈", "🥉", "  "][min(i - 1, 3)]
        print(f"  {medal} {i}. {name}: {score:.4f}")

    print(f"\n✅ Best Tracker: {report['summary']['best_tracker']}")
    print(f"   Weights: {report['summary']['weights']}")


def main():
    parser = argparse.ArgumentParser(description="Quantitative Metrics Evaluation")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument(
        "--trackers",
        default="botsort,bytetrack,ocsort,deepocsort",
        help="Comma-separated tracker names",
    )
    parser.add_argument(
        "--expected-persons",
        type=int,
        default=5,
        help="Expected number of persons in video",
    )
    parser.add_argument(
        "--output",
        default="experiments/results/metrics_evaluation.json",
        help="Output JSON path",
    )

    args = parser.parse_args()
    trackers = [t.strip() for t in args.trackers.split(",")]

    evaluator = MetricsEvaluator(
        video_path=args.video,
        expected_persons=args.expected_persons,
    )

    # 평가 실행
    results = evaluator.evaluate_all(trackers)

    # 비교 테이블 출력
    print_comparison_table(results, args.expected_persons)

    # 리포트 생성
    report = evaluator.generate_comparison_report(results)

    # 랭킹 출력
    print_ranking(report)

    # JSON 저장
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n💾 Results saved to: {output_path}")


if __name__ == "__main__":
    main()
