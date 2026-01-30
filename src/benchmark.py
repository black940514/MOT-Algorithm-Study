"""
벤치마크 유틸리티 - 성능 측정용

FPS, 레이턴시, 추적 품질 지표 측정.

개발 노트:
- 워밍업 프레임 필수! 첫 몇 프레임은 모델 로딩으로 느림
- P95, P99 측정하는 이유: 평균만 보면 튀는 값 못 잡음
- 처음엔 iteration 기능 없었는데, 여러번 돌려서 평균내는 게 정확해서 추가
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class BenchmarkResult:
    """벤치마크 결과 저장용 클래스."""

    video_name: str              # 테스트한 영상 이름
    total_frames: int            # 총 프레임 수
    total_time: float            # 총 처리 시간 (초)
    avg_fps: float               # 평균 FPS
    min_fps: float               # 최소 FPS (가장 느린 순간)
    max_fps: float               # 최대 FPS (가장 빠른 순간)
    avg_latency_ms: float        # 평균 레이턴시 (밀리초)
    p95_latency_ms: float        # 95% 백분위수 (상위 5%는 이것보다 느림)
    p99_latency_ms: float        # 99% 백분위수 (상위 1%는 이것보다 느림)
    unique_track_ids: int        # 고유 트랙 ID 개수
    total_detections: int        # 총 감지 횟수 (중복 포함)
    frame_times: list[float] = field(default_factory=list)  # 상세 분석용

    def to_dict(self) -> dict[str, Any]:
        """딕셔너리로 변환 (JSON 저장용)."""
        # frame_times는 너무 길어서 제외 (필요하면 따로 저장)
        return {
            "video_name": self.video_name,
            "total_frames": self.total_frames,
            "total_time": round(self.total_time, 2),
            "avg_fps": round(self.avg_fps, 2),
            "min_fps": round(self.min_fps, 2),
            "max_fps": round(self.max_fps, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "p99_latency_ms": round(self.p99_latency_ms, 2),
            "unique_track_ids": self.unique_track_ids,
            "total_detections": self.total_detections,
        }

    def __str__(self) -> str:
        """Pretty print results."""
        return f"""
========================================
Benchmark Results: {self.video_name}
========================================
Total Frames: {self.total_frames}
Total Time: {self.total_time:.2f}s

Performance:
  Average FPS: {self.avg_fps:.2f}
  Min FPS: {self.min_fps:.2f}
  Max FPS: {self.max_fps:.2f}

Latency:
  Average: {self.avg_latency_ms:.2f}ms
  P95: {self.p95_latency_ms:.2f}ms
  P99: {self.p99_latency_ms:.2f}ms

Tracking:
  Unique Track IDs: {self.unique_track_ids}
  Total Detections: {self.total_detections}
========================================
"""


class Benchmarker:
    """
    트래킹 성능 벤치마크 유틸리티.

    처리 시간, FPS, 추적 통계 측정.
    """

    warmup_frames: int

    def __init__(self, warmup_frames: int = 10) -> None:
        """
        벤치마커 초기화.

        Args:
            warmup_frames: 워밍업으로 스킵할 프레임 수
        """
        # 워밍업 프레임: 모델이 처음엔 느리게 동작해서 제외
        # 처음엔 3프레임만 했는데, GPU 캐시 워밍업까지 고려하면 10프레임이 적당
        self.warmup_frames = warmup_frames

    def run(
        self,
        tracker: Any,  # PersonTracker from tracker module
        video_path: str | Path,
        iterations: int = 1,
    ) -> BenchmarkResult:
        """
        Run benchmark on a video.

        Args:
            tracker: PersonTracker instance
            video_path: Path to video file
            iterations: Number of times to process the video

        Returns:
            BenchmarkResult with performance metrics
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        # 여러 iteration 결과 누적용
        all_frame_times = []               # 모든 프레임 처리 시간
        all_track_ids: set[int] = set()    # 등장한 모든 ID (set으로 중복 제거)
        total_detections = 0
        total_frames = 0

        # iteration 반복 (평균내서 정확도 향상)
        # 1번만 돌리면 우연히 빠르거나 느릴 수 있음
        for i in range(iterations):
            print(f"Iteration {i + 1}/{iterations}")

            frame_times = []
            tracker.track_history.clear()  # 매번 히스토리 초기화

            # 영상 프레임 수 확인
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()  # 바로 닫기 (메모리 낭비 방지)

            # 트래킹 실행 및 시간 측정
            frame_idx = 0
            for frame, result in tracker._track_generator(video_path):
                # 시작 시간 기록 (perf_counter가 time()보다 정확함)
                start = time.perf_counter()

                # 프레임 처리 (시각화 포함)
                # 결과는 안 쓰지만 처리는 해야 정확한 시간 측정
                _ = tracker._draw_tracks(frame, result)

                # 처리 시간 계산
                elapsed = time.perf_counter() - start

                # 워밍업 프레임 스킵
                # 왜 스킵하냐면: 첫 몇 프레임은 모델 로딩/캐싱으로 비정상적으로 느림
                if frame_idx >= self.warmup_frames:
                    frame_times.append(elapsed)

                    # 통계 수집 (워밍업 이후만)
                    if result.boxes is not None:
                        total_detections += len(result.boxes)
                        if result.boxes.id is not None:
                            ids = result.boxes.id.cpu().numpy().astype(int)
                            all_track_ids.update(ids.tolist())

                frame_idx += 1

                # 진행 상황 출력 (100프레임마다)
                if frame_idx % 100 == 0:
                    print(f"  Frame {frame_idx}/{total_frames}")

            # 이번 iteration 결과 추가
            all_frame_times.extend(frame_times)

        # 통계 계산
        # 초 단위를 밀리초로 변환 (사람이 이해하기 쉽게)
        frame_times_ms = np.array(all_frame_times) * 1000

        # FPS 계산: 1000ms / 프레임당 시간(ms)
        fps_values = 1000 / frame_times_ms

        # 결과 객체 생성
        # P95, P99 percentile 설명:
        # - P95: 95%의 프레임이 이것보다 빠름 (상위 5%는 느림)
        # - P99: 99%의 프레임이 이것보다 빠름 (상위 1%는 느림)
        # 왜 필요하냐면: 평균만 보면 간혹 튀는 느린 프레임을 못 잡음
        result = BenchmarkResult(
            video_name=video_path.name,
            total_frames=total_frames * iterations,
            total_time=sum(all_frame_times),
            avg_fps=float(np.mean(fps_values)),
            min_fps=float(np.min(fps_values)),        # 가장 느렸던 순간
            max_fps=float(np.max(fps_values)),        # 가장 빨랐던 순간
            avg_latency_ms=float(np.mean(frame_times_ms)),
            p95_latency_ms=float(np.percentile(frame_times_ms, 95)),
            p99_latency_ms=float(np.percentile(frame_times_ms, 99)),
            unique_track_ids=len(all_track_ids),
            total_detections=total_detections,
            frame_times=all_frame_times,
        )

        return result

    def compare_configs(
        self,
        tracker_class: type[Any],  # PersonTracker class
        video_path: str | Path,
        configs: list[dict[str, Any]],
    ) -> list[BenchmarkResult]:
        """
        여러 트래커 설정 비교.

        사용 예시:
        configs = [
            {"conf_thresh": 0.3, "iou_thresh": 0.5},  # 기본 설정
            {"conf_thresh": 0.5, "iou_thresh": 0.7},  # 엄격한 설정
        ]

        Args:
            tracker_class: PersonTracker 클래스
            video_path: 테스트할 영상 경로
            configs: 설정 딕셔너리 리스트

        Returns:
            각 설정별 BenchmarkResult 리스트
        """
        results = []

        # 각 설정으로 벤치마크 실행
        for i, config in enumerate(configs):
            print(f"\nConfig {i + 1}/{len(configs)}: {config}")
            # 새 트래커 인스턴스 생성 (설정 적용)
            tracker = tracker_class(**config)
            result = self.run(tracker, video_path)
            results.append(result)

        return results


def run_benchmark(
    video_paths: list[str] | None = None,
    output_file: str | None = None,
) -> list[dict[str, Any]]:
    """
    전체 벤치마크 실행.

    여러 영상에 대해 벤치마크 돌리고 결과를 JSON으로 저장.

    Args:
        video_paths: 테스트할 영상 경로 리스트
        output_file: 결과 저장할 JSON 파일 경로

    Returns:
        모든 영상의 벤치마크 결과 (딕셔너리 리스트)
    """
    from .tracker import PersonTracker

    # 기본 테스트 영상 (없으면 직접 지정해야 함)
    if video_paths is None:
        video_paths = [
            "input_video/1.mp4",
            "input_video/2.mp4",
        ]

    # 벤치마커와 트래커 생성
    benchmarker = Benchmarker()  # 워밍업 10프레임
    tracker = PersonTracker()    # 기본 설정

    all_results = []

    # 각 영상별로 벤치마크 실행
    for video_path in video_paths:
        # 파일 존재 확인 (없으면 스킵)
        if not Path(video_path).exists():
            print(f"Skipping {video_path} (not found)")
            continue

        print(f"\nBenchmarking: {video_path}")
        result = benchmarker.run(tracker, video_path)
        print(result)  # 결과 콘솔에 출력
        all_results.append(result.to_dict())

    # 결과를 JSON 파일로 저장
    if output_file:
        import json

        with open(output_file, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Results saved to: {output_file}")

    return all_results


if __name__ == "__main__":
    run_benchmark()
