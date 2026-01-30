#!/usr/bin/env python3
"""
Ablation Study for Object Tracking Pipeline.

실험 목적:
1. track_buffer 최적값 탐색
2. appearance_thresh 민감도 분석
3. ReID 활성화 효과 검증
4. 통계적 유의성 검정

사용법:
    python experiments/ablation_study.py --video input_video/2.mp4 --experiment all
"""

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import yaml


@dataclass
class ExperimentResult:
    """단일 실험 결과."""

    config_name: str
    config_params: dict
    total_frames: int
    unique_track_ids: int
    avg_fps: float
    id_switches: int  # 수동 라벨링 또는 휴리스틱 추정
    processing_times: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "config_name": self.config_name,
            "config_params": self.config_params,
            "total_frames": self.total_frames,
            "unique_track_ids": self.unique_track_ids,
            "avg_fps": round(self.avg_fps, 2),
            "id_switches": self.id_switches,
            "p50_latency_ms": round(np.percentile(self.processing_times, 50) * 1000, 2),
            "p95_latency_ms": round(np.percentile(self.processing_times, 95) * 1000, 2),
            "p99_latency_ms": round(np.percentile(self.processing_times, 99) * 1000, 2),
        }


class AblationStudy:
    """Ablation Study 실험 관리자."""

    def __init__(
        self,
        video_path: str,
        base_config: str = "configs/botsort.yaml",
        output_dir: str = "experiments/results",
    ):
        self.video_path = Path(video_path)
        self.base_config = Path(base_config)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 기본 설정 로드
        with open(self.base_config) as f:
            self.base_params = yaml.safe_load(f)

    def create_config(self, name: str, overrides: dict) -> Path:
        """임시 설정 파일 생성."""
        config = self.base_params.copy()
        config.update(overrides)

        config_path = self.output_dir / f"{name}_config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        return config_path

    def run_single_experiment(
        self,
        config_name: str,
        config_path: Path,
        iterations: int = 3,
    ) -> ExperimentResult:
        """단일 설정으로 실험 실행."""
        from src.tracker import PersonTracker

        all_times = []
        all_track_ids = set()
        total_frames = 0

        for i in range(iterations):
            print(f"  Iteration {i + 1}/{iterations}")

            tracker = PersonTracker(
                model_path="yolo11n.pt",
                tracker_config=str(config_path),
            )

            cap = cv2.VideoCapture(str(self.video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            frame_times = []

            for frame, result in tracker._track_generator(self.video_path):
                start = time.perf_counter()
                _ = tracker._draw_tracks(frame, result)
                elapsed = time.perf_counter() - start
                frame_times.append(elapsed)

                if result.boxes is not None and result.boxes.id is not None:
                    ids = result.boxes.id.cpu().numpy().astype(int)
                    all_track_ids.update(ids.tolist())

            all_times.extend(frame_times)

        # 설정 파라미터 로드
        with open(config_path) as f:
            config_params = yaml.safe_load(f)

        # ID Switch 추정 (휴리스틱: 트랙 수 - 실제 인원 수)
        estimated_persons = 5  # 댄서 영상 기준
        id_switches = max(0, len(all_track_ids) - estimated_persons)

        return ExperimentResult(
            config_name=config_name,
            config_params=config_params,
            total_frames=total_frames * iterations,
            unique_track_ids=len(all_track_ids),
            avg_fps=1.0 / np.mean(all_times),
            id_switches=id_switches,
            processing_times=all_times,
        )

    def experiment_track_buffer(self) -> list[ExperimentResult]:
        """실험 1: track_buffer 최적화."""
        print("\n=== Experiment 1: track_buffer Optimization ===")

        buffer_values = [30, 60, 90, 120, 180]
        results = []

        for buffer in buffer_values:
            config_name = f"track_buffer_{buffer}"
            config_path = self.create_config(config_name, {"track_buffer": buffer})

            print(f"\nTesting track_buffer={buffer}")
            result = self.run_single_experiment(config_name, config_path)
            results.append(result)

            print(f"  → Unique IDs: {result.unique_track_ids}, "
                  f"Est. ID Switches: {result.id_switches}, "
                  f"FPS: {result.avg_fps:.1f}")

        return results

    def experiment_appearance_thresh(self) -> list[ExperimentResult]:
        """실험 2: appearance_thresh 민감도 분석."""
        print("\n=== Experiment 2: appearance_thresh Sensitivity ===")

        thresh_values = [0.1, 0.25, 0.5, 0.8]
        results = []

        for thresh in thresh_values:
            config_name = f"appearance_thresh_{thresh}"
            config_path = self.create_config(
                config_name,
                {"appearance_thresh": thresh, "with_reid": True}
            )

            print(f"\nTesting appearance_thresh={thresh}")
            result = self.run_single_experiment(config_name, config_path)
            results.append(result)

            print(f"  → Unique IDs: {result.unique_track_ids}, "
                  f"Est. ID Switches: {result.id_switches}")

        return results

    def experiment_reid_effect(self) -> list[ExperimentResult]:
        """실험 3: ReID 활성화 효과."""
        print("\n=== Experiment 3: ReID Effect ===")

        results = []

        for with_reid in [False, True]:
            config_name = f"reid_{'on' if with_reid else 'off'}"
            config_path = self.create_config(config_name, {"with_reid": with_reid})

            print(f"\nTesting with_reid={with_reid}")
            result = self.run_single_experiment(config_name, config_path)
            results.append(result)

            print(f"  → Unique IDs: {result.unique_track_ids}, "
                  f"Est. ID Switches: {result.id_switches}, "
                  f"FPS: {result.avg_fps:.1f}")

        return results

    def run_statistical_analysis(self, results: list[ExperimentResult]) -> dict:
        """통계적 유의성 검정."""
        from scipy import stats

        analysis = {}

        # 각 실험 결과의 처리 시간 비교
        if len(results) >= 2:
            times_1 = results[0].processing_times
            times_2 = results[-1].processing_times

            # t-검정
            t_stat, p_value = stats.ttest_ind(times_1, times_2)

            # Cohen's d (효과 크기)
            pooled_std = np.sqrt(
                (np.var(times_1) + np.var(times_2)) / 2
            )
            cohens_d = (np.mean(times_1) - np.mean(times_2)) / pooled_std

            analysis = {
                "t_statistic": round(t_stat, 3),
                "p_value": round(p_value, 6),
                "cohens_d": round(cohens_d, 3),
                "significant": p_value < 0.05,
            }

        return analysis

    def run_all_experiments(self) -> dict:
        """모든 실험 실행."""
        all_results = {
            "track_buffer": [],
            "appearance_thresh": [],
            "reid_effect": [],
            "statistical_analysis": {},
        }

        # 실험 1: track_buffer
        results = self.experiment_track_buffer()
        all_results["track_buffer"] = [r.to_dict() for r in results]

        # 실험 2: appearance_thresh
        results = self.experiment_appearance_thresh()
        all_results["appearance_thresh"] = [r.to_dict() for r in results]

        # 실험 3: ReID effect
        results = self.experiment_reid_effect()
        all_results["reid_effect"] = [r.to_dict() for r in results]
        all_results["statistical_analysis"]["reid"] = self.run_statistical_analysis(results)

        # 결과 저장
        output_file = self.output_dir / "ablation_results.json"
        with open(output_file, "w") as f:
            json.dump(all_results, f, indent=2)

        print(f"\n✅ Results saved to: {output_file}")

        return all_results


def generate_latex_table(results: dict) -> str:
    """LaTeX 테이블 생성 (논문용)."""

    latex = r"""
\begin{table}[h]
\centering
\caption{Ablation Study Results on Track Buffer}
\begin{tabular}{lccc}
\hline
\textbf{track\_buffer} & \textbf{ID Switches} & \textbf{Unique IDs} & \textbf{FPS} \\
\hline
"""

    for r in results["track_buffer"]:
        latex += f"{r['config_params']['track_buffer']} & "
        latex += f"{r['id_switches']} & "
        latex += f"{r['unique_track_ids']} & "
        latex += f"{r['avg_fps']:.1f} \\\\\n"

    latex += r"""
\hline
\end{tabular}
\end{table}
"""
    return latex


def main():
    parser = argparse.ArgumentParser(description="Ablation Study for Object Tracking")
    parser.add_argument("--video", type=str, default="input_video/2.mp4")
    parser.add_argument(
        "--experiment",
        type=str,
        choices=["track_buffer", "appearance_thresh", "reid", "all"],
        default="all",
    )
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()

    study = AblationStudy(video_path=args.video)

    if args.experiment == "all":
        results = study.run_all_experiments()
    elif args.experiment == "track_buffer":
        results = study.experiment_track_buffer()
    elif args.experiment == "appearance_thresh":
        results = study.experiment_appearance_thresh()
    elif args.experiment == "reid":
        results = study.experiment_reid_effect()

    print("\n=== Summary ===")
    print(json.dumps(results if isinstance(results, dict) else [r.to_dict() for r in results], indent=2))


if __name__ == "__main__":
    main()
