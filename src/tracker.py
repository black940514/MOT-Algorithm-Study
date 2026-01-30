"""
PersonTracker: 사람 감지 및 추적 시스템 (가림 현상 처리 포함)

YOLOv11n으로 감지하고 BoT-SORT로 추적함. ReID 기능 활성화.
댄스 영상처럼 사람들이 자주 겹치는 상황에 최적화.

개발 노트:
- 처음엔 YOLOv8 썼는데 v11n이 더 빠르고 정확해서 변경
- BoT-SORT가 DeepSORT보다 가림 처리에서 확실히 나음
- ReID 켜야 장시간 가려져도 ID 유지됨 (이거 중요!)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Generator

import cv2
import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO
from ultralytics.engine.results import Results


class PersonTracker:
    """
    Human detection and tracking system with occlusion handling.

    Uses Ultralytics YOLO with BoT-SORT tracker for robust person tracking
    in challenging scenarios with frequent occlusions.

    Attributes:
        model: YOLO model instance
        tracker_config: Path to BoT-SORT configuration file
        conf_thresh: Detection confidence threshold
        iou_thresh: IoU threshold for NMS
        device: Device to run inference on
        track_history: History of track positions for trail visualization
        max_history_length: Maximum number of frames to keep in history
    """

    model: YOLO
    tracker_config: str
    conf_thresh: float
    iou_thresh: float
    device: str
    track_history: dict[int, list[tuple[int, int]]]
    max_history_length: int

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        tracker_config: str = "configs/botsort.yaml",
        conf_thresh: float = 0.3,
        iou_thresh: float = 0.5,
        device: str = "",  # auto-select
    ) -> None:
        """
        Initialize the PersonTracker.

        Args:
            model_path: Path to YOLO model weights
            tracker_config: Path to tracker configuration file
            conf_thresh: Minimum confidence for detections
            iou_thresh: IoU threshold for NMS
            device: Device to run inference on ('' for auto, 'cpu', 'cuda', 'mps')
        """
        self.model = YOLO(model_path)
        self.tracker_config = tracker_config
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.device = device

        # 트랙 히스토리 - 궤적(trail) 그리기용
        # 왜 이렇게 했냐면: 댄서들이 어디로 움직였는지 시각적으로 보여주려고
        self.track_history: dict[int, list[tuple[float, float]]] = {}

        # 히스토리 최대 길이 설정
        # 처음엔 10프레임으로 했는데 궤적이 너무 짧아서 30프레임(약 1초)으로 증가
        # 더 늘리면 화면이 지저분해짐 ㅠㅠ
        self.max_history_length = 30

    def process_video(
        self,
        source: str | Path,
        output_path: str | Path | None = None,
        show: bool = False,
        save: bool = True,
    ) -> dict[str, Any]:
        """
        Process a video file with tracking.

        Args:
            source: Path to input video
            output_path: Path to save output video (optional)
            show: Whether to display the video while processing
            save: Whether to save the output video

        Returns:
            Dictionary containing tracking statistics
        """
        source = Path(source)
        if not source.exists():
            raise FileNotFoundError(f"Video not found: {source}")

        # 출력 경로 자동 설정
        # 사용자가 따로 지정 안하면 output/tracked_videos/ 에 저장
        # parents=True 하면 중간 폴더도 자동 생성됨 (이거 몰라서 삽질함...)
        if output_path is None and save:
            output_dir = Path("output/tracked_videos")
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"tracked_{source.name}"

        # 영상 정보 가져오기
        # VideoCapture로 열어서 프레임 수, 해상도, FPS 확인
        cap = cv2.VideoCapture(str(source))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()  # 메모리 누수 방지용 - 꼭 닫아야함!

        # VideoWriter 초기화 (결과 영상 저장용)
        # fourcc 코덱: mp4v 사용 (호환성이 좋음)
        # TODO: H.264(avc1)로 바꾸면 파일 크기 줄어드는데 설치 복잡해서 일단 보류
        writer: cv2.VideoWriter | None = None
        if save and output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        # 통계 추적용 딕셔너리
        # 나중에 벤치마크 돌릴 때 필요함
        stats = {
            "total_frames": 0,           # 처리한 총 프레임 수
            "total_detections": 0,       # 감지된 사람 수 (중복 포함)
            "unique_track_ids": set(),   # 고유 ID 수 (set으로 자동 중복 제거)
            "processing_times": [],      # 각 프레임 처리 시간 (FPS 계산용)
        }

        # 이전 영상 처리 기록 지우기 - 안 하면 궤적이 꼬임
        self.track_history.clear()

        # Process video
        print(f"Processing: {source.name}")
        print(f"Resolution: {width}x{height}, FPS: {fps}, Total frames: {total_frames}")

        import time

        for frame, result in self._track_generator(source):
            start_time = time.perf_counter()

            # Draw tracking results
            annotated_frame = self._draw_tracks(frame, result)

            # Update statistics
            stats["total_frames"] += 1
            if result.boxes is not None:
                stats["total_detections"] += len(result.boxes)
                if result.boxes.id is not None:
                    track_ids = result.boxes.id.cpu().numpy().astype(int)
                    stats["unique_track_ids"].update(track_ids.tolist())

            elapsed = time.perf_counter() - start_time
            stats["processing_times"].append(elapsed)

            # 진행 상황 표시 (100프레임마다)
            # 너무 자주 찍으면 로그 난장판 되고, 너무 가끔 찍으면 답답함
            if stats["total_frames"] % 100 == 0:
                # 최근 100프레임 기준으로 평균 FPS 계산 (실시간 변동 반영)
                avg_fps = 1.0 / np.mean(stats["processing_times"][-100:])
                progress = stats["total_frames"] / total_frames * 100
                print(f"Progress: {progress:.1f}% | FPS: {avg_fps:.1f}")

            # Save frame
            if writer:
                writer.write(annotated_frame)

            # Show frame
            if show:
                cv2.imshow("Person Tracking", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        # Cleanup
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        # Finalize statistics
        stats["unique_track_ids"] = len(stats["unique_track_ids"])
        stats["avg_fps"] = 1.0 / np.mean(stats["processing_times"]) if stats["processing_times"] else 0
        stats["output_path"] = str(output_path) if output_path else None

        print(f"\nCompleted!")
        print(f"Total frames: {stats['total_frames']}")
        print(f"Unique tracks: {stats['unique_track_ids']}")
        print(f"Average FPS: {stats['avg_fps']:.2f}")
        if output_path:
            print(f"Output saved to: {output_path}")

        return stats

    def _track_generator(
        self, source: str | Path
    ) -> Generator[tuple[NDArray[np.uint8], Results], None, None]:
        """
        Generate tracking results frame by frame.

        Args:
            source: Path to input video

        Yields:
            Tuple of (frame, result) for each processed frame
        """
        # YOLO 트래킹 시작
        # 중요한 파라미터들:
        results = self.model.track(
            source=str(source),
            tracker=self.tracker_config,        # BoT-SORT 설정 파일
            classes=[0],                        # 0번 클래스 = person만 감지
            conf=self.conf_thresh,              # 신뢰도 임계값 (0.3 추천)
            iou=self.iou_thresh,                # NMS IoU 임계값 (0.5면 적당)
            persist=True,                       # 이거 꼭 True! 프레임 간 ID 유지
            stream=True,                        # 스트림 모드 - 메모리 효율적
            verbose=False,                      # 로그 끄기 (안 그러면 터미널 도배됨)
            device=self.device,
        )

        cap = cv2.VideoCapture(str(source))

        for result in results:
            ret, frame = cap.read()
            if not ret:
                break
            yield frame, result

        cap.release()

    def _draw_tracks(
        self, frame: NDArray[np.uint8], result: Results
    ) -> NDArray[np.uint8]:
        """
        Draw bounding boxes, track IDs, and trails on frame.

        Args:
            frame: Input frame
            result: YOLO tracking result

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        if result.boxes is None or len(result.boxes) == 0:
            return annotated

        # Bounding box와 신뢰도 추출
        # xyxy 포맷: [x1, y1, x2, y2] (좌상단, 우하단 좌표)
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()

        # 트랙 ID 확인
        # 가끔 첫 프레임에서 None 나옴 - 그럴 땐 임시 ID 부여
        if result.boxes.id is not None:
            track_ids = result.boxes.id.cpu().numpy().astype(int)
        else:
            track_ids = np.arange(len(boxes))  # 0, 1, 2, ... 순차 ID

        # 트랙별로 다른 색상 부여 (시각적으로 구분하기 쉽게)
        colors = self._get_color_palette()

        for box, conf, track_id in zip(boxes, confs, track_ids):
            # 좌표를 정수로 변환 (픽셀 단위니까)
            x1, y1, x2, y2 = map(int, box)

            # ID에 따라 색상 선택
            # % 연산으로 순환 (ID가 10 넘어가면 색상 재사용)
            color = colors[track_id % len(colors)]

            # 바운딩 박스 그리기 (두께 2픽셀)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # 라벨 텍스트 준비
            # 형식: "ID:번호 신뢰도" 예) "ID:3 0.95"
            label = f"ID:{track_id} {conf:.2f}"

            # 텍스트 배경 그리기 (안 그리면 영상이랑 겹쳐서 안 보임)
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            # 색칠된 사각형 (fillled = -1)
            cv2.rectangle(
                annotated,
                (x1, y1 - label_h - 10),
                (x1 + label_w, y1),
                color,
                -1  # -1 = 채우기 모드
            )

            # 텍스트 그리기 (흰색으로)
            cv2.putText(
                annotated,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),  # 흰색 (BGR)
                2,
            )

            # 궤적 그리기를 위한 중심점 저장
            # 박스 중심 계산: (좌상단 + 우하단) / 2
            center = ((x1 + x2) // 2, (y1 + y2) // 2)

            # 처음 등장한 ID면 빈 리스트 생성
            if track_id not in self.track_history:
                self.track_history[track_id] = []
            self.track_history[track_id].append(center)

            # 히스토리 길이 제한 (메모리 절약 + 화면 정리)
            # 오래된 점은 버림 (FIFO 방식)
            if len(self.track_history[track_id]) > self.max_history_length:
                self.track_history[track_id].pop(0)

            # 궤적 시각화
            self._draw_trail(annotated, track_id, color)

        return annotated

    def _draw_trail(
        self, frame: NDArray[np.uint8], track_id: int, color: tuple[int, int, int]
    ) -> None:
        """
        Draw movement trail for a track.

        Args:
            frame: Frame to draw on
            track_id: Track ID
            color: Color for the trail
        """
        if track_id not in self.track_history:
            return

        points = self.track_history[track_id]
        if len(points) < 2:
            return  # 점이 2개 미만이면 선을 못 그림

        # 궤적 그리기 - 페이드 효과 적용
        # 왜 페이드냐면: 최근 움직임을 강조하고 오래된 건 흐리게
        # 알파값 계산: 0.0 (처음) → 1.0 (최신)
        for i in range(1, len(points)):
            alpha = i / len(points)  # 점점 진해짐
            thickness = int(2 * alpha) + 1  # 선 두께도 점점 굵어짐

            # 이전 점과 현재 점을 선으로 연결
            cv2.line(
                frame,
                points[i - 1],
                points[i],
                color,
                thickness,
            )

    def _get_color_palette(self) -> list[tuple[int, int, int]]:
        """
        트랙 시각화용 색상 팔레트.

        Returns:
            BGR 색상 튜플 리스트
        """
        # OpenCV는 BGR 순서임 주의! (RGB 아님)
        # 처음에 RGB로 했다가 색깔 이상해서 한참 헤맸음...
        # TODO: 색상 더 추가하면 좋을 듯 (지금은 10개뿐)
        return [
            (255, 0, 0),      # Blue (파랑)
            (0, 255, 0),      # Green (초록)
            (0, 0, 255),      # Red (빨강)
            (255, 255, 0),    # Cyan (청록)
            (255, 0, 255),    # Magenta (자홍)
            (0, 255, 255),    # Yellow (노랑)
            (128, 0, 255),    # Purple (보라)
            (255, 128, 0),    # Orange (주황)
            (0, 128, 255),    # Light Orange (연주황)
            (128, 255, 0),    # Lime (라임)
        ]


def main() -> None:
    """Quick test of PersonTracker."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python tracker.py <video_path>")
        return

    tracker = PersonTracker()
    stats = tracker.process_video(sys.argv[1], show=True)
    print(f"\nStatistics: {stats}")


if __name__ == "__main__":
    main()
