#!/usr/bin/env python3
"""
AI 개발자 포트폴리오 PPT 자동 생성기.

영상에서 핵심 프레임을 추출하고, 메트릭 차트를 생성하여
전문적인 포트폴리오 PPT를 자동으로 생성합니다.

사용법:
    uv run python experiments/generate_portfolio_ppt.py
    uv run python experiments/generate_portfolio_ppt.py --video input_video/2.mp4
"""

import argparse
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import seaborn as sns
from PIL import Image

# 한글 폰트 설정 (macOS)
# 사용 가능한 한글 폰트 찾기
font_list = [f.name for f in fm.fontManager.ttflist if 'Gothic' in f.name or 'Nanum' in f.name or 'Malgun' in f.name]
if 'AppleGothic' in font_list:
    plt.rcParams['font.family'] = 'AppleGothic'
elif 'NanumGothic' in font_list:
    plt.rcParams['font.family'] = 'NanumGothic'
elif font_list:
    plt.rcParams['font.family'] = font_list[0]
plt.rcParams['axes.unicode_minus'] = False
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


# ============================================================================
# 설정
# ============================================================================
@dataclass
class SlideConfig:
    """슬라이드 설정."""
    width: float = 13.333  # inches (16:9)
    height: float = 7.5
    margin: float = 0.5
    title_font_size: int = 36
    subtitle_font_size: int = 24
    body_font_size: int = 18

    # 색상 테마
    primary_color: str = "1E3A5F"      # 진한 남색
    secondary_color: str = "2E86AB"    # 파란색
    accent_color: str = "F18F01"       # 주황색
    success_color: str = "2ECC71"      # 초록
    warning_color: str = "E74C3C"      # 빨강
    bg_color: str = "F8F9FA"           # 밝은 회색


# ============================================================================
# 프레임 추출기
# ============================================================================
class FrameExtractor:
    """영상에서 핵심 프레임 추출."""

    def __init__(self, video_path: str, output_dir: str = "experiments/results/frames"):
        self.video_path = Path(video_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(self.video_path))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    def extract_frame(self, frame_num: int, save_name: str = None) -> np.ndarray:
        """특정 프레임 추출."""
        cap = cv2.VideoCapture(str(self.video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        cap.release()

        if ret and save_name:
            output_path = self.output_dir / f"{save_name}.png"
            cv2.imwrite(str(output_path), frame)
            print(f"  📸 Saved: {output_path}")

        return frame if ret else None

    def extract_key_frames(self) -> dict[str, Path]:
        """주요 프레임들 추출 (문제 정의용)."""
        frames = {}

        # 1. 시작 프레임 (정상 추적)
        frame = self.extract_frame(30, "01_normal_tracking")
        if frame is not None:
            frames["normal"] = self.output_dir / "01_normal_tracking.png"

        # 2. 중간 프레임들 (가림 발생 시점 추정)
        occlusion_candidates = [
            int(self.total_frames * 0.2),
            int(self.total_frames * 0.4),
            int(self.total_frames * 0.6),
            int(self.total_frames * 0.8),
        ]

        for i, frame_num in enumerate(occlusion_candidates):
            name = f"02_scene_{i+1}_frame_{frame_num}"
            frame = self.extract_frame(frame_num, name)
            if frame is not None:
                frames[f"scene_{i+1}"] = self.output_dir / f"{name}.png"

        return frames

    def extract_comparison_frames(
        self,
        tracker_videos: dict[str, str],
        frame_num: int = 500,
    ) -> dict[str, Path]:
        """트래커별 동일 프레임 추출 (비교용)."""
        frames = {}

        for tracker_name, video_path in tracker_videos.items():
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            cap.release()

            if ret:
                name = f"compare_{tracker_name}_frame_{frame_num}"
                output_path = self.output_dir / f"{name}.png"
                cv2.imwrite(str(output_path), frame)
                frames[tracker_name] = output_path
                print(f"  📸 Comparison frame: {output_path}")

        return frames


# ============================================================================
# 차트 생성기
# ============================================================================
class ChartGenerator:
    """메트릭 시각화 차트 생성."""

    def __init__(self, output_dir: str = "experiments/results/charts"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 스타일 설정
        plt.style.use('seaborn-v0_8-whitegrid')
        # 한글 폰트 재설정 (스타일 적용 후)
        font_list = [f.name for f in fm.fontManager.ttflist if 'Gothic' in f.name or 'Nanum' in f.name]
        if 'AppleGothic' in font_list:
            plt.rcParams['font.family'] = 'AppleGothic'
        elif 'NanumGothic' in font_list:
            plt.rcParams['font.family'] = 'NanumGothic'
        elif font_list:
            plt.rcParams['font.family'] = font_list[0]
        plt.rcParams['axes.unicode_minus'] = False

        self.colors = {
            'botsort': '#2E86AB',
            'bytetrack': '#A23B72',
            'ocsort': '#F18F01',
            'deepocsort': '#C73E1D',
        }

    def load_metrics(self, metrics_path: str) -> dict:
        """메트릭 JSON 로드."""
        with open(metrics_path, 'r') as f:
            return json.load(f)

    def create_composite_score_bar(self, metrics: dict) -> Path:
        """Composite Score 바 차트."""
        fig, ax = plt.subplots(figsize=(10, 6))

        scores = metrics['summary']['composite_scores']
        trackers = list(scores.keys())
        values = list(scores.values())
        colors = [self.colors.get(t, '#888888') for t in trackers]

        bars = ax.barh(trackers, values, color=colors, edgecolor='white', linewidth=2)

        # 값 표시
        for bar, val in zip(bars, values):
            ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{val:.3f}', va='center', fontsize=14, fontweight='bold')

        # 최고 점수 강조
        best_idx = values.index(max(values))
        bars[best_idx].set_edgecolor('#FFD700')
        bars[best_idx].set_linewidth(4)

        ax.set_xlabel('종합 점수 (Composite Score)', fontsize=14)
        ax.set_title('트래커별 종합 점수 비교', fontsize=18, fontweight='bold', pad=20)
        ax.set_xlim(0, max(values) * 1.2)

        plt.tight_layout()
        output_path = self.output_dir / "composite_score_bar.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

        return output_path

    def create_metrics_comparison_grouped_bar(self, metrics: dict) -> Path:
        """주요 메트릭 그룹 바 차트."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        trackers = list(metrics['trackers'].keys())
        x = np.arange(len(trackers))
        colors = [self.colors.get(t, '#888888') for t in trackers]

        # 1. ID Switches (낮을수록 좋음)
        ax = axes[0, 0]
        id_switches = [metrics['trackers'][t]['id_metrics']['id_switch_estimate'] for t in trackers]
        bars = ax.bar(x, id_switches, color=colors, edgecolor='white', linewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels([t.upper() for t in trackers], fontsize=11)
        ax.set_ylabel('횟수', fontsize=12)
        ax.set_title('ID 스위치 (낮을수록 좋음)', fontsize=14, fontweight='bold')
        for bar, val in zip(bars, id_switches):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                   str(val), ha='center', fontsize=12, fontweight='bold')

        # 2. FPS (높을수록 좋음)
        ax = axes[0, 1]
        fps_values = [metrics['trackers'][t]['performance']['avg_fps'] for t in trackers]
        bars = ax.bar(x, fps_values, color=colors, edgecolor='white', linewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels([t.upper() for t in trackers], fontsize=11)
        ax.set_ylabel('FPS', fontsize=12)
        ax.set_title('처리 속도 (높을수록 좋음)', fontsize=14, fontweight='bold')
        for bar, val in zip(bars, fps_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                   f'{val:.1f}', ha='center', fontsize=12, fontweight='bold')

        # 3. Fragmentation Score (낮을수록 좋음)
        ax = axes[1, 0]
        frag_scores = [metrics['trackers'][t]['id_metrics']['id_fragmentation_score'] for t in trackers]
        bars = ax.bar(x, frag_scores, color=colors, edgecolor='white', linewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels([t.upper() for t in trackers], fontsize=11)
        ax.set_ylabel('점수', fontsize=12)
        ax.set_title('ID 파편화 점수 (낮을수록 좋음)', fontsize=14, fontweight='bold')
        for bar, val in zip(bars, frag_scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{val:.2f}', ha='center', fontsize=12, fontweight='bold')

        # 4. Avg Track Length (높을수록 좋음)
        ax = axes[1, 1]
        track_lengths = [metrics['trackers'][t]['track_quality']['avg_track_length'] for t in trackers]
        bars = ax.bar(x, track_lengths, color=colors, edgecolor='white', linewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels([t.upper() for t in trackers], fontsize=11)
        ax.set_ylabel('프레임 수', fontsize=12)
        ax.set_title('평균 트랙 길이 (높을수록 좋음)', fontsize=14, fontweight='bold')
        for bar, val in zip(bars, track_lengths):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                   f'{val:.0f}', ha='center', fontsize=12, fontweight='bold')

        plt.tight_layout()
        output_path = self.output_dir / "metrics_comparison.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

        return output_path

    def create_radar_chart(self, metrics: dict) -> Path:
        """레이더 차트 (다차원 비교)."""
        categories = ['ID 안정성', '처리 속도', '트랙 연속성', '검출 커버리지', '저지연']
        N = len(categories)

        # 정규화된 점수 계산 (0-1)
        trackers = list(metrics['trackers'].keys())
        tracker_scores = {}

        for t in trackers:
            data = metrics['trackers'][t]
            # 점수 계산 (각 메트릭 정규화)
            id_stability = 1 - (data['id_metrics']['id_switch_estimate'] / 30)  # 30을 최대로 가정
            speed = data['performance']['avg_fps'] / 25  # 25 FPS 기준
            continuity = data['track_quality']['track_continuity']
            coverage = min(data['track_quality']['coverage_rate'] / 5, 1)  # 5명 기준
            low_latency = 1 - (data['performance']['latency_p95_ms'] / 150)  # 150ms 기준

            tracker_scores[t] = [
                max(0, min(1, id_stability)),
                max(0, min(1, speed)),
                max(0, min(1, continuity)),
                max(0, min(1, coverage)),
                max(0, min(1, low_latency)),
            ]

        # 레이더 차트 생성
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # 닫기

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

        for tracker, scores in tracker_scores.items():
            values = scores + scores[:1]
            ax.plot(angles, values, 'o-', linewidth=2, label=tracker.upper(),
                   color=self.colors.get(tracker, '#888888'))
            ax.fill(angles, values, alpha=0.25, color=self.colors.get(tracker, '#888888'))

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=12)
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12)
        ax.set_title('트래커 다차원 성능 비교', fontsize=16, fontweight='bold', pad=20)

        plt.tight_layout()
        output_path = self.output_dir / "radar_chart.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

        return output_path

    def create_latency_distribution(self, metrics: dict) -> Path:
        """레이턴시 분포 차트."""
        fig, ax = plt.subplots(figsize=(12, 6))

        trackers = list(metrics['trackers'].keys())
        x = np.arange(len(trackers))
        width = 0.2

        # 레이턴시 값들
        mean_vals = [metrics['trackers'][t]['performance']['latency_mean_ms'] for t in trackers]
        p50_vals = [metrics['trackers'][t]['performance']['latency_p50_ms'] for t in trackers]
        p95_vals = [metrics['trackers'][t]['performance']['latency_p95_ms'] for t in trackers]
        p99_vals = [metrics['trackers'][t]['performance']['latency_p99_ms'] for t in trackers]

        ax.bar(x - 1.5*width, mean_vals, width, label='Mean', color='#3498DB', edgecolor='white')
        ax.bar(x - 0.5*width, p50_vals, width, label='P50', color='#2ECC71', edgecolor='white')
        ax.bar(x + 0.5*width, p95_vals, width, label='P95', color='#F39C12', edgecolor='white')
        ax.bar(x + 1.5*width, p99_vals, width, label='P99', color='#E74C3C', edgecolor='white')

        ax.set_xlabel('트래커', fontsize=14)
        ax.set_ylabel('지연 시간 (ms)', fontsize=14)
        ax.set_title('트래커별 지연 시간 분포', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([t.upper() for t in trackers], fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        output_path = self.output_dir / "latency_distribution.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

        return output_path

    def create_reid_comparison_chart(self, metrics: dict) -> Path:
        """ReID 유무에 따른 성능 비교."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # ReID 사용 여부로 분류
        reid_trackers = ['botsort', 'deepocsort']
        no_reid_trackers = ['bytetrack', 'ocsort']

        # 왼쪽: ID Switches
        ax = axes[0]
        reid_ids = [metrics['trackers'][t]['id_metrics']['id_switch_estimate']
                   for t in reid_trackers if t in metrics['trackers']]
        no_reid_ids = [metrics['trackers'][t]['id_metrics']['id_switch_estimate']
                      for t in no_reid_trackers if t in metrics['trackers']]

        x = [0, 1]
        colors = ['#E74C3C', '#2ECC71']
        bars = ax.bar(x, [np.mean(reid_ids), np.mean(no_reid_ids)],
                     color=colors, edgecolor='white', linewidth=2, width=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(['ReID 사용\n(BoT-SORT, DeepOcSORT)', 'ReID 미사용\n(ByteTrack, OC-SORT)'], fontsize=11)
        ax.set_ylabel('평균 ID 스위치', fontsize=12)
        ax.set_title('ReID가 ID 스위치에 미치는 영향', fontsize=14, fontweight='bold')
        for bar, val in zip(bars, [np.mean(reid_ids), np.mean(no_reid_ids)]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                   f'{val:.1f}', ha='center', fontsize=14, fontweight='bold')

        # 오른쪽: FPS
        ax = axes[1]
        reid_fps = [metrics['trackers'][t]['performance']['avg_fps']
                   for t in reid_trackers if t in metrics['trackers']]
        no_reid_fps = [metrics['trackers'][t]['performance']['avg_fps']
                      for t in no_reid_trackers if t in metrics['trackers']]

        bars = ax.bar(x, [np.mean(reid_fps), np.mean(no_reid_fps)],
                     color=colors, edgecolor='white', linewidth=2, width=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(['ReID 사용\n(BoT-SORT, DeepOcSORT)', 'ReID 미사용\n(ByteTrack, OC-SORT)'], fontsize=11)
        ax.set_ylabel('평균 FPS', fontsize=12)
        ax.set_title('ReID가 처리 속도에 미치는 영향', fontsize=14, fontweight='bold')
        for bar, val in zip(bars, [np.mean(reid_fps), np.mean(no_reid_fps)]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                   f'{val:.1f}', ha='center', fontsize=14, fontweight='bold')

        plt.tight_layout()
        output_path = self.output_dir / "reid_comparison.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

        return output_path

    def create_architecture_diagram(self) -> Path:
        """시스템 아키텍처 다이어그램."""
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.set_xlim(0, 14)
        ax.set_ylim(0, 8)
        ax.axis('off')

        # 박스 스타일
        box_props = dict(boxstyle='round,pad=0.5', facecolor='#2E86AB', edgecolor='white', linewidth=2)
        box_props2 = dict(boxstyle='round,pad=0.5', facecolor='#F18F01', edgecolor='white', linewidth=2)
        box_props3 = dict(boxstyle='round,pad=0.5', facecolor='#2ECC71', edgecolor='white', linewidth=2)

        # 입력
        ax.text(1.5, 6.5, '영상 입력', fontsize=14, ha='center', va='center',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='#95A5A6', edgecolor='white', linewidth=2),
               color='white', fontweight='bold')

        # Detection
        ax.text(4.5, 6.5, 'YOLOv11n\n객체 검출', fontsize=12, ha='center', va='center',
               bbox=box_props, color='white', fontweight='bold')

        # Trackers
        ax.text(7.5, 7, 'BoT-SORT', fontsize=10, ha='center', va='center',
               bbox=box_props2, color='white', fontweight='bold')
        ax.text(7.5, 6, 'ByteTrack', fontsize=10, ha='center', va='center',
               bbox=box_props2, color='white', fontweight='bold')
        ax.text(9.5, 7, 'OC-SORT', fontsize=10, ha='center', va='center',
               bbox=box_props2, color='white', fontweight='bold')
        ax.text(9.5, 6, 'DeepOcSORT', fontsize=10, ha='center', va='center',
               bbox=box_props2, color='white', fontweight='bold')

        # 평가
        ax.text(12, 6.5, '메트릭\n평가', fontsize=12, ha='center', va='center',
               bbox=box_props3, color='white', fontweight='bold')

        # 화살표
        ax.annotate('', xy=(3.2, 6.5), xytext=(2.5, 6.5),
                   arrowprops=dict(arrowstyle='->', color='#333', lw=2))
        ax.annotate('', xy=(6.5, 6.5), xytext=(5.7, 6.5),
                   arrowprops=dict(arrowstyle='->', color='#333', lw=2))
        ax.annotate('', xy=(10.8, 6.5), xytext=(10.2, 6.5),
                   arrowprops=dict(arrowstyle='->', color='#333', lw=2))

        # 하단 상세 설명
        ax.text(7, 4.5, '시스템 구성 요소', fontsize=16, ha='center', fontweight='bold')

        # 컴포넌트 박스들
        components = [
            ('객체 검출\n• YOLOv11n (nano)\n• Person 클래스만\n• 실시간 처리 가능', 2, 2.5),
            ('다중 객체 추적\n• 4개 SOTA 트래커\n• 모션 기반\n• 외형 기반', 5.5, 2.5),
            ('성능 평가\n• 커스텀 메트릭\n• 종합 점수\n• 통계 분석', 9, 2.5),
            ('결과 출력\n• 추적 영상\n• JSON 리포트\n• 시각화', 12.5, 2.5),
        ]

        for text, x, y in components:
            ax.text(x, y, text, fontsize=10, ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='#ECF0F1', edgecolor='#BDC3C7', linewidth=1),
                   color='#2C3E50')

        ax.set_title('시스템 아키텍처: 사람 검출 및 추적 솔루션',
                    fontsize=18, fontweight='bold', pad=20)

        plt.tight_layout()
        output_path = self.output_dir / "architecture_diagram.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

        return output_path


# ============================================================================
# PPT 생성기
# ============================================================================
class PortfolioPPTGenerator:
    """포트폴리오 PPT 생성."""

    def __init__(
        self,
        metrics_path: str = "experiments/results/metrics_evaluation.json",
        output_path: str = "experiments/results/portfolio_presentation.pptx",
    ):
        self.metrics_path = Path(metrics_path)
        self.output_path = Path(output_path)
        self.config = SlideConfig()

        # 메트릭 로드
        with open(self.metrics_path, 'r') as f:
            self.metrics = json.load(f)

        # PPT 생성
        self.prs = Presentation()
        self.prs.slide_width = Inches(self.config.width)
        self.prs.slide_height = Inches(self.config.height)

        # 차트 생성기
        self.chart_gen = ChartGenerator()

    def _add_title_slide(self, title: str, subtitle: str = ""):
        """타이틀 슬라이드 추가."""
        slide_layout = self.prs.slide_layouts[6]  # Blank
        slide = self.prs.slides.add_slide(slide_layout)

        # 배경색 (그라데이션 효과 대신 단색)
        background = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, 0, 0,
            Inches(self.config.width), Inches(self.config.height)
        )
        background.fill.solid()
        background.fill.fore_color.rgb = RGBColor.from_string(self.config.primary_color)
        background.line.fill.background()

        # 타이틀
        title_box = slide.shapes.add_textbox(
            Inches(0.5), Inches(2.5),
            Inches(self.config.width - 1), Inches(1.5)
        )
        tf = title_box.text_frame
        tf.paragraphs[0].text = title
        tf.paragraphs[0].font.size = Pt(44)
        tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor.from_string("FFFFFF")
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER

        # 서브타이틀
        if subtitle:
            subtitle_box = slide.shapes.add_textbox(
                Inches(0.5), Inches(4.2),
                Inches(self.config.width - 1), Inches(1)
            )
            tf = subtitle_box.text_frame
            tf.paragraphs[0].text = subtitle
            tf.paragraphs[0].font.size = Pt(24)
            tf.paragraphs[0].font.color.rgb = RGBColor.from_string("CCCCCC")
            tf.paragraphs[0].alignment = PP_ALIGN.CENTER

        return slide

    def _add_content_slide(self, title: str, content_items: list[str] = None, image_path: str = None):
        """콘텐츠 슬라이드 추가."""
        slide_layout = self.prs.slide_layouts[6]  # Blank
        slide = self.prs.slides.add_slide(slide_layout)

        # 타이틀 배경
        title_bg = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, 0, 0,
            Inches(self.config.width), Inches(1.2)
        )
        title_bg.fill.solid()
        title_bg.fill.fore_color.rgb = RGBColor.from_string(self.config.primary_color)
        title_bg.line.fill.background()

        # 타이틀 텍스트
        title_box = slide.shapes.add_textbox(
            Inches(0.5), Inches(0.3),
            Inches(self.config.width - 1), Inches(0.8)
        )
        tf = title_box.text_frame
        tf.paragraphs[0].text = title
        tf.paragraphs[0].font.size = Pt(32)
        tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor.from_string("FFFFFF")

        # 콘텐츠
        if content_items and image_path:
            # 좌우 분할
            content_box = slide.shapes.add_textbox(
                Inches(0.5), Inches(1.5),
                Inches(6), Inches(5.5)
            )
            tf = content_box.text_frame
            tf.word_wrap = True

            for i, item in enumerate(content_items):
                if i == 0:
                    p = tf.paragraphs[0]
                else:
                    p = tf.add_paragraph()
                p.text = f"• {item}"
                p.font.size = Pt(16)
                p.font.color.rgb = RGBColor.from_string("333333")
                p.space_after = Pt(12)

            # 이미지
            slide.shapes.add_picture(
                str(image_path),
                Inches(7), Inches(1.5),
                width=Inches(5.8)
            )

        elif content_items:
            # 텍스트만
            content_box = slide.shapes.add_textbox(
                Inches(0.5), Inches(1.5),
                Inches(self.config.width - 1), Inches(5.5)
            )
            tf = content_box.text_frame
            tf.word_wrap = True

            for i, item in enumerate(content_items):
                if i == 0:
                    p = tf.paragraphs[0]
                else:
                    p = tf.add_paragraph()
                p.text = f"• {item}"
                p.font.size = Pt(18)
                p.font.color.rgb = RGBColor.from_string("333333")
                p.space_after = Pt(14)

        elif image_path:
            # 이미지만 (중앙 배치)
            slide.shapes.add_picture(
                str(image_path),
                Inches(1), Inches(1.5),
                width=Inches(11)
            )

        return slide

    def _add_two_column_slide(self, title: str, left_title: str, left_items: list[str],
                              right_title: str, right_items: list[str]):
        """2단 비교 슬라이드."""
        slide_layout = self.prs.slide_layouts[6]
        slide = self.prs.slides.add_slide(slide_layout)

        # 타이틀 배경
        title_bg = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, 0, 0,
            Inches(self.config.width), Inches(1.2)
        )
        title_bg.fill.solid()
        title_bg.fill.fore_color.rgb = RGBColor.from_string(self.config.primary_color)
        title_bg.line.fill.background()

        # 타이틀
        title_box = slide.shapes.add_textbox(
            Inches(0.5), Inches(0.3),
            Inches(self.config.width - 1), Inches(0.8)
        )
        tf = title_box.text_frame
        tf.paragraphs[0].text = title
        tf.paragraphs[0].font.size = Pt(32)
        tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor.from_string("FFFFFF")

        # 좌측 컬럼
        left_box = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(0.5), Inches(1.5),
            Inches(6), Inches(5.5)
        )
        left_box.fill.solid()
        left_box.fill.fore_color.rgb = RGBColor.from_string("E8F4FD")
        left_box.line.color.rgb = RGBColor.from_string(self.config.secondary_color)

        left_title_box = slide.shapes.add_textbox(
            Inches(0.7), Inches(1.7),
            Inches(5.5), Inches(0.6)
        )
        tf = left_title_box.text_frame
        tf.paragraphs[0].text = left_title
        tf.paragraphs[0].font.size = Pt(20)
        tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor.from_string(self.config.secondary_color)

        left_content = slide.shapes.add_textbox(
            Inches(0.7), Inches(2.4),
            Inches(5.5), Inches(4.3)
        )
        tf = left_content.text_frame
        tf.word_wrap = True
        for i, item in enumerate(left_items):
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = f"• {item}"
            p.font.size = Pt(14)
            p.font.color.rgb = RGBColor.from_string("333333")
            p.space_after = Pt(8)

        # 우측 컬럼
        right_box = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(6.8), Inches(1.5),
            Inches(6), Inches(5.5)
        )
        right_box.fill.solid()
        right_box.fill.fore_color.rgb = RGBColor.from_string("FEF3E2")
        right_box.line.color.rgb = RGBColor.from_string(self.config.accent_color)

        right_title_box = slide.shapes.add_textbox(
            Inches(7), Inches(1.7),
            Inches(5.5), Inches(0.6)
        )
        tf = right_title_box.text_frame
        tf.paragraphs[0].text = right_title
        tf.paragraphs[0].font.size = Pt(20)
        tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor.from_string(self.config.accent_color)

        right_content = slide.shapes.add_textbox(
            Inches(7), Inches(2.4),
            Inches(5.5), Inches(4.3)
        )
        tf = right_content.text_frame
        tf.word_wrap = True
        for i, item in enumerate(right_items):
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = f"• {item}"
            p.font.size = Pt(14)
            p.font.color.rgb = RGBColor.from_string("333333")
            p.space_after = Pt(8)

        return slide

    def _add_image_slide(self, title: str, image_path: str, caption: str = ""):
        """이미지 중심 슬라이드."""
        slide_layout = self.prs.slide_layouts[6]
        slide = self.prs.slides.add_slide(slide_layout)

        # 타이틀 배경
        title_bg = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, 0, 0,
            Inches(self.config.width), Inches(1.0)
        )
        title_bg.fill.solid()
        title_bg.fill.fore_color.rgb = RGBColor.from_string(self.config.primary_color)
        title_bg.line.fill.background()

        # 타이틀
        title_box = slide.shapes.add_textbox(
            Inches(0.5), Inches(0.2),
            Inches(self.config.width - 1), Inches(0.6)
        )
        tf = title_box.text_frame
        tf.paragraphs[0].text = title
        tf.paragraphs[0].font.size = Pt(28)
        tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor.from_string("FFFFFF")

        # 이미지
        if Path(image_path).exists():
            slide.shapes.add_picture(
                str(image_path),
                Inches(0.5), Inches(1.2),
                width=Inches(12.3)
            )

        # 캡션
        if caption:
            caption_box = slide.shapes.add_textbox(
                Inches(0.5), Inches(6.8),
                Inches(self.config.width - 1), Inches(0.5)
            )
            tf = caption_box.text_frame
            tf.paragraphs[0].text = caption
            tf.paragraphs[0].font.size = Pt(12)
            tf.paragraphs[0].font.italic = True
            tf.paragraphs[0].font.color.rgb = RGBColor.from_string("666666")
            tf.paragraphs[0].alignment = PP_ALIGN.CENTER

        return slide

    def _add_key_insight_slide(self, title: str, insight_title: str,
                               points: list[str], conclusion: str):
        """핵심 인사이트 강조 슬라이드."""
        slide_layout = self.prs.slide_layouts[6]
        slide = self.prs.slides.add_slide(slide_layout)

        # 타이틀 배경
        title_bg = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, 0, 0,
            Inches(self.config.width), Inches(1.0)
        )
        title_bg.fill.solid()
        title_bg.fill.fore_color.rgb = RGBColor.from_string(self.config.primary_color)
        title_bg.line.fill.background()

        # 타이틀
        title_box = slide.shapes.add_textbox(
            Inches(0.5), Inches(0.2),
            Inches(self.config.width - 1), Inches(0.6)
        )
        tf = title_box.text_frame
        tf.paragraphs[0].text = title
        tf.paragraphs[0].font.size = Pt(28)
        tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor.from_string("FFFFFF")

        # 인사이트 박스
        insight_box = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(1), Inches(1.5),
            Inches(11.3), Inches(4.5)
        )
        insight_box.fill.solid()
        insight_box.fill.fore_color.rgb = RGBColor.from_string("FFF8E7")
        insight_box.line.color.rgb = RGBColor.from_string(self.config.accent_color)
        insight_box.line.width = Pt(3)

        # 인사이트 타이틀
        insight_title_box = slide.shapes.add_textbox(
            Inches(1.3), Inches(1.8),
            Inches(10.7), Inches(0.8)
        )
        tf = insight_title_box.text_frame
        tf.paragraphs[0].text = f"💡 {insight_title}"
        tf.paragraphs[0].font.size = Pt(24)
        tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor.from_string(self.config.accent_color)

        # 포인트들
        points_box = slide.shapes.add_textbox(
            Inches(1.5), Inches(2.7),
            Inches(10.3), Inches(2.5)
        )
        tf = points_box.text_frame
        tf.word_wrap = True
        for i, point in enumerate(points):
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = f"→ {point}"
            p.font.size = Pt(16)
            p.font.color.rgb = RGBColor.from_string("333333")
            p.space_after = Pt(10)

        # 결론
        conclusion_box = slide.shapes.add_textbox(
            Inches(1.3), Inches(5.2),
            Inches(10.7), Inches(0.6)
        )
        tf = conclusion_box.text_frame
        tf.paragraphs[0].text = f"∴ {conclusion}"
        tf.paragraphs[0].font.size = Pt(18)
        tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor.from_string(self.config.primary_color)

        return slide

    def generate(self):
        """전체 PPT 생성."""
        print("\n" + "=" * 60)
        print("📊 Generating Portfolio PPT")
        print("=" * 60)

        # 1. 차트 생성
        print("\n📈 Generating charts...")
        charts = {
            'composite': self.chart_gen.create_composite_score_bar(self.metrics),
            'metrics': self.chart_gen.create_metrics_comparison_grouped_bar(self.metrics),
            'radar': self.chart_gen.create_radar_chart(self.metrics),
            'latency': self.chart_gen.create_latency_distribution(self.metrics),
            'reid': self.chart_gen.create_reid_comparison_chart(self.metrics),
            'architecture': self.chart_gen.create_architecture_diagram(),
        }

        # 2. 슬라이드 생성
        print("\n📑 Creating slides...")

        # ===== 표지 =====
        self._add_title_slide(
            "사람 검출 및 추적 솔루션",
            "댄스 퍼포먼스 영상을 위한 다중 객체 추적 시스템"
        )

        # ===== 목차 =====
        self._add_content_slide(
            "목차",
            [
                "1. 프로젝트 요약",
                "2. 문제 정의 - 왜 어려운 문제인가?",
                "3. 기술적 접근 - 솔루션 설계",
                "4. 실험 설계 - 평가 프레임워크",
                "5. 결과 및 분석 - 정량적 비교",
                "6. 핵심 인사이트 - 발견한 것들",
                "7. 엔지니어링 - 코드 품질",
                "8. 결론 및 향후 계획",
            ]
        )

        # ===== 1. Executive Summary =====
        self._add_title_slide(
            "1. 프로젝트 요약",
            "개요 및 핵심 결과"
        )

        best_tracker = self.metrics['summary']['best_tracker']
        best_score = self.metrics['summary']['composite_scores'][best_tracker]

        self._add_content_slide(
            "프로젝트 요약",
            [
                f"문제: 댄스 영상에서 빈번한 가림(Occlusion) 상황의 다중 인물 추적",
                f"솔루션: YOLOv11n + 4개 SOTA 트래커 비교 분석",
                f"데이터셋: 댄서 5명, 1,311 프레임, 빈번한 교차 시나리오",
                f"최고 결과: {best_tracker.upper()} (종합 점수: {best_score:.3f})",
                f"핵심 발견: 유사 의상 시나리오에서 모션 기반 추적이 ReID보다 우수",
                f"기술 스택: Python, Ultralytics, BoxMOT, OpenCV",
            ]
        )

        # ===== 2. Problem Definition =====
        self._add_title_slide(
            "2. 문제 정의",
            "댄서 추적이 왜 어려운가?"
        )

        self._add_two_column_slide(
            "일반 MOT vs 댄스 트래킹",
            "일반 MOT (상대적으로 쉬움)",
            [
                "인물별 뚜렷한 외형 차이",
                "예측 가능한 선형 움직임",
                "가림 현상이 드물고 짧음",
                "느린 이동 속도",
                "단일 인물 추적도 OK",
            ],
            "댄스 트래킹 (어려움)",
            [
                "유사하거나 동일한 의상",
                "빠르고 비선형적인 움직임",
                "빈번하고 긴 교차 상황",
                "회전, 점프, 급정지",
                "모든 댄서가 동등하게 중요",
            ]
        )

        self._add_content_slide(
            "기술적 도전 과제",
            [
                "1. 빈번한 가림: 댄서들이 3-5초마다 서로 교차",
                "2. 유사한 외형: 같은 의상, 비슷한 체형 → ReID 혼란",
                "3. 빠른 동작: 급격한 포즈 변화로 IoU 기반 매칭 실패",
                "4. ID 일관성: 단 한 번의 ID 스위치가 전체 분석 무효화",
                "5. 실시간 요구사항: 댄스 분석에는 저지연 처리 필수",
            ]
        )

        # ===== 3. Technical Approach =====
        self._add_title_slide(
            "3. 기술적 접근",
            "시스템 아키텍처 및 설계 결정"
        )

        self._add_image_slide(
            "시스템 아키텍처",
            str(charts['architecture']),
            "YOLOv11n 검출 → 다중 트래커 비교 → 메트릭 평가"
        )

        self._add_two_column_slide(
            "트래커 선택 근거",
            "모션 기반 트래커",
            [
                "ByteTrack: 저신뢰도 검출 활용",
                "OC-SORT: 관측 중심 + 관성 모델링",
                "장점: 빠름, 외형 의존성 없음",
                "단점: 긴 가림 상황에서 취약",
            ],
            "외형 기반 트래커",
            [
                "BoT-SORT: 모션 + ReID + 카메라 보정",
                "DeepOcSORT: OC-SORT + 적응형 ReID",
                "장점: 외형으로 가림 상황 대응",
                "단점: 느림, 유사 의상에 혼란",
            ]
        )

        # ===== 4. Experiment Design =====
        self._add_title_slide(
            "4. 실험 설계",
            "커스텀 평가 프레임워크"
        )

        self._add_content_slide(
            "왜 커스텀 메트릭인가?",
            [
                "표준 MOTA/IDF1은 Ground Truth 어노테이션 필요 (비용 높음)",
                "우리의 초점: 단순 검출 정확도보다 ID 일관성",
                "도메인 특수성: 댄스는 전 구간 안정적 ID 필수",
                "솔루션: GT 라벨 없이 추정 기반 메트릭 설계",
                "",
                "설계한 커스텀 메트릭:",
                "  • ID 스위치 추정: unique_ids - expected_persons",
                "  • ID 파편화 점수: 1 - (expected / unique_ids)",
                "  • 트랙 연속성: max_track_length / total_frames",
                "  • 종합 점수: 모든 메트릭의 가중 합산",
            ]
        )

        self._add_content_slide(
            "종합 점수 계산 공식",
            [
                "종합 점수 = 정규화된 메트릭의 가중 합",
                "",
                "가중치 (도메인 최적화):",
                "  • ID 스위치 영향: 30% (분석에 가장 중요)",
                "  • 트랙 연속성: 30% (안정적 추적 우선)",
                "  • 처리 속도: 20% (실시간 처리 능력)",
                "  • 커버리지: 20% (검출 완전성)",
                "",
                "왜 이런 가중치인가?",
                "  → ID 안정성은 안무 분석에 필수",
                "  → 속도는 실시간 퍼포먼스 피드백에 중요",
            ]
        )

        # ===== 5. Results =====
        self._add_title_slide(
            "5. 결과 및 분석",
            "정량적 비교"
        )

        self._add_image_slide(
            "종합 점수 순위",
            str(charts['composite']),
            f"최고 성능: {best_tracker.upper()} (점수: {best_score:.3f})"
        )

        self._add_image_slide(
            "상세 메트릭 비교",
            str(charts['metrics']),
            "ID 스위치/파편화는 낮을수록 좋음 | FPS/트랙 길이는 높을수록 좋음"
        )

        self._add_image_slide(
            "다차원 분석",
            str(charts['radar']),
            "5개 차원의 정규화 점수: ID 안정성, 속도, 연속성, 커버리지, 지연시간"
        )

        self._add_image_slide(
            "지연 시간 분포",
            str(charts['latency']),
            "P95 지연 시간이 실시간 애플리케이션에 중요"
        )

        # ===== 6. Key Insights =====
        self._add_title_slide(
            "6. 핵심 인사이트",
            "실험에서 발견한 것들"
        )

        self._add_image_slide(
            "ReID 영향 분석",
            str(charts['reid']),
            "놀라운 발견: ReID가 항상 도움이 되지는 않는다!"
        )

        self._add_key_insight_slide(
            "인사이트 #1: ReID가 항상 좋은 것은 아니다",
            "실험에서 발견한 반직관적 결과",
            [
                "DeepOcSORT (ReID 사용)가 OC-SORT (ReID 미사용)보다 성능이 낮음",
                "원인: 유사한 의상 → ReID 특징이 노이즈로 작용",
                "ReID는 인물별 외형이 뚜렷할 때 효과적",
                "댄스 영상: 모두 비슷해 보임 → 모션 기반이 더 신뢰성 높음",
            ],
            "도메인 특성 > 복잡한 알고리즘"
        )

        self._add_key_insight_slide(
            "인사이트 #2: 댄스에는 모션 기반이 승리",
            "OC-SORT의 관성 모델링이 댄스 물리학과 일치",
            [
                "댄서는 관성의 법칙을 따름 (물리적 제약)",
                "OC-SORT는 속도 관성으로 위치 예측",
                "짧은 가림 동안: 예측이 정확하게 유지됨",
                "빠른 처리 (21.5 FPS)로 실시간 사용 가능",
            ],
            "단순한 물리 기반 모델이 이 도메인에서는 복잡한 딥러닝을 이김"
        )

        # ===== 7. Engineering =====
        self._add_title_slide(
            "7. 엔지니어링",
            "코드 품질 및 모범 사례"
        )

        self._add_content_slide(
            "프로젝트 구조",
            [
                "src/           # 핵심 라이브러리 코드",
                "  ├── tracker.py      # 메인 추적 로직",
                "  ├── visualization.py # 출력 렌더링",
                "  └── benchmark.py     # 성능 테스트",
                "",
                "experiments/   # 실험 코드",
                "  ├── tracker_comparison.py  # 다중 트래커 평가",
                "  ├── metrics_evaluation.py  # 커스텀 메트릭 프레임워크",
                "  └── results/               # JSON + 영상 출력",
                "",
                "configs/       # YAML 설정 파일",
                "  └── botsort.yaml           # 트래커 파라미터",
            ]
        )

        self._add_content_slide(
            "디버깅 사례: BoxMOT 칼만 필터 버그",
            [
                "문제: 프레임 72에서 칼만 필터 오류로 크래시",
                "",
                "조사 과정:",
                "  1. 스택 트레이스 → 칼만 필터 차원 불일치",
                "  2. 근본 원인 → BoxMOT는 float64 기대, float32 전달됨",
                "  3. BoxMOT GitHub 이슈에서 확인",
                "",
                "해결책:",
                "  dets = np.ascontiguousarray(dets, dtype=np.float64)",
                "",
                "결과: 전체 1,311 프레임 성공적으로 처리",
                "",
                "교훈: 문서뿐만 아니라 라이브러리 소스 코드도 읽어야 함",
            ]
        )

        # ===== 8. Conclusion =====
        self._add_title_slide(
            "8. 결론",
            "요약 및 향후 계획"
        )

        self._add_two_column_slide(
            "요약 및 한계점",
            "성과",
            [
                "4개 SOTA 트래커의 체계적 비교",
                "댄스 영상용 커스텀 평가 프레임워크",
                "ReID 효과에 대한 반직관적 인사이트",
                "프로덕션 레디 코드 및 영상 출력",
                "디버깅 및 문제 해결 과정 문서화",
            ],
            "한계점",
            [
                "Ground Truth 없음 (추정 기반 평가)",
                "단일 영상 데이터셋 (다양성 제한)",
                "CPU 전용 테스트 (GPU 가속 미사용)",
                "고정된 파라미터 설정",
                "포즈 기반 ID 구분 미적용",
            ]
        )

        self._add_content_slide(
            "향후 개선 방향",
            [
                "1. Ground Truth 어노테이션: 정확한 MOTA/IDF1 평가 가능",
                "2. 포즈 기반 ID: 스켈레톤 키포인트로 구분",
                "3. 적응형 ReID: 도메인 특화 외형 모델 학습",
                "4. GPU 최적화: 진정한 실시간 성능 달성",
                "5. 다중 카메라: 무대 전체 커버리지 확장",
                "6. 행동 인식: 안무 분석과 통합",
            ]
        )

        # ===== 마무리 =====
        self._add_title_slide(
            "감사합니다",
            "질문이 있으신가요?"
        )

        # 3. 저장
        self.prs.save(self.output_path)
        print(f"\n✅ PPT saved to: {self.output_path}")

        return self.output_path


# ============================================================================
# 메인
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Generate Portfolio PPT")
    parser.add_argument(
        "--metrics",
        type=str,
        default="experiments/results/metrics_evaluation.json",
        help="Path to metrics JSON file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="experiments/results/portfolio_presentation.pptx",
        help="Output PPT path",
    )
    parser.add_argument(
        "--video",
        type=str,
        default="input_video/2.mp4",
        help="Video path for frame extraction",
    )
    args = parser.parse_args()

    # PPT 생성
    generator = PortfolioPPTGenerator(
        metrics_path=args.metrics,
        output_path=args.output,
    )
    generator.generate()

    # 프레임 추출 (옵션)
    print("\n📸 Extracting key frames...")
    extractor = FrameExtractor(args.video)
    frames = extractor.extract_key_frames()
    print(f"  Extracted {len(frames)} frames")


if __name__ == "__main__":
    main()
