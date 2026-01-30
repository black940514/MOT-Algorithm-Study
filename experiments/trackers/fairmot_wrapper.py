"""
FairMOT Wrapper for unified tracker comparison.

FairMOT: "A Simple Baseline for Multi-Object Tracking" (Zhang et al., IJCV 2021)
https://arxiv.org/abs/2004.01888

This wrapper integrates FairMOT into the unified comparison framework.

Note:
- FairMOT uses its own CenterNet-based detection (not YOLOv11)
- Results may differ from other trackers due to different detection backbone
- Requires separate FairMOT installation (see setup instructions below)

Setup Instructions:
1. Clone FairMOT repository:
   git clone https://github.com/ifzhang/FairMOT.git external/FairMOT

2. Download pretrained model:
   mkdir -p models
   wget https://drive.google.com/fairmot_dla34.pth -O models/fairmot_dla34.pth

3. Install dependencies:
   pip install cython_bbox DCNv2
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np


class FairMOTWrapper:
    """
    Wrapper for FairMOT tracker with unified interface.

    This wrapper provides the same interface as other trackers:
    - update(detections, img) -> tracks

    Note: FairMOT performs its own detection, so the `detections` parameter
    is ignored. Only the `img` parameter is used.
    """

    def __init__(
        self,
        model_path: str | Path = "models/fairmot_dla34.pth",
        conf_thres: float = 0.4,
        track_buffer: int = 30,
        fairmot_path: str | Path | None = None,
    ):
        """
        Initialize FairMOT wrapper.

        Args:
            model_path: Path to FairMOT model weights
            conf_thres: Detection confidence threshold
            track_buffer: Track buffer size (max frames without detection)
            fairmot_path: Path to FairMOT repository (auto-detected if None)
        """
        self.model_path = Path(model_path)
        self.conf_thres = conf_thres
        self.track_buffer = track_buffer
        self.tracker = None
        self.frame_count = 0

        # Auto-detect FairMOT path
        if fairmot_path is None:
            possible_paths = [
                Path(__file__).parent.parent.parent / "external" / "FairMOT",
                Path(__file__).parent.parent.parent / "FairMOT",
                Path.home() / "FairMOT",
            ]
            for p in possible_paths:
                if p.exists():
                    fairmot_path = p
                    break

        self.fairmot_path = Path(fairmot_path) if fairmot_path else None
        self._initialized = False

    def _initialize(self) -> bool:
        """
        Lazy initialization of FairMOT.

        Returns:
            True if initialization successful, False otherwise
        """
        if self._initialized:
            return True

        if self.fairmot_path is None or not self.fairmot_path.exists():
            print(f"FairMOT not found. Please install it first.")
            print("  git clone https://github.com/ifzhang/FairMOT.git external/FairMOT")
            return False

        if not self.model_path.exists():
            print(f"FairMOT model not found at {self.model_path}")
            print("  Please download from: https://github.com/ifzhang/FairMOT")
            return False

        try:
            # Add FairMOT to path
            fairmot_src = self.fairmot_path / "src"
            fairmot_lib = fairmot_src / "lib"
            fairmot_models = fairmot_lib / "models"

            # Add FairMOT lib FIRST (critical for utils/ package resolution)
            # This ensures utils/, tracker/, models/ are found correctly
            if str(fairmot_lib) not in sys.path:
                sys.path.insert(0, str(fairmot_lib))

            # Register dcn_v2 module from our compatibility layer
            import importlib.util
            dcn_path = fairmot_models / "dcn_v2.py"
            if dcn_path.exists() and "dcn_v2" not in sys.modules:
                spec = importlib.util.spec_from_file_location("dcn_v2", dcn_path)
                dcn_module = importlib.util.module_from_spec(spec)
                sys.modules["dcn_v2"] = dcn_module
                spec.loader.exec_module(dcn_module)

            # Import FairMOT components (use direct import since lib is in path)
            from opts import opts
            from tracker.multitracker import JDETracker

            # Parse options
            opt = opts().init(
                [
                    "mot",
                    "--load_model",
                    str(self.model_path),
                    "--conf_thres",
                    str(self.conf_thres),
                    "--track_buffer",
                    str(self.track_buffer),
                ]
            )

            # Initialize tracker
            self.tracker = JDETracker(opt, frame_rate=30)
            self._initialized = True
            print(f"FairMOT initialized with model: {self.model_path}")
            return True

        except ImportError as e:
            print(f"Failed to import FairMOT: {e}")
            print("Please ensure FairMOT dependencies are installed:")
            print("  pip install cython_bbox")
            return False

        except Exception as e:
            print(f"Failed to initialize FairMOT: {e}")
            return False

    def update(
        self,
        detections: np.ndarray,
        img: np.ndarray,
    ) -> np.ndarray:
        """
        Update tracker with new frame.

        Note: FairMOT performs its own detection, so `detections` is ignored.

        Args:
            detections: Ignored (FairMOT uses internal detection)
            img: BGR image array

        Returns:
            (N, 5) array of [x1, y1, x2, y2, track_id] for active tracks
        """
        if not self._initialize():
            return np.empty((0, 5))

        self.frame_count += 1

        try:
            # FairMOT expects BGR image
            online_targets = self.tracker.update(img, img)

            # Convert to unified format [x1, y1, x2, y2, track_id]
            results = []
            for t in online_targets:
                tlwh = t.tlwh
                tid = t.track_id
                vertical = tlwh[2] / tlwh[3] > 1.6  # Filter vertical boxes

                if tlwh[2] * tlwh[3] > 100 and not vertical:  # Min area filter
                    x1, y1, w, h = tlwh
                    results.append([x1, y1, x1 + w, y1 + h, tid])

            if results:
                return np.array(results)
            return np.empty((0, 5))

        except Exception as e:
            print(f"FairMOT update error: {e}")
            return np.empty((0, 5))

    def reset(self) -> None:
        """Reset tracker state."""
        self.frame_count = 0
        if self.tracker is not None:
            try:
                # Re-initialize tracker
                self._initialized = False
                self._initialize()
            except Exception:
                pass

    @staticmethod
    def is_available() -> bool:
        """
        Check if FairMOT is available.

        Returns:
            True if FairMOT can be used, False otherwise
        """
        possible_paths = [
            Path(__file__).parent.parent.parent / "external" / "FairMOT",
            Path(__file__).parent.parent.parent / "FairMOT",
            Path.home() / "FairMOT",
        ]

        for p in possible_paths:
            if p.exists() and (p / "src" / "lib").exists():
                return True
        return False


class FairMOTFallback:
    """
    Fallback stub when FairMOT is not available.

    Returns empty results and logs a warning.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        """Initialize fallback (logs warning)."""
        print("WARNING: FairMOT is not available.")
        print("  To install: git clone https://github.com/ifzhang/FairMOT.git external/FairMOT")
        print("  Using HybridSORT as fallback for FairMOT comparison.")
        self.frame_count = 0

    def update(
        self,
        detections: np.ndarray,
        img: np.ndarray,
    ) -> np.ndarray:
        """Return empty results."""
        self.frame_count += 1
        return np.empty((0, 5))

    def reset(self) -> None:
        """Reset frame counter."""
        self.frame_count = 0

    @staticmethod
    def is_available() -> bool:
        """Always returns False."""
        return False


def get_fairmot_tracker(**kwargs: Any) -> FairMOTWrapper | FairMOTFallback:
    """
    Factory function to get FairMOT tracker or fallback.

    Returns:
        FairMOTWrapper if available, FairMOTFallback otherwise
    """
    if FairMOTWrapper.is_available():
        return FairMOTWrapper(**kwargs)
    return FairMOTFallback(**kwargs)
