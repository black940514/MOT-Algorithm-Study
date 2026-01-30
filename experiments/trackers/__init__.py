"""
Custom tracker implementations for evolution comparison.

Provides:
- SORT: Simple Online and Realtime Tracking (Kalman + Hungarian)
- FairMOTWrapper: Wrapper for FairMOT integration
"""

from .simple_sort import SORT, KalmanBoxTracker

__all__ = ["SORT", "KalmanBoxTracker"]
