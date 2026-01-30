"""MOT Evaluation using TrackEval metrics.

Provides MOTEvaluator class for computing standard MOT metrics (HOTA, MOTA, IDF1)
with fallback implementations when TrackEval library is not available.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class MOTEvaluator:
    """Wrapper for TrackEval library to compute standard MOT metrics.

    Supports standard MOT metrics including HOTA, MOTA, IDF1, FP, FN, and IDSW.
    Automatically falls back to basic metric computation if TrackEval is not installed.

    Attributes:
        gt_folder: Path to ground truth annotations
        tracker_folder: Path to tracker output files
    """

    gt_folder: Path
    tracker_folder: Path

    def __init__(self, gt_folder: str | Path, tracker_folder: str | Path) -> None:
        """Initialize MOT evaluator.

        Args:
            gt_folder: Directory containing ground truth annotations in MOT format
            tracker_folder: Directory containing tracker output files in MOT format
        """
        self.gt_folder = Path(gt_folder)
        self.tracker_folder = Path(tracker_folder)

        # Create directories if they don't exist
        self.gt_folder.mkdir(parents=True, exist_ok=True)
        self.tracker_folder.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def convert_to_mot_format(
        tracks: list[dict[str, Any]],
        output_path: Path,
        frame_offset: int = 1,
    ) -> None:
        """Convert tracking results to MOT Challenge format.

        MOT format specification (comma-separated):
        frame_id, track_id, x, y, w, h, conf, -1, -1, -1

        Where:
        - frame_id: Frame number (1-indexed)
        - track_id: Unique track identifier
        - x, y: Top-left corner of bounding box
        - w, h: Width and height of bounding box
        - conf: Detection confidence score
        - Last three fields: Not used (set to -1)

        Args:
            tracks: List of tracking results, each dict containing:
                    - frame_id: Frame number (0 or 1-indexed)
                    - track_id: Track identifier
                    - bbox: [x, y, w, h] or [x1, y1, x2, y2]
                    - conf: Confidence score (optional)
            output_path: Path to save MOT format file
            frame_offset: Offset to add to frame_id (use 1 for 1-indexed frames)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        lines = []
        for track in tracks:
            frame_id = track["frame_id"] + frame_offset
            track_id = track["track_id"]
            bbox = track["bbox"]
            conf = track.get("conf", 1.0)

            # Convert bbox format if needed (x1,y1,x2,y2 -> x,y,w,h)
            if len(bbox) == 4:
                x, y, w, h = bbox
                # Check if bbox is in x1,y1,x2,y2 format (x2 > x1 + w would indicate this)
                if w > x and h > y:  # Likely x1,y1,x2,y2 format
                    w = w - x
                    h = h - y
            else:
                raise ValueError(f"Invalid bbox format: {bbox}")

            # MOT format: frame, id, x, y, w, h, conf, -1, -1, -1
            line = f"{frame_id},{track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1\n"
            lines.append(line)

        # Sort by frame_id, then track_id
        lines.sort()

        with open(output_path, "w") as f:
            f.writelines(lines)

        print(f"Saved {len(lines)} tracking entries to {output_path}")

    def evaluate(self, sequence_name: str = "sequence") -> dict[str, Any]:
        """Run TrackEval evaluation and return metrics.

        Attempts to use TrackEval library if available, otherwise falls back
        to basic metric computation.

        Args:
            sequence_name: Name of the sequence being evaluated

        Returns:
            Dictionary containing MOT metrics:
            - MOTA: Multi-Object Tracking Accuracy
            - MOTP: Multi-Object Tracking Precision
            - IDF1: ID F1 Score
            - MT: Number of Mostly Tracked trajectories
            - ML: Number of Mostly Lost trajectories
            - FP: False Positives
            - FN: False Negatives
            - IDSW: ID Switches
            - Frag: Fragmentations
        """
        try:
            import trackeval
            return self._evaluate_with_trackeval(sequence_name)
        except ImportError:
            print("TrackEval not installed. Using basic metrics computation.")
            print("For full metrics, install: pip install git+https://github.com/JonathonLuiten/TrackEval.git")
            return self._compute_basic_metrics(sequence_name)

    def _evaluate_with_trackeval(self, sequence_name: str) -> dict[str, Any]:
        """Run full TrackEval evaluation.

        Args:
            sequence_name: Name of the sequence being evaluated

        Returns:
            Dictionary of MOT metrics
        """
        import trackeval

        # Configure evaluator
        eval_config = trackeval.Evaluator.get_default_eval_config()
        eval_config["DISPLAY_LESS_PROGRESS"] = True

        # Configure dataset
        dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
        dataset_config["GT_FOLDER"] = str(self.gt_folder)
        dataset_config["TRACKERS_FOLDER"] = str(self.tracker_folder.parent)
        dataset_config["TRACKERS_TO_EVAL"] = [self.tracker_folder.name]
        dataset_config["SEQ_INFO"] = {sequence_name: None}

        # Configure metrics
        metrics_config = {"METRICS": ["HOTA", "CLEAR", "Identity"]}

        # Run evaluation
        evaluator = trackeval.Evaluator(eval_config)
        dataset_list = [trackeval.datasets.MotChallenge2DBox(dataset_config)]
        metrics_list = [
            trackeval.metrics.HOTA(),
            trackeval.metrics.CLEAR(),
            trackeval.metrics.Identity(),
        ]

        output = evaluator.evaluate(dataset_list, metrics_list)

        # Extract metrics
        results = self._extract_trackeval_metrics(output)
        return results

    def _extract_trackeval_metrics(self, output: dict) -> dict[str, Any]:
        """Extract relevant metrics from TrackEval output.

        Args:
            output: Raw TrackEval output dictionary

        Returns:
            Simplified metrics dictionary
        """
        # This is a simplified extraction - adjust based on actual TrackEval output structure
        metrics = {}

        try:
            tracker_name = list(output.keys())[0]
            seq_name = list(output[tracker_name].keys())[0]
            seq_metrics = output[tracker_name][seq_name]

            # CLEAR metrics (MOTA, MOTP, etc.)
            if "CLEAR" in seq_metrics:
                clear = seq_metrics["CLEAR"]
                metrics["MOTA"] = clear.get("MOTA", 0.0)
                metrics["MOTP"] = clear.get("MOTP", 0.0)
                metrics["FP"] = clear.get("FP", 0)
                metrics["FN"] = clear.get("FN", 0)
                metrics["IDSW"] = clear.get("IDSW", 0)
                metrics["MT"] = clear.get("MT", 0)
                metrics["ML"] = clear.get("ML", 0)
                metrics["Frag"] = clear.get("Frag", 0)

            # Identity metrics (IDF1)
            if "Identity" in seq_metrics:
                identity = seq_metrics["Identity"]
                metrics["IDF1"] = identity.get("IDF1", 0.0)
                metrics["IDP"] = identity.get("IDP", 0.0)
                metrics["IDR"] = identity.get("IDR", 0.0)

            # HOTA metrics
            if "HOTA" in seq_metrics:
                hota = seq_metrics["HOTA"]
                metrics["HOTA"] = hota.get("HOTA", 0.0)
                metrics["DetA"] = hota.get("DetA", 0.0)
                metrics["AssA"] = hota.get("AssA", 0.0)

        except (KeyError, IndexError) as e:
            print(f"Warning: Could not extract all metrics: {e}")

        return metrics

    def _compute_basic_metrics(self, sequence_name: str = "sequence") -> dict[str, float]:
        """Compute basic metrics without TrackEval (fallback).

        Computes approximate MOTA and basic counting metrics from raw MOT format files.

        Args:
            sequence_name: Name of the sequence being evaluated

        Returns:
            Dictionary of basic metrics
        """
        # Find ground truth and tracker files
        gt_file = self._find_mot_file(self.gt_folder, sequence_name)
        tracker_file = self._find_mot_file(self.tracker_folder, sequence_name)

        if not gt_file or not tracker_file:
            print(f"Warning: Could not find MOT files for sequence '{sequence_name}'")
            return self._empty_metrics()

        # Load data
        gt_data = self._load_mot_file(gt_file)
        tracker_data = self._load_mot_file(tracker_file)

        # Compute metrics
        metrics = self._compute_mot_metrics(gt_data, tracker_data)

        return metrics

    def _find_mot_file(self, folder: Path, sequence_name: str) -> Path | None:
        """Find MOT format file in folder.

        Args:
            folder: Directory to search
            sequence_name: Sequence name to match

        Returns:
            Path to MOT file or None if not found
        """
        # Try common patterns
        patterns = [
            f"{sequence_name}.txt",
            f"{sequence_name}/gt/gt.txt",
            f"{sequence_name}/gt.txt",
            "gt.txt",
        ]

        for pattern in patterns:
            candidate = folder / pattern
            if candidate.exists():
                return candidate

        # Try finding any .txt file
        txt_files = list(folder.glob("**/*.txt"))
        if txt_files:
            return txt_files[0]

        return None

    def _load_mot_file(self, filepath: Path) -> dict[int, list[dict]]:
        """Load MOT format file.

        Args:
            filepath: Path to MOT file

        Returns:
            Dictionary mapping frame_id to list of detections
        """
        data = {}

        with open(filepath) as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 7:
                    continue

                frame_id = int(parts[0])
                track_id = int(parts[1])
                x, y, w, h = map(float, parts[2:6])
                conf = float(parts[6]) if len(parts) > 6 else 1.0

                if frame_id not in data:
                    data[frame_id] = []

                data[frame_id].append({
                    "track_id": track_id,
                    "bbox": [x, y, w, h],
                    "conf": conf,
                })

        return data

    def _compute_mot_metrics(
        self,
        gt_data: dict[int, list[dict]],
        tracker_data: dict[int, list[dict]],
        iou_threshold: float = 0.5,
    ) -> dict[str, float]:
        """Compute MOT metrics from ground truth and tracker data.

        Args:
            gt_data: Ground truth detections per frame
            tracker_data: Tracker detections per frame
            iou_threshold: IoU threshold for matching

        Returns:
            Dictionary of metrics
        """
        total_gt = 0
        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_idsw = 0

        # Track previous matches for ID switch detection
        prev_matches = {}

        # Get all frames
        all_frames = sorted(set(gt_data.keys()) | set(tracker_data.keys()))

        for frame_id in all_frames:
            gt_boxes = gt_data.get(frame_id, [])
            tracker_boxes = tracker_data.get(frame_id, [])

            total_gt += len(gt_boxes)

            # Match detections using Hungarian algorithm (simplified with greedy matching)
            matches, fp, fn = self._match_detections(gt_boxes, tracker_boxes, iou_threshold)

            total_tp += len(matches)
            total_fp += fp
            total_fn += fn

            # Count ID switches
            for gt_id, tracker_id in matches.items():
                if gt_id in prev_matches and prev_matches[gt_id] != tracker_id:
                    total_idsw += 1
                prev_matches[gt_id] = tracker_id

        # Compute MOTA
        if total_gt > 0:
            mota = 1 - (total_fp + total_fn + total_idsw) / total_gt
        else:
            mota = 0.0

        # Compute precision and recall
        if total_tp + total_fp > 0:
            precision = total_tp / (total_tp + total_fp)
        else:
            precision = 0.0

        if total_tp + total_fn > 0:
            recall = total_tp / (total_tp + total_fn)
        else:
            recall = 0.0

        # Approximate IDF1 (simplified)
        if precision + recall > 0:
            idf1 = 2 * precision * recall / (precision + recall)
        else:
            idf1 = 0.0

        return {
            "MOTA": mota,
            "IDF1": idf1,
            "Precision": precision,
            "Recall": recall,
            "FP": total_fp,
            "FN": total_fn,
            "IDSW": total_idsw,
            "Total_GT": total_gt,
            "Total_TP": total_tp,
        }

    def _match_detections(
        self,
        gt_boxes: list[dict],
        tracker_boxes: list[dict],
        iou_threshold: float,
    ) -> tuple[dict[int, int], int, int]:
        """Match ground truth and tracker detections using IoU.

        Args:
            gt_boxes: Ground truth bounding boxes
            tracker_boxes: Tracker bounding boxes
            iou_threshold: Minimum IoU for matching

        Returns:
            Tuple of (matches dict, false positives, false negatives)
        """
        if not gt_boxes and not tracker_boxes:
            return {}, 0, 0

        if not gt_boxes:
            return {}, len(tracker_boxes), 0

        if not tracker_boxes:
            return {}, 0, len(gt_boxes)

        # Compute IoU matrix
        iou_matrix = np.zeros((len(gt_boxes), len(tracker_boxes)))
        for i, gt_box in enumerate(gt_boxes):
            for j, tracker_box in enumerate(tracker_boxes):
                iou_matrix[i, j] = self._compute_iou(gt_box["bbox"], tracker_box["bbox"])

        # Greedy matching (simplified Hungarian algorithm)
        matches = {}
        matched_gt = set()
        matched_tracker = set()

        # Sort by IoU (highest first)
        pairs = []
        for i in range(len(gt_boxes)):
            for j in range(len(tracker_boxes)):
                if iou_matrix[i, j] >= iou_threshold:
                    pairs.append((iou_matrix[i, j], i, j))
        pairs.sort(reverse=True)

        for iou, i, j in pairs:
            if i not in matched_gt and j not in matched_tracker:
                matches[gt_boxes[i]["track_id"]] = tracker_boxes[j]["track_id"]
                matched_gt.add(i)
                matched_tracker.add(j)

        fp = len(tracker_boxes) - len(matched_tracker)
        fn = len(gt_boxes) - len(matched_gt)

        return matches, fp, fn

    def _compute_iou(self, box1: list[float], box2: list[float]) -> float:
        """Compute IoU between two bounding boxes.

        Args:
            box1: [x, y, w, h] format
            box2: [x, y, w, h] format

        Returns:
            IoU score
        """
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        # Convert to corners
        x1_max = x1 + w1
        y1_max = y1 + h1
        x2_max = x2 + w2
        y2_max = y2 + h2

        # Compute intersection
        x_inter_min = max(x1, x2)
        y_inter_min = max(y1, y2)
        x_inter_max = min(x1_max, x2_max)
        y_inter_max = min(y1_max, y2_max)

        if x_inter_max <= x_inter_min or y_inter_max <= y_inter_min:
            return 0.0

        inter_area = (x_inter_max - x_inter_min) * (y_inter_max - y_inter_min)

        # Compute union
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - inter_area

        if union_area <= 0:
            return 0.0

        return inter_area / union_area

    def _empty_metrics(self) -> dict[str, float]:
        """Return empty metrics dictionary.

        Returns:
            Dictionary with zero values for all metrics
        """
        return {
            "MOTA": 0.0,
            "IDF1": 0.0,
            "Precision": 0.0,
            "Recall": 0.0,
            "FP": 0,
            "FN": 0,
            "IDSW": 0,
            "Total_GT": 0,
            "Total_TP": 0,
        }

    def save_results(self, metrics: dict[str, Any], output_path: str | Path) -> None:
        """Save evaluation results to JSON file.

        Args:
            metrics: Dictionary of evaluation metrics
            output_path: Path to save JSON file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"Results saved to {output_path}")


def export_tracker_results(
    tracker_output: dict[str, Any],
    output_path: str | Path,
) -> None:
    """Export tracker results to MOT format.

    Convenience function to convert tracker output dictionary to MOT format.

    Args:
        tracker_output: Tracker results containing frame-by-frame tracking data
        output_path: Path to save MOT format file
    """
    tracks = []

    # Assuming tracker_output has structure: {frame_id: [list of detections]}
    for frame_id, detections in tracker_output.items():
        for det in detections:
            tracks.append({
                "frame_id": int(frame_id),
                "track_id": det["track_id"],
                "bbox": det["bbox"],
                "conf": det.get("conf", 1.0),
            })

    MOTEvaluator.convert_to_mot_format(tracks, Path(output_path))


# Example usage
if __name__ == "__main__":
    # Example: Create sample tracking data
    sample_tracks = [
        {"frame_id": 0, "track_id": 1, "bbox": [100, 100, 50, 100], "conf": 0.95},
        {"frame_id": 0, "track_id": 2, "bbox": [200, 150, 50, 100], "conf": 0.90},
        {"frame_id": 1, "track_id": 1, "bbox": [105, 102, 50, 100], "conf": 0.94},
        {"frame_id": 1, "track_id": 2, "bbox": [205, 152, 50, 100], "conf": 0.91},
    ]

    # Convert to MOT format
    output_path = Path("output/mot_format/tracker_output.txt")
    MOTEvaluator.convert_to_mot_format(sample_tracks, output_path)

    print("Example MOT format file created!")
