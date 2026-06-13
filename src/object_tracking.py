"""
VisionForge AI - Object Tracking Module
Real-Time Computer Vision Analytics Platform
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import logging
from collections import deque
from .utils import ImageProcessor, DrawingUtils, PerformanceTimer, ConfigManager, calculate_distance, calculate_centroid

logger = logging.getLogger(__name__)


class HSVTracker:
    """Object tracking using HSV color space."""
    
    def __init__(self, lower_bound: Tuple[int, int, int], upper_bound: Tuple[int, int, int]):
        """
        Initialize HSV tracker.
        
        Args:
            lower_bound: Lower HSV bound (H, S, V)
            upper_bound: Upper HSV bound (H, S, V)
        """
        self.lower_bound = np.array(lower_bound)
        self.upper_bound = np.array(upper_bound)
        logger.info(f"HSV tracker initialized with bounds: {lower_bound} - {upper_bound}")
    
    def track(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
        """
        Track objects based on HSV color range.
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            Tuple of (mask, list of bounding boxes)
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_bound, self.upper_bound)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        bounding_boxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 100:  # Filter small objects
                x, y, w, h = cv2.boundingRect(contour)
                bounding_boxes.append((x, y, w, h))
        
        return mask, bounding_boxes
    
    def update_bounds(self, lower_bound: Tuple[int, int, int], upper_bound: Tuple[int, int, int]):
        """Update HSV color bounds."""
        self.lower_bound = np.array(lower_bound)
        self.upper_bound = np.array(upper_bound)
        logger.info("HSV bounds updated")


class CentroidTracker:
    """Track objects using centroid tracking algorithm."""
    
    def __init__(self, max_distance: int = 100, max_disappeared: int = 30):
        """
        Initialize centroid tracker.
        
        Args:
            max_distance: Maximum distance for object association
            max_disappeared: Maximum frames an object can be missing
        """
        self.config = ConfigManager.get_config('object_tracking')
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared
        
        self.next_object_id = 0
        self.objects = {}  # object_id -> centroid
        self.disappeared = {}  # object_id -> frames disappeared
        self.history = {}  # object_id -> deque of centroids
        
        logger.info("Centroid tracker initialized")
    
    def register(self, centroid: Tuple[float, float]):
        """Register a new object."""
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.history[self.next_object_id] = deque(maxlen=50)
        self.history[self.next_object_id].append(centroid)
        self.next_object_id += 1
        logger.debug(f"Registered new object with ID: {self.next_object_id - 1}")
    
    def deregister(self, object_id: int):
        """Deregister an object."""
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.history[object_id]
        logger.debug(f"Deregistered object ID: {object_id}")
    
    def update(self, bounding_boxes: List[Tuple[int, int, int, int]]) -> Dict[int, Tuple[float, float]]:
        """
        Update tracker with new bounding boxes.
        
        Args:
            bounding_boxes: List of (x, y, w, h) bounding boxes
        
        Returns:
            Dictionary of object_id -> centroid
        """
        if len(bounding_boxes) == 0:
            # Mark all objects as disappeared
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects
        
        # Calculate centroids for current frame
        input_centroids = []
        for (x, y, w, h) in bounding_boxes:
            cx = x + w / 2
            cy = y + h / 2
            input_centroids.append((cx, cy))
        
        # If no objects are currently tracked, register all
        if len(self.objects) == 0:
            for centroid in input_centroids:
                self.register(centroid)
        else:
            # Match input centroids to existing objects
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())
            
            # Calculate distance matrix
            D = np.zeros((len(object_centroids), len(input_centroids)))
            for i, obj_centroid in enumerate(object_centroids):
                for j, input_centroid in enumerate(input_centroids):
                    D[i, j] = calculate_distance(obj_centroid, input_centroid)
            
            # Find minimum distance for each object
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]
            
            used_rows = set()
            used_cols = set()
            
            # Match objects
            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                
                if D[row, col] > self.max_distance:
                    continue
                
                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                self.history[object_id].append(input_centroids[col])
                
                used_rows.add(row)
                used_cols.add(col)
            
            # Handle unmatched objects
            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            unused_cols = set(range(0, D.shape[1])).difference(used_cols)
            
            if D.shape[0] >= D.shape[1]:
                # More objects than inputs
                for row in unused_rows:
                    object_id = object_ids[row]
                    self.disappeared[object_id] += 1
                    if self.disappeared[object_id] > self.max_disappeared:
                        self.deregister(object_id)
            else:
                # More inputs than objects
                for col in unused_cols:
                    self.register(input_centroids[col])
        
        return self.objects
    
    def get_tracking_history(self, object_id: int) -> List[Tuple[float, float]]:
        """Get tracking history for an object."""
        return list(self.history.get(object_id, []))
    
    def get_object_count(self) -> int:
        """Get current number of tracked objects."""
        return len(self.objects)
    
    def get_tracking_duration(self, object_id: int) -> int:
        """Get number of frames an object has been tracked."""
        return len(self.history.get(object_id, []))
    
    def draw_tracks(self, frame: np.ndarray, show_history: bool = True) -> np.ndarray:
        """
        Draw tracking information on frame.
        
        Args:
            frame: Input frame
            show_history: Whether to show tracking history
        
        Returns:
            Frame with tracking visualization
        """
        result = frame.copy()
        
        for object_id, centroid in self.objects.items():
            # Draw centroid
            cv2.circle(result, (int(centroid[0]), int(centroid[1])), 5, (0, 255, 0), -1)
            
            # Draw label
            label = f"ID: {object_id}"
            cv2.putText(result, label, (int(centroid[0]) + 10, int(centroid[1])),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Draw history
            if show_history and object_id in self.history:
                history = self.history[object_id]
                if len(history) > 1:
                    points = np.array(history, dtype=np.int32)
                    cv2.polylines(result, [points], False, (0, 255, 0), 2)
        
        return result


class ObjectCounter:
    """Count objects crossing a line."""
    
    def __init__(self, line_position: Tuple[int, int, int, int], direction: str = 'horizontal'):
        """
        Initialize object counter.
        
        Args:
            line_position: Line coordinates (x1, y1, x2, y2)
            direction: 'horizontal' or 'vertical' counting direction
        """
        self.line_position = line_position
        self.direction = direction
        self.count_up = 0
        self.count_down = 0
        self.crossed_objects = set()
        
        logger.info(f"Object counter initialized at {line_position}")
    
    def count_crossings(self, centroids: Dict[int, Tuple[float, float]]) -> Dict[str, int]:
        """
        Count objects crossing the line.
        
        Args:
            centroids: Dictionary of object_id -> centroid
        
        Returns:
            Dictionary with up and down counts
        """
        x1, y1, x2, y2 = self.line_position
        
        for object_id, centroid in centroids.items():
            cx, cy = centroid
            
            if self.direction == 'horizontal':
                # Check if object crossed horizontal line
                if object_id in self.history:
                    prev_cx, prev_cy = self.history[object_id][-1]
                    if (prev_cy < y1 and cy >= y1) or (prev_cy >= y1 and cy < y1):
                        if object_id not in self.crossed_objects:
                            if cy < y1:
                                self.count_up += 1
                            else:
                                self.count_down += 1
                            self.crossed_objects.add(object_id)
            else:
                # Check if object crossed vertical line
                if object_id in self.history:
                    prev_cx, prev_cy = self.history[object_id][-1]
                    if (prev_cx < x1 and cx >= x1) or (prev_cx >= x1 and cx < x1):
                        if object_id not in self.crossed_objects:
                            if cx < x1:
                                self.count_up += 1
                            else:
                                self.count_down += 1
                            self.crossed_objects.add(object_id)
        
        return {
            'count_up': self.count_up,
            'count_down': self.count_down,
            'total': self.count_up + self.count_down
        }
    
    def draw_counting_line(self, frame: np.ndarray) -> np.ndarray:
        """Draw counting line on frame."""
        result = frame.copy()
        x1, y1, x2, y2 = self.line_position
        cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
        
        label = f"Up: {self.count_up} | Down: {self.count_down}"
        cv2.putText(result, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return result


class TrackingMetrics:
    """Calculate tracking performance metrics."""
    
    @staticmethod
    def calculate_tracking_accuracy(tracker: CentroidTracker, 
                                  ground_truth: List[Tuple[int, int, int, int]]) -> float:
        """
        Calculate tracking accuracy against ground truth.
        
        Args:
            tracker: CentroidTracker instance
            ground_truth: List of ground truth bounding boxes
        
        Returns:
            Accuracy score (0-1)
        """
        if len(tracker.objects) == 0 or len(ground_truth) == 0:
            return 0.0
        
        matched = 0
        for object_id, centroid in tracker.objects.items():
            for (x, y, w, h) in ground_truth:
                gt_centroid = (x + w / 2, y + h / 2)
                distance = calculate_distance(centroid, gt_centroid)
                if distance < 50:  # Threshold for match
                    matched += 1
                    break
        
        return matched / max(len(tracker.objects), len(ground_truth))
    
    @staticmethod
    def calculate_average_tracking_duration(tracker: CentroidTracker) -> float:
        """Calculate average tracking duration across all objects."""
        if len(tracker.objects) == 0:
            return 0.0
        
        durations = [tracker.get_tracking_duration(oid) for oid in tracker.objects.keys()]
        return np.mean(durations)
