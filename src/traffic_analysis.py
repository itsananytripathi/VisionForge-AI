"""
VisionForge AI - Traffic Analytics Module
Real-Time Computer Vision Analytics Platform
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import logging
import time
from collections import deque
from .utils import ImageProcessor, DrawingUtils, PerformanceTimer, calculate_distance, calculate_centroid

logger = logging.getLogger(__name__)


class VehicleDetector:
    """Vehicle detection using background subtraction and contour analysis."""
    
    def __init__(self, bg_subtractor_history: int = 500):
        """
        Initialize vehicle detector.
        
        Args:
            bg_subtractor_history: History length for background subtractor
        """
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=bg_subtractor_history,
            varThreshold=16,
            detectShadows=True
        )
        logger.info("Vehicle detector initialized")
    
    def detect_vehicles(self, frame: np.ndarray, 
                        min_area: int = 500,
                        max_area: int = 50000) -> List[Tuple[int, int, int, int]]:
        """
        Detect vehicles in frame.
        
        Args:
            frame: Input frame (BGR format)
            min_area: Minimum contour area
            max_area: Maximum contour area
        
        Returns:
            List of vehicle bounding boxes
        """
        # Apply background subtraction
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        vehicles = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:
                x, y, w, h = cv2.boundingRect(contour)
                # Filter based on aspect ratio (vehicles are typically wider than tall)
                aspect_ratio = w / h if h > 0 else 0
                if 0.5 < aspect_ratio < 4.0:
                    vehicles.append((x, y, w, h))
        
        logger.debug(f"Detected {len(vehicles)} vehicles")
        return vehicles
    
    def reset_background(self):
        """Reset background model."""
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=16,
            detectShadows=True
        )
        logger.info("Background model reset")


class TrafficDensityEstimator:
    """Estimate traffic density from vehicle detections."""
    
    def __init__(self, window_size: int = 30):
        """
        Initialize traffic density estimator.
        
        Args:
            window_size: Number of frames to average over
        """
        self.window_size = window_size
        self.vehicle_counts = deque(maxlen=window_size)
        logger.info("Traffic density estimator initialized")
    
    def update(self, vehicle_count: int) -> float:
        """
        Update density estimate with new vehicle count.
        
        Args:
            vehicle_count: Number of vehicles in current frame
        
        Returns:
            Current density estimate (vehicles per frame)
        """
        self.vehicle_counts.append(vehicle_count)
        
        if len(self.vehicle_counts) == 0:
            return 0.0
        
        return sum(self.vehicle_counts) / len(self.vehicle_counts)
    
    def get_density_level(self) -> str:
        """
        Get current traffic density level.
        
        Returns:
            Density level: 'low', 'medium', or 'high'
        """
        if len(self.vehicle_counts) == 0:
            return 'unknown'
        
        avg_density = sum(self.vehicle_counts) / len(self.vehicle_counts)
        
        if avg_density < 2:
            return 'low'
        elif avg_density < 5:
            return 'medium'
        else:
            return 'high'
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get density statistics."""
        if len(self.vehicle_counts) == 0:
            return {
                'current': 0,
                'average': 0.0,
                'maximum': 0,
                'minimum': 0,
                'level': 'unknown'
            }
        
        return {
            'current': self.vehicle_counts[-1],
            'average': sum(self.vehicle_counts) / len(self.vehicle_counts),
            'maximum': max(self.vehicle_counts),
            'minimum': min(self.vehicle_counts),
            'level': self.get_density_level()
        }


class VehicleSpeedEstimator:
    """Estimate vehicle speed from tracking data."""
    
    def __init__(self, fps: float = 30.0, pixels_per_meter: float = 10.0):
        """
        Initialize speed estimator.
        
        Args:
            fps: Video frame rate
            pixels_per_meter: Conversion factor from pixels to meters
        """
        self.fps = fps
        self.pixels_per_meter = pixels_per_meter
        self.vehicle_positions = {}  # vehicle_id -> deque of (timestamp, position)
        self.vehicle_speeds = {}  # vehicle_id -> speed
        logger.info("Vehicle speed estimator initialized")
    
    def update_position(self, vehicle_id: int, position: Tuple[float, float], 
                       timestamp: Optional[float] = None):
        """
        Update vehicle position.
        
        Args:
            vehicle_id: Vehicle identifier
            position: (x, y) position
            timestamp: Optional timestamp (uses current time if None)
        """
        if timestamp is None:
            timestamp = time.time()
        
        if vehicle_id not in self.vehicle_positions:
            self.vehicle_positions[vehicle_id] = deque(maxlen=10)
        
        self.vehicle_positions[vehicle_id].append((timestamp, position))
        
        # Calculate speed if we have enough history
        if len(self.vehicle_positions[vehicle_id]) >= 2:
            self._calculate_speed(vehicle_id)
    
    def _calculate_speed(self, vehicle_id: int):
        """Calculate speed for a vehicle."""
        positions = self.vehicle_positions[vehicle_id]
        
        if len(positions) < 2:
            return
        
        # Get first and last positions
        first_time, first_pos = positions[0]
        last_time, last_pos = positions[-1]
        
        # Calculate time difference
        time_diff = last_time - first_time
        if time_diff == 0:
            return
        
        # Calculate distance in pixels
        distance_pixels = calculate_distance(first_pos, last_pos)
        
        # Convert to meters
        distance_meters = distance_pixels / self.pixels_per_meter
        
        # Calculate speed (m/s)
        speed_mps = distance_meters / time_diff
        
        # Convert to km/h
        speed_kmh = speed_mps * 3.6
        
        self.vehicle_speeds[vehicle_id] = speed_kmh
    
    def get_speed(self, vehicle_id: int) -> Optional[float]:
        """Get speed for a vehicle."""
        return self.vehicle_speeds.get(vehicle_id)
    
    def get_average_speed(self) -> float:
        """Get average speed across all vehicles."""
        if not self.vehicle_speeds:
            return 0.0
        
        return sum(self.vehicle_speeds.values()) / len(self.vehicle_speeds)
    
    def remove_vehicle(self, vehicle_id: int):
        """Remove vehicle from tracking."""
        if vehicle_id in self.vehicle_positions:
            del self.vehicle_positions[vehicle_id]
        if vehicle_id in self.vehicle_speeds:
            del self.vehicle_speeds[vehicle_id]


class TrafficCongestionAnalyzer:
    """Analyze traffic congestion levels."""
    
    def __init__(self, max_capacity: int = 10):
        """
        Initialize congestion analyzer.
        
        Args:
            max_capacity: Maximum vehicle capacity for the area
        """
        self.max_capacity = max_capacity
        self.congestion_history = deque(maxlen=100)
        logger.info("Traffic congestion analyzer initialized")
    
    def calculate_congestion_score(self, vehicle_count: int, 
                                  avg_speed: float) -> float:
        """
        Calculate congestion score (0-100).
        
        Args:
            vehicle_count: Current vehicle count
            avg_speed: Average vehicle speed (km/h)
        
        Returns:
            Congestion score (0 = free flow, 100 = gridlock)
        """
        # Density component (0-50)
        density_score = min(50, (vehicle_count / self.max_capacity) * 50)
        
        # Speed component (0-50, inverted)
        speed_score = 0
        if avg_speed > 0:
            speed_score = max(0, 50 - (avg_speed / 60) * 50)
        
        # Total congestion score
        congestion_score = density_score + speed_score
        
        self.congestion_history.append(congestion_score)
        
        return congestion_score
    
    def get_congestion_level(self, score: float) -> str:
        """
        Get congestion level from score.
        
        Args:
            score: Congestion score (0-100)
        
        Returns:
            Congestion level: 'free', 'light', 'moderate', 'heavy', or 'severe'
        """
        if score < 20:
            return 'free'
        elif score < 40:
            return 'light'
        elif score < 60:
            return 'moderate'
        elif score < 80:
            return 'heavy'
        else:
            return 'severe'
    
    def get_average_congestion(self) -> float:
        """Get average congestion over history."""
        if len(self.congestion_history) == 0:
            return 0.0
        
        return sum(self.congestion_history) / len(self.congestion_history)


class TrafficAnalytics:
    """Main traffic analytics engine."""
    
    def __init__(self, fps: float = 30.0):
        """
        Initialize traffic analytics.
        
        Args:
            fps: Video frame rate
        """
        self.vehicle_detector = VehicleDetector()
        self.density_estimator = TrafficDensityEstimator()
        self.speed_estimator = VehicleSpeedEstimator(fps=fps)
        self.congestion_analyzer = TrafficCongestionAnalyzer()
        
        self.total_vehicles_counted = 0
        self.analytics_history = []
        
        logger.info("Traffic analytics engine initialized")
    
    def process_frame(self, frame: np.ndarray, 
                     tracked_vehicles: Optional[Dict[int, Tuple[float, float]]] = None) -> Dict[str, Any]:
        """
        Process frame for traffic analytics.
        
        Args:
            frame: Input frame
            tracked_vehicles: Optional dictionary of tracked vehicle positions
        
        Returns:
            Analytics results
        """
        start_time = time.time()
        
        # Detect vehicles
        vehicles = self.vehicle_detector.detect_vehicles(frame)
        
        # Update density
        density = self.density_estimator.update(len(vehicles))
        
        # Update speed estimates if tracking data available
        avg_speed = 0.0
        if tracked_vehicles:
            for vehicle_id, position in tracked_vehicles.items():
                self.speed_estimator.update_position(vehicle_id, position)
            avg_speed = self.speed_estimator.get_average_speed()
        
        # Calculate congestion
        congestion_score = self.congestion_analyzer.calculate_congestion_score(
            len(vehicles), avg_speed
        )
        
        processing_time = time.time() - start_time
        
        # Build results
        results = {
            'vehicle_count': len(vehicles),
            'vehicle_bboxes': vehicles,
            'density': density,
            'density_level': self.density_estimator.get_density_level(),
            'average_speed': avg_speed,
            'congestion_score': congestion_score,
            'congestion_level': self.congestion_analyzer.get_congestion_level(congestion_score),
            'processing_time': processing_time,
            'total_vehicles': self.total_vehicles_counted + len(vehicles)
        }
        
        self.analytics_history.append(results)
        
        return results
    
    def generate_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive traffic analytics report.
        
        Returns:
            Analytics report
        """
        if not self.analytics_history:
            return {
                'total_frames_processed': 0,
                'total_vehicles_detected': 0,
                'average_density': 0.0,
                'average_speed': 0.0,
                'average_congestion': 0.0,
                'peak_density': 0,
                'peak_congestion': 0.0
            }
        
        total_frames = len(self.analytics_history)
        total_vehicles = sum(r['vehicle_count'] for r in self.analytics_history)
        avg_density = sum(r['density'] for r in self.analytics_history) / total_frames
        avg_speed = sum(r['average_speed'] for r in self.analytics_history) / total_frames
        avg_congestion = sum(r['congestion_score'] for r in self.analytics_history) / total_frames
        peak_density = max(r['vehicle_count'] for r in self.analytics_history)
        peak_congestion = max(r['congestion_score'] for r in self.analytics_history)
        
        return {
            'total_frames_processed': total_frames,
            'total_vehicles_detected': total_vehicles,
            'average_density': avg_density,
            'average_speed': avg_speed,
            'average_congestion': avg_congestion,
            'peak_density': peak_density,
            'peak_congestion': peak_congestion,
            'density_statistics': self.density_estimator.get_statistics()
        }
    
    def draw_analytics(self, frame: np.ndarray, results: Dict[str, Any]) -> np.ndarray:
        """
        Draw analytics overlay on frame.
        
        Args:
            frame: Input frame
            results: Analytics results
        
        Returns:
            Frame with analytics overlay
        """
        result = frame.copy()
        
        # Draw vehicle bounding boxes
        for (x, y, w, h) in results['vehicle_bboxes']:
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Draw analytics info
        info_lines = [
            f"Vehicles: {results['vehicle_count']}",
            f"Density: {results['density']:.1f} ({results['density_level']})",
            f"Avg Speed: {results['average_speed']:.1f} km/h",
            f"Congestion: {results['congestion_score']:.1f} ({results['congestion_level']})"
        ]
        
        for i, line in enumerate(info_lines):
            cv2.putText(result, line, (10, 30 + i * 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return result
    
    def reset(self):
        """Reset all analytics state."""
        self.vehicle_detector.reset_background()
        self.density_estimator = TrafficDensityEstimator()
        self.speed_estimator = VehicleSpeedEstimator()
        self.congestion_analyzer = TrafficCongestionAnalyzer()
        self.analytics_history = []
        logger.info("Traffic analytics reset")
