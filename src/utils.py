"""
VisionForge AI - Utility Functions
Real-Time Computer Vision Analytics Platform
"""

import cv2
import numpy as np
import time
import json
import os
from datetime import datetime
from typing import Tuple, List, Dict, Any, Optional
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ImageProcessor:
    """Base class for image processing operations."""
    
    @staticmethod
    def load_image(image_path: str) -> np.ndarray:
        """Load an image from file path."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")
        return img
    
    @staticmethod
    def save_image(image: np.ndarray, output_path: str) -> bool:
        """Save an image to file path."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        return cv2.imwrite(output_path, image)
    
    @staticmethod
    def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
        """Resize image to specified dimensions."""
        return cv2.resize(image, (width, height))
    
    @staticmethod
    def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale."""
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    @staticmethod
    def convert_to_hsv(image: np.ndarray) -> np.ndarray:
        """Convert image to HSV color space."""
        return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    @staticmethod
    def apply_gaussian_blur(image: np.ndarray, kernel_size: Tuple[int, int] = (5, 5)) -> np.ndarray:
        """Apply Gaussian blur to image."""
        return cv2.GaussianBlur(image, kernel_size, 0)
    
    @staticmethod
    def apply_canny_edge(image: np.ndarray, threshold1: int = 74, threshold2: int = 150) -> np.ndarray:
        """Apply Canny edge detection."""
        return cv2.Canny(image, threshold1, threshold2)


class VideoProcessor:
    """Base class for video processing operations."""
    
    @staticmethod
    def initialize_camera(camera_id: int = 0) -> cv2.VideoCapture:
        """Initialize webcam capture."""
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera with ID: {camera_id}")
        return cap
    
    @staticmethod
    def load_video(video_path: str) -> cv2.VideoCapture:
        """Load video from file path."""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        return cap
    
    @staticmethod
    def get_video_properties(cap: cv2.VideoCapture) -> Dict[str, Any]:
        """Extract video properties."""
        return {
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        }
    
    @staticmethod
    def save_video(output_path: str, width: int, height: int, fps: float = 30.0) -> cv2.VideoWriter:
        """Initialize video writer."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        return cv2.VideoWriter(output_path, fourcc, fps, (width, height))


class PerformanceTimer:
    """Context manager for timing operations."""
    
    def __init__(self, operation_name: str):
        self.operation_name = operation_name
        self.start_time = None
        self.end_time = None
        self.elapsed_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        self.elapsed_time = self.end_time - self.start_time
        logger.info(f"{self.operation_name} completed in {self.elapsed_time:.4f} seconds")
    
    def get_elapsed_time(self) -> float:
        """Return elapsed time in seconds."""
        return self.elapsed_time if self.elapsed_time is not None else 0.0


class MetricsCollector:
    """Collect and store performance metrics."""
    
    def __init__(self):
        self.metrics = {
            'fps': [],
            'latency': [],
            'processing_time': [],
            'detection_counts': [],
            'timestamps': []
        }
    
    def record_fps(self, fps: float):
        """Record FPS value."""
        self.metrics['fps'].append(fps)
        self.metrics['timestamps'].append(datetime.now().isoformat())
    
    def record_latency(self, latency: float):
        """Record latency in milliseconds."""
        self.metrics['latency'].append(latency)
    
    def record_processing_time(self, processing_time: float):
        """Record processing time in seconds."""
        self.metrics['processing_time'].append(processing_time)
    
    def record_detection_count(self, count: int):
        """Record number of detections."""
        self.metrics['detection_counts'].append(count)
    
    def get_average_fps(self) -> float:
        """Calculate average FPS."""
        if not self.metrics['fps']:
            return 0.0
        return sum(self.metrics['fps']) / len(self.metrics['fps'])
    
    def get_average_latency(self) -> float:
        """Calculate average latency in milliseconds."""
        if not self.metrics['latency']:
            return 0.0
        return sum(self.metrics['latency']) / len(self.metrics['latency'])
    
    def get_average_processing_time(self) -> float:
        """Calculate average processing time in seconds."""
        if not self.metrics['processing_time']:
            return 0.0
        return sum(self.metrics['processing_time']) / len(self.metrics['processing_time'])
    
    def get_total_detections(self) -> int:
        """Get total number of detections."""
        return sum(self.metrics['detection_counts'])
    
    def save_metrics(self, output_path: str):
        """Save metrics to JSON file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        logger.info(f"Metrics saved to {output_path}")
    
    def reset(self):
        """Reset all metrics."""
        self.metrics = {
            'fps': [],
            'latency': [],
            'processing_time': [],
            'detection_counts': [],
            'timestamps': []
        }


class DrawingUtils:
    """Utility functions for drawing on images."""
    
    @staticmethod
    def draw_bounding_box(image: np.ndarray, bbox: Tuple[int, int, int, int], 
                         color: Tuple[int, int, int] = (0, 255, 0), 
                         thickness: int = 2) -> np.ndarray:
        """Draw bounding box on image."""
        x, y, w, h = bbox
        cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)
        return image
    
    @staticmethod
    def draw_label(image: np.ndarray, text: str, position: Tuple[int, int],
                  color: Tuple[int, int, int] = (255, 255, 255),
                  scale: float = 1.0, thickness: int = 2) -> np.ndarray:
        """Draw text label on image."""
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                   scale, color, thickness, cv2.LINE_AA)
        return image
    
    @staticmethod
    def draw_line(image: np.ndarray, start: Tuple[int, int], end: Tuple[int, int],
                 color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> np.ndarray:
        """Draw line on image."""
        cv2.line(image, start, end, color, thickness)
        return image
    
    @staticmethod
    def draw_circle(image: np.ndarray, center: Tuple[int, int], radius: int,
                   color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> np.ndarray:
        """Draw circle on image."""
        cv2.circle(image, center, radius, color, thickness)
        return image


class ROISelector:
    """Region of Interest selection utilities."""
    
    @staticmethod
    def create_polygon_mask(image_shape: Tuple[int, int], points: List[Tuple[int, int]]) -> np.ndarray:
        """Create a polygon mask for ROI."""
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(points)], 255)
        return mask
    
    @staticmethod
    def apply_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Apply mask to image."""
        return cv2.bitwise_and(image, image, mask=mask)


class ConfigManager:
    """Manage configuration settings."""
    
    DEFAULT_CONFIG = {
        'face_detection': {
            'scale_factor': 1.1,
            'min_neighbors': 5,
            'min_size': (30, 30)
        },
        'object_tracking': {
            'max_distance': 100,
            'max_disappeared': 30
        },
        'lane_detection': {
            'canny_threshold1': 50,
            'canny_threshold2': 150,
            'hough_threshold': 50,
            'min_line_length': 50,
            'max_line_gap': 50
        },
        'benchmarking': {
            'warmup_frames': 10,
            'test_frames': 100
        }
    }
    
    @classmethod
    def get_config(cls, module: str) -> Dict[str, Any]:
        """Get configuration for a specific module."""
        return cls.DEFAULT_CONFIG.get(module, {})
    
    @classmethod
    def save_config(cls, config: Dict[str, Any], output_path: str):
        """Save configuration to file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2)
        logger.info(f"Configuration saved to {output_path}")


def calculate_iou(bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
    """Calculate Intersection over Union (IoU) for two bounding boxes."""
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    
    # Calculate intersection
    x_left = max(x1, x2)
    y_top = max(y1, y2)
    x_right = min(x1 + w1, x2 + w2)
    y_bottom = min(y1 + h1, y2 + h2)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    
    # Calculate union
    bbox1_area = w1 * h1
    bbox2_area = w2 * h2
    union_area = bbox1_area + bbox2_area - intersection_area
    
    return intersection_area / union_area if union_area > 0 else 0.0


def calculate_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    """Calculate Euclidean distance between two points."""
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)


def calculate_centroid(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """Calculate centroid of a bounding box."""
    x, y, w, h = bbox
    return (x + w / 2, y + h / 2)
