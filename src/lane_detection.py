"""
VisionForge AI - Lane Detection Module
Real-Time Computer Vision Analytics Platform
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import logging
from .utils import ImageProcessor, DrawingUtils, PerformanceTimer, ConfigManager, ROISelector

logger = logging.getLogger(__name__)


class LaneDetector:
    """Lane detection using Canny edge detection and Hough Transform."""
    
    def __init__(self):
        """Initialize lane detector with default configuration."""
        self.config = ConfigManager.get_config('lane_detection')
        logger.info("Lane detector initialized")
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for lane detection.
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            Preprocessed frame
        """
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        
        # Convert to HSV
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        
        return hsv
    
    def apply_color_mask(self, hsv_frame: np.ndarray) -> np.ndarray:
        """
        Apply color mask to isolate lane markings.
        
        Args:
            hsv_frame: HSV color space frame
        
        Returns:
            Binary mask
        """
        # Yellow color range (for lane markings)
        lower_yellow = np.array([18, 94, 140])
        upper_yellow = np.array([48, 255, 255])
        
        # White color range
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 30, 255])
        
        # Create masks
        yellow_mask = cv2.inRange(hsv_frame, lower_yellow, upper_yellow)
        white_mask = cv2.inRange(hsv_frame, lower_white, upper_white)
        
        # Combine masks
        combined_mask = cv2.bitwise_or(yellow_mask, white_mask)
        
        return combined_mask
    
    def detect_edges(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply Canny edge detection.
        
        Args:
            mask: Binary mask
        
        Returns:
            Edge image
        """
        edges = cv2.Canny(
            mask,
            self.config['canny_threshold1'],
            self.config['canny_threshold2']
        )
        return edges
    
    def define_roi(self, frame_shape: Tuple[int, int, int]) -> List[Tuple[int, int]]:
        """
        Define Region of Interest polygon.
        
        Args:
            frame_shape: Shape of the frame (height, width, channels)
        
        Returns:
            List of ROI polygon vertices
        """
        height, width = frame_shape[:2]
        
        # Define trapezoidal ROI
        roi_vertices = [
            (0, height),  # Bottom left
            (width // 2, height // 2),  # Top center
            (width, height)  # Bottom right
        ]
        
        return roi_vertices
    
    def apply_roi_mask(self, edges: np.ndarray, roi_vertices: List[Tuple[int, int]]) -> np.ndarray:
        """
        Apply ROI mask to edge image.
        
        Args:
            edges: Edge image
            roi_vertices: ROI polygon vertices
        
        Returns:
            Masked edge image
        """
        mask = ROISelector.create_polygon_mask(edges.shape, roi_vertices)
        masked_edges = ROISelector.apply_mask(edges, mask)
        return masked_edges
    
    def detect_lines(self, edges: np.ndarray) -> np.ndarray:
        """
        Detect lines using Hough Transform.
        
        Args:
            edges: Edge image
        
        Returns:
            Array of detected lines
        """
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=self.config['hough_threshold'],
            minLineLength=self.config['min_line_length'],
            maxLineGap=self.config['max_line_gap']
        )
        
        return lines if lines is not None else np.array([])
    
    def separate_left_right_lines(self, lines: np.ndarray, frame_width: int) -> Tuple[List, List]:
        """
        Separate lines into left and right lanes.
        
        Args:
            lines: Array of detected lines
            frame_width: Width of the frame
        
        Returns:
            Tuple of (left_lines, right_lines)
        """
        left_lines = []
        right_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate slope
            if x2 - x1 == 0:
                continue
            
            slope = (y2 - y1) / (x2 - x1)
            
            # Separate based on slope and position
            if slope < 0 and x1 < frame_width / 2 and x2 < frame_width / 2:
                left_lines.append(line)
            elif slope > 0 and x1 > frame_width / 2 and x2 > frame_width / 2:
                right_lines.append(line)
        
        return left_lines, right_lines
    
    def average_lines(self, lines: List) -> Optional[Tuple[int, int, int, int]]:
        """
        Calculate average line from a list of lines.
        
        Args:
            lines: List of lines
        
        Returns:
            Average line as (x1, y1, x2, y2) or None
        """
        if not lines:
            return None
        
        # Separate x and y coordinates
        x_coords = []
        y_coords = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        
        # Fit line using linear regression
        if len(x_coords) < 2:
            return None
        
        # Fit polynomial of degree 1
        coefficients = np.polyfit(y_coords, x_coords, 1)
        polynomial = np.poly1d(coefficients)
        
        # Calculate line endpoints
        y_min = min(y_coords)
        y_max = max(y_coords)
        
        x_min = int(polynomial(y_min))
        x_max = int(polynomial(y_max))
        
        return (x_min, y_min, x_max, y_max)
    
    def calculate_lane_curvature(self, left_line: Optional[Tuple], 
                                right_line: Optional[Tuple],
                                frame_height: int) -> float:
        """
        Estimate lane curvature.
        
        Args:
            left_line: Left lane line
            right_line: Right lane line
            frame_height: Height of the frame
        
        Returns:
            Curvature estimate
        """
        if left_line is None or right_line is None:
            return 0.0
        
        # Calculate lane width at bottom
        _, y1, _, y2 = left_line
        _, _, x_right_bottom, _ = right_line
        x_left_bottom = left_line[2]
        
        lane_width = x_right_bottom - x_left_bottom
        
        # Simple curvature estimate based on lane width variation
        # This is a simplified approach
        curvature = 1.0 / (lane_width / 100.0) if lane_width > 0 else 0.0
        
        return curvature
    
    def calculate_lane_deviation(self, left_line: Optional[Tuple],
                               right_line: Optional[Tuple],
                               frame_width: int) -> float:
        """
        Calculate deviation from lane center.
        
        Args:
            left_line: Left lane line
            right_line: Right lane line
            frame_width: Width of the frame
        
        Returns:
            Deviation from center (negative = left, positive = right)
        """
        if left_line is None or right_line is None:
            return 0.0
        
        # Calculate lane center at bottom
        x_left_bottom = left_line[2]
        x_right_bottom = right_line[2]
        lane_center = (x_left_bottom + x_right_bottom) / 2
        
        # Calculate deviation from frame center
        frame_center = frame_width / 2
        deviation = lane_center - frame_center
        
        return deviation
    
    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Process a frame for lane detection.
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            Dictionary with detection results
        """
        start_time = time.time()
        
        height, width = frame.shape[:2]
        
        # Preprocess
        hsv = self.preprocess_frame(frame)
        
        # Apply color mask
        mask = self.apply_color_mask(hsv)
        
        # Detect edges
        edges = self.detect_edges(mask)
        
        # Define and apply ROI
        roi_vertices = self.define_roi(frame.shape)
        masked_edges = self.apply_roi_mask(edges, roi_vertices)
        
        # Detect lines
        lines = self.detect_lines(masked_edges)
        
        # Separate left and right lines
        left_lines, right_lines = self.separate_left_right_lines(lines, width)
        
        # Calculate average lines
        avg_left_line = self.average_lines(left_lines)
        avg_right_line = self.average_lines(right_lines)
        
        # Calculate metrics
        curvature = self.calculate_lane_curvature(avg_left_line, avg_right_line, height)
        deviation = self.calculate_lane_deviation(avg_left_line, avg_right_line, width)
        
        processing_time = time.time() - start_time
        
        return {
            'left_line': avg_left_line,
            'right_line': avg_right_line,
            'all_lines': lines,
            'lane_count': 2 if avg_left_line and avg_right_line else (1 if avg_left_line or avg_right_line else 0),
            'curvature': curvature,
            'deviation': deviation,
            'processing_time': processing_time,
            'lane_confidence': 1.0 if avg_left_line and avg_right_line else 0.5
        }
    
    def draw_lanes(self, frame: np.ndarray, results: Dict[str, Any]) -> np.ndarray:
        """
        Draw detected lanes on frame.
        
        Args:
            frame: Input frame
            results: Detection results from process_frame
        
        Returns:
            Frame with drawn lanes
        """
        result = frame.copy()
        
        # Draw all detected lines
        if len(results['all_lines']) > 0:
            for line in results['all_lines']:
                x1, y1, x2, y2 = line[0]
                cv2.line(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw average left lane
        if results['left_line'] is not None:
            x1, y1, x2, y2 = results['left_line']
            cv2.line(result, (x1, y1), (x2, y2), (255, 0, 0), 5)
        
        # Draw average right lane
        if results['right_line'] is not None:
            x1, y1, x2, y2 = results['right_line']
            cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 5)
        
        # Draw lane info
        info_text = f"Lanes: {results['lane_count']} | Deviation: {results['deviation']:.1f}px"
        cv2.putText(result, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return result


import time
