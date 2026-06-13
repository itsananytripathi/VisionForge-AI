"""
VisionForge AI - Lane Detection Tests
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.lane_detection import LaneDetector


class TestLaneDetector:
    """Test suite for LaneDetector class."""
    
    @pytest.fixture
    def detector(self):
        """Create a LaneDetector instance."""
        return LaneDetector()
    
    @pytest.fixture
    def sample_frame(self):
        """Create a sample frame."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def test_detector_initialization(self, detector):
        """Test detector initialization."""
        assert detector is not None
        assert detector.config is not None
    
    def test_preprocess_frame(self, detector, sample_frame):
        """Test frame preprocessing."""
        result = detector.preprocess_frame(sample_frame)
        assert result.shape == sample_frame.shape
    
    def test_apply_color_mask(self, detector, sample_frame):
        """Test color mask application."""
        hsv = detector.preprocess_frame(sample_frame)
        mask = detector.apply_color_mask(hsv)
        assert mask is not None
        assert mask.ndim == 2
    
    def test_detect_edges(self, detector):
        """Test edge detection."""
        mask = np.zeros((480, 640), dtype=np.uint8)
        edges = detector.detect_edges(mask)
        assert edges is not None
        assert edges.ndim == 2
    
    def test_define_roi(self, detector, sample_frame):
        """Test ROI definition."""
        roi = detector.define_roi(sample_frame.shape)
        assert isinstance(roi, list)
        assert len(roi) == 3
    
    def test_apply_roi_mask(self, detector, sample_frame):
        """Test ROI mask application."""
        edges = np.zeros((480, 640), dtype=np.uint8)
        roi = detector.define_roi(sample_frame.shape)
        masked = detector.apply_roi_mask(edges, roi)
        assert masked.shape == edges.shape
    
    def test_detect_lines(self, detector):
        """Test line detection."""
        edges = np.zeros((480, 640), dtype=np.uint8)
        lines = detector.detect_lines(edges)
        assert lines is not None
    
    def test_separate_left_right_lines(self, detector):
        """Test left/right line separation."""
        lines = np.array([[[100, 200, 150, 300]], [[400, 200, 450, 300]]])
        left, right = detector.separate_left_right_lines(lines, 640)
        assert isinstance(left, list)
        assert isinstance(right, list)
    
    def test_average_lines_empty(self, detector):
        """Test averaging with empty lines."""
        result = detector.average_lines([])
        assert result is None
    
    def test_calculate_lane_curvature(self, detector):
        """Test lane curvature calculation."""
        curvature = detector.calculate_lane_curvature((100, 200, 150, 300), (400, 200, 450, 300), 480)
        assert isinstance(curvature, float)
    
    def test_calculate_lane_deviation(self, detector):
        """Test lane deviation calculation."""
        deviation = detector.calculate_lane_deviation((100, 400, 150, 400), (400, 400, 450, 400), 640)
        assert isinstance(deviation, float)
    
    def test_process_frame(self, detector, sample_frame):
        """Test complete frame processing."""
        results = detector.process_frame(sample_frame)
        assert 'left_line' in results
        assert 'right_line' in results
        assert 'lane_count' in results
        assert 'curvature' in results
        assert 'deviation' in results
        assert 'processing_time' in results
    
    def test_draw_lanes(self, detector, sample_frame):
        """Test drawing lanes on frame."""
        results = detector.process_frame(sample_frame)
        drawn = detector.draw_lanes(sample_frame, results)
        assert drawn.shape == sample_frame.shape
