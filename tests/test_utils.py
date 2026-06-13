"""
VisionForge AI - Utils Tests
"""

import pytest
import numpy as np
import sys
import os
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import (
    ImageProcessor,
    VideoProcessor,
    PerformanceTimer,
    MetricsCollector,
    DrawingUtils,
    ROISelector,
    ConfigManager,
    calculate_iou,
    calculate_distance,
    calculate_centroid
)


class TestImageProcessor:
    """Test suite for ImageProcessor class."""
    
    @pytest.fixture
    def sample_image(self):
        """Create a sample image."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def test_resize_image(self, sample_image):
        """Test image resizing."""
        resized = ImageProcessor.resize_image(sample_image, 320, 240)
        assert resized.shape == (240, 320, 3)
    
    def test_convert_to_grayscale(self, sample_image):
        """Test grayscale conversion."""
        gray = ImageProcessor.convert_to_grayscale(sample_image)
        assert gray.ndim == 2
    
    def test_convert_to_hsv(self, sample_image):
        """Test HSV conversion."""
        hsv = ImageProcessor.convert_to_hsv(sample_image)
        assert hsv.shape == sample_image.shape
    
    def test_apply_gaussian_blur(self, sample_image):
        """Test Gaussian blur."""
        blurred = ImageProcessor.apply_gaussian_blur(sample_image)
        assert blurred.shape == sample_image.shape
    
    def test_apply_canny_edge(self, sample_image):
        """Test Canny edge detection."""
        gray = ImageProcessor.convert_to_grayscale(sample_image)
        edges = ImageProcessor.apply_canny_edge(gray)
        assert edges.ndim == 2


class TestPerformanceTimer:
    """Test suite for PerformanceTimer class."""
    
    def test_timer_context_manager(self):
        """Test timer as context manager."""
        with PerformanceTimer("test_operation") as timer:
            pass
        assert timer.elapsed_time is not None
        assert timer.elapsed_time >= 0
    
    def test_get_elapsed_time(self):
        """Test getting elapsed time."""
        with PerformanceTimer("test_operation") as timer:
            import time
            time.sleep(0.01)
        elapsed = timer.get_elapsed_time()
        assert elapsed >= 0.01


class TestMetricsCollector:
    """Test suite for MetricsCollector class."""
    
    @pytest.fixture
    def collector(self):
        """Create a MetricsCollector instance."""
        return MetricsCollector()
    
    def test_collector_initialization(self, collector):
        """Test collector initialization."""
        assert collector is not None
        assert 'fps' in collector.metrics
    
    def test_record_fps(self, collector):
        """Test FPS recording."""
        collector.record_fps(30.0)
        assert len(collector.metrics['fps']) == 1
    
    def test_record_latency(self, collector):
        """Test latency recording."""
        collector.record_latency(25.0)
        assert len(collector.metrics['latency']) == 1
    
    def test_get_average_fps(self, collector):
        """Test getting average FPS."""
        collector.record_fps(30.0)
        collector.record_fps(40.0)
        avg = collector.get_average_fps()
        assert avg == 35.0
    
    def test_get_average_latency(self, collector):
        """Test getting average latency."""
        collector.record_latency(25.0)
        collector.record_latency(35.0)
        avg = collector.get_average_latency()
        assert avg == 30.0
    
    def test_reset(self, collector):
        """Test collector reset."""
        collector.record_fps(30.0)
        collector.reset()
        assert len(collector.metrics['fps']) == 0


class TestDrawingUtils:
    """Test suite for DrawingUtils class."""
    
    @pytest.fixture
    def sample_image(self):
        """Create a sample image."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def test_draw_bounding_box(self, sample_image):
        """Test drawing bounding box."""
        result = DrawingUtils.draw_bounding_box(sample_image, (100, 100, 50, 50))
        assert result.shape == sample_image.shape
    
    def test_draw_label(self, sample_image):
        """Test drawing label."""
        result = DrawingUtils.draw_label(sample_image, "Test", (100, 100))
        assert result.shape == sample_image.shape
    
    def test_draw_line(self, sample_image):
        """Test drawing line."""
        result = DrawingUtils.draw_line(sample_image, (0, 0), (100, 100))
        assert result.shape == sample_image.shape
    
    def test_draw_circle(self, sample_image):
        """Test drawing circle."""
        result = DrawingUtils.draw_circle(sample_image, (100, 100), 50)
        assert result.shape == sample_image.shape


class TestROISelector:
    """Test suite for ROISelector class."""
    
    def test_create_polygon_mask(self):
        """Test creating polygon mask."""
        mask = ROISelector.create_polygon_mask((480, 640), [(0, 480), (320, 240), (640, 480)])
        assert mask.shape == (480, 640)
    
    def test_apply_mask(self):
        """Test applying mask."""
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        mask = np.ones((480, 640), dtype=np.uint8)
        result = ROISelector.apply_mask(image, mask)
        assert result.shape == image.shape


class TestConfigManager:
    """Test suite for ConfigManager class."""
    
    def test_get_config(self):
        """Test getting configuration."""
        config = ConfigManager.get_config('face_detection')
        assert isinstance(config, dict)
    
    def test_default_config_exists(self):
        """Test that default config exists."""
        assert ConfigManager.DEFAULT_CONFIG is not None


class TestUtilityFunctions:
    """Test suite for utility functions."""
    
    def test_calculate_iou(self):
        """Test IoU calculation."""
        bbox1 = (0, 0, 100, 100)
        bbox2 = (50, 50, 100, 100)
        iou = calculate_iou(bbox1, bbox2)
        assert 0 <= iou <= 1
    
    def test_calculate_iou_no_overlap(self):
        """Test IoU with no overlap."""
        bbox1 = (0, 0, 100, 100)
        bbox2 = (200, 200, 100, 100)
        iou = calculate_iou(bbox1, bbox2)
        assert iou == 0.0
    
    def test_calculate_distance(self):
        """Test distance calculation."""
        dist = calculate_distance((0, 0), (3, 4))
        assert dist == 5.0
    
    def test_calculate_centroid(self):
        """Test centroid calculation."""
        centroid = calculate_centroid((0, 0, 100, 100))
        assert centroid == (50.0, 50.0)
