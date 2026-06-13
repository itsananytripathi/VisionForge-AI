"""
VisionForge AI - Traffic Analysis Tests
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.traffic_analysis import (
    VehicleDetector,
    TrafficDensityEstimator,
    VehicleSpeedEstimator,
    TrafficCongestionAnalyzer,
    TrafficAnalytics
)


class TestVehicleDetector:
    """Test suite for VehicleDetector class."""
    
    @pytest.fixture
    def detector(self):
        """Create a VehicleDetector instance."""
        return VehicleDetector()
    
    @pytest.fixture
    def sample_frame(self):
        """Create a sample frame."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def test_detector_initialization(self, detector):
        """Test detector initialization."""
        assert detector is not None
        assert detector.bg_subtractor is not None
    
    def test_detect_vehicles_empty(self, detector, sample_frame):
        """Test vehicle detection on empty frame."""
        vehicles = detector.detect_vehicles(sample_frame)
        assert isinstance(vehicles, list)
    
    def test_detect_vehicles_returns_list(self, detector, sample_frame):
        """Test that detect_vehicles returns a list."""
        vehicles = detector.detect_vehicles(sample_frame)
        assert isinstance(vehicles, list)
    
    def test_reset_background(self, detector):
        """Test background reset."""
        detector.reset_background()
        assert detector.bg_subtractor is not None


class TestTrafficDensityEstimator:
    """Test suite for TrafficDensityEstimator class."""
    
    @pytest.fixture
    def estimator(self):
        """Create a TrafficDensityEstimator instance."""
        return TrafficDensityEstimator(window_size=30)
    
    def test_estimator_initialization(self, estimator):
        """Test estimator initialization."""
        assert estimator is not None
        assert estimator.window_size == 30
    
    def test_update(self, estimator):
        """Test density update."""
        density = estimator.update(5)
        assert isinstance(density, float)
    
    def test_get_density_level(self, estimator):
        """Test getting density level."""
        estimator.update(1)
        level = estimator.get_density_level()
        assert level in ['low', 'medium', 'high', 'unknown']
    
    def test_get_statistics(self, estimator):
        """Test getting statistics."""
        estimator.update(3)
        stats = estimator.get_statistics()
        assert 'current' in stats
        assert 'average' in stats
        assert 'level' in stats


class TestVehicleSpeedEstimator:
    """Test suite for VehicleSpeedEstimator class."""
    
    @pytest.fixture
    def estimator(self):
        """Create a VehicleSpeedEstimator instance."""
        return VehicleSpeedEstimator(fps=30.0, pixels_per_meter=10.0)
    
    def test_estimator_initialization(self, estimator):
        """Test estimator initialization."""
        assert estimator is not None
        assert estimator.fps == 30.0
    
    def test_update_position(self, estimator):
        """Test position update."""
        estimator.update_position(0, (100.0, 100.0))
        assert 0 in estimator.vehicle_positions
    
    def test_get_speed(self, estimator):
        """Test getting speed."""
        estimator.update_position(0, (100.0, 100.0))
        speed = estimator.get_speed(0)
        assert speed is None or isinstance(speed, float)
    
    def test_get_average_speed(self, estimator):
        """Test getting average speed."""
        avg_speed = estimator.get_average_speed()
        assert isinstance(avg_speed, float)
    
    def test_remove_vehicle(self, estimator):
        """Test vehicle removal."""
        estimator.update_position(0, (100.0, 100.0))
        estimator.remove_vehicle(0)
        assert 0 not in estimator.vehicle_positions


class TestTrafficCongestionAnalyzer:
    """Test suite for TrafficCongestionAnalyzer class."""
    
    @pytest.fixture
    def analyzer(self):
        """Create a TrafficCongestionAnalyzer instance."""
        return TrafficCongestionAnalyzer(max_capacity=10)
    
    def test_analyzer_initialization(self, analyzer):
        """Test analyzer initialization."""
        assert analyzer is not None
        assert analyzer.max_capacity == 10
    
    def test_calculate_congestion_score(self, analyzer):
        """Test congestion score calculation."""
        score = analyzer.calculate_congestion_score(5, 30.0)
        assert isinstance(score, float)
        assert 0 <= score <= 100
    
    def test_get_congestion_level(self, analyzer):
        """Test getting congestion level."""
        level = analyzer.get_congestion_level(10)
        assert level in ['free', 'light', 'moderate', 'heavy', 'severe']
    
    def test_get_average_congestion(self, analyzer):
        """Test getting average congestion."""
        avg = analyzer.get_average_congestion()
        assert isinstance(avg, float)


class TestTrafficAnalytics:
    """Test suite for TrafficAnalytics class."""
    
    @pytest.fixture
    def analytics(self):
        """Create a TrafficAnalytics instance."""
        return TrafficAnalytics(fps=30.0)
    
    @pytest.fixture
    def sample_frame(self):
        """Create a sample frame."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def test_analytics_initialization(self, analytics):
        """Test analytics initialization."""
        assert analytics is not None
        assert analytics.vehicle_detector is not None
    
    def test_process_frame(self, analytics, sample_frame):
        """Test frame processing."""
        results = analytics.process_frame(sample_frame)
        assert 'vehicle_count' in results
        assert 'density' in results
        assert 'congestion_score' in results
        assert 'processing_time' in results
    
    def test_generate_report(self, analytics, sample_frame):
        """Test report generation."""
        analytics.process_frame(sample_frame)
        report = analytics.generate_report()
        assert 'total_frames_processed' in report
        assert 'total_vehicles_detected' in report
    
    def test_reset(self, analytics):
        """Test analytics reset."""
        analytics.reset()
        assert len(analytics.analytics_history) == 0
