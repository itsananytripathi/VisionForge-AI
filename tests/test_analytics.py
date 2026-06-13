"""
VisionForge AI - Analytics Tests
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.analytics import AnalyticsEngine, StatisticsCalculator, PerformanceProfiler


class TestAnalyticsEngine:
    """Test suite for AnalyticsEngine class."""
    
    @pytest.fixture
    def engine(self, tmp_path):
        """Create an AnalyticsEngine instance with temp directory."""
        return AnalyticsEngine(output_dir=str(tmp_path))
    
    def test_engine_initialization(self, engine):
        """Test engine initialization."""
        assert engine is not None
        assert engine.output_dir is not None
    
    def test_record_face_detection(self, engine):
        """Test recording face detection data."""
        results = {
            'face_count': 2,
            'eye_count': 4,
            'processing_time': 0.5,
            'statistics': {}
        }
        engine.record_face_detection(results)
        assert len(engine.face_detection_data) == 1
    
    def test_record_object_detection(self, engine):
        """Test recording object detection data."""
        results = {
            'object_count': 3,
            'tracking_accuracy': 0.95,
            'processing_time': 0.3
        }
        engine.record_object_detection(results)
        assert len(engine.object_detection_data) == 1
    
    def test_record_lane_detection(self, engine):
        """Test recording lane detection data."""
        results = {
            'lane_count': 2,
            'curvature': 0.1,
            'deviation': 5.0,
            'lane_confidence': 0.9,
            'processing_time': 0.4
        }
        engine.record_lane_detection(results)
        assert len(engine.lane_detection_data) == 1
    
    def test_record_traffic_analysis(self, engine):
        """Test recording traffic analysis data."""
        results = {
            'vehicle_count': 5,
            'density': 2.5,
            'density_level': 'medium',
            'average_speed': 30.0,
            'congestion_score': 40.0,
            'congestion_level': 'moderate',
            'processing_time': 0.6
        }
        engine.record_traffic_analysis(results)
        assert len(engine.traffic_data) == 1
    
    def test_generate_detection_summary(self, engine):
        """Test detection summary generation."""
        engine.record_face_detection({'face_count': 2, 'eye_count': 4, 'processing_time': 0.5, 'statistics': {}})
        summary = engine.generate_detection_summary()
        assert 'face_detection' in summary
        assert 'object_detection' in summary
        assert 'lane_detection' in summary
        assert 'traffic_analysis' in summary
    
    def test_save_report(self, engine, tmp_path):
        """Test saving report."""
        summary = engine.generate_detection_summary()
        filepath = engine.save_report(summary)
        assert os.path.exists(filepath)
    
    def test_save_raw_data(self, engine, tmp_path):
        """Test saving raw data."""
        engine.record_face_detection({'face_count': 2, 'eye_count': 4, 'processing_time': 0.5, 'statistics': {}})
        filepath = engine.save_raw_data('face')
        assert os.path.exists(filepath)
    
    def test_reset(self, engine):
        """Test analytics reset."""
        engine.record_face_detection({'face_count': 2, 'eye_count': 4, 'processing_time': 0.5, 'statistics': {}})
        engine.reset()
        assert len(engine.face_detection_data) == 0


class TestStatisticsCalculator:
    """Test suite for StatisticsCalculator class."""
    
    def test_calculate_mean(self):
        """Test mean calculation."""
        data = [1, 2, 3, 4, 5]
        mean = StatisticsCalculator.calculate_mean(data)
        assert mean == 3.0
    
    def test_calculate_mean_empty(self):
        """Test mean calculation with empty data."""
        mean = StatisticsCalculator.calculate_mean([])
        assert mean == 0.0
    
    def test_calculate_median(self):
        """Test median calculation."""
        data = [1, 2, 3, 4, 5]
        median = StatisticsCalculator.calculate_median(data)
        assert median == 3.0
    
    def test_calculate_std(self):
        """Test standard deviation calculation."""
        data = [1, 2, 3, 4, 5]
        std = StatisticsCalculator.calculate_std(data)
        assert std > 0
    
    def test_calculate_percentile(self):
        """Test percentile calculation."""
        data = [1, 2, 3, 4, 5]
        p50 = StatisticsCalculator.calculate_percentile(data, 50)
        assert p50 == 3.0
    
    def test_calculate_min_max(self):
        """Test min and max calculation."""
        data = [1, 2, 3, 4, 5]
        min_val, max_val = StatisticsCalculator.calculate_min_max(data)
        assert min_val == 1
        assert max_val == 5
    
    def test_generate_statistics_report(self):
        """Test statistics report generation."""
        data = [1, 2, 3, 4, 5]
        report = StatisticsCalculator.generate_statistics_report(data)
        assert 'count' in report
        assert 'mean' in report
        assert 'median' in report
        assert 'std' in report
        assert 'min' in report
        assert 'max' in report


class TestPerformanceProfiler:
    """Test suite for PerformanceProfiler class."""
    
    @pytest.fixture
    def profiler(self):
        """Create a PerformanceProfiler instance."""
        return PerformanceProfiler()
    
    def test_profiler_initialization(self, profiler):
        """Test profiler initialization."""
        assert profiler is not None
        assert profiler.process is not None
    
    def test_record_fps(self, profiler):
        """Test FPS recording."""
        profiler.record_fps(30.0)
        assert len(profiler.metrics['fps']) == 1
    
    def test_record_latency(self, profiler):
        """Test latency recording."""
        profiler.record_latency(25.0)
        assert len(profiler.metrics['latency']) == 1
    
    def test_record_processing_time(self, profiler):
        """Test processing time recording."""
        profiler.record_processing_time(0.033)
        assert len(profiler.metrics['processing_time']) == 1
    
    def test_record_memory_usage(self, profiler):
        """Test memory usage recording."""
        profiler.record_memory_usage(150.0)
        assert len(profiler.metrics['memory_usage']) == 1
    
    def test_record_cpu_usage(self, profiler):
        """Test CPU usage recording."""
        profiler.record_cpu_usage(50.0)
        assert len(profiler.metrics['cpu_usage']) == 1
    
    def test_get_performance_summary(self, profiler):
        """Test getting performance summary."""
        profiler.record_fps(30.0)
        profiler.record_latency(25.0)
        summary = profiler.get_performance_summary()
        assert 'fps' in summary
        assert 'latency' in summary
    
    def test_reset(self, profiler):
        """Test profiler reset."""
        profiler.record_fps(30.0)
        profiler.reset()
        assert len(profiler.metrics['fps']) == 0
