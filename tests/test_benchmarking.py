"""
VisionForge AI - Benchmarking Tests
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.benchmarking import BenchmarkEngine, PerformanceMonitor


class TestBenchmarkEngine:
    """Test suite for BenchmarkEngine class."""
    
    @pytest.fixture
    def engine(self, tmp_path):
        """Create a BenchmarkEngine instance with temp directory."""
        return BenchmarkEngine(output_dir=str(tmp_path))
    
    def test_engine_initialization(self, engine):
        """Test engine initialization."""
        assert engine is not None
        assert engine.output_dir is not None
    
    def test_measure_fps(self, engine):
        """Test FPS measurement."""
        def dummy_func():
            return np.zeros((100, 100), dtype=np.uint8)
        
        results = engine.measure_fps(dummy_func, test_duration=1.0)
        assert 'average_fps' in results
        assert 'total_frames' in results
    
    def test_measure_latency(self, engine):
        """Test latency measurement."""
        def dummy_func():
            return np.zeros((100, 100), dtype=np.uint8)
        
        results = engine.measure_latency(dummy_func, iterations=10)
        assert 'average_latency_ms' in results
        assert 'median_latency_ms' in results
    
    def test_measure_cpu_memory(self, engine):
        """Test CPU and memory measurement."""
        def dummy_func():
            return np.zeros((100, 100), dtype=np.uint8)
        
        results = engine.measure_cpu_memory(dummy_func, duration=1.0)
        assert 'cpu_usage' in results
        assert 'memory_usage' in results
    
    def test_save_benchmark_results(self, engine, tmp_path):
        """Test saving benchmark results."""
        results = {
            'timestamp': '2024-01-01',
            'benchmarks': {}
        }
        filepath = engine.save_benchmark_results(results)
        assert os.path.exists(filepath)
    
    def test_compare_benchmarks(self, engine, tmp_path):
        """Test benchmark comparison."""
        baseline = {
            'benchmarks': {
                'fps': {'average_fps': 30.0},
                'latency': {'average_latency_ms': 25.0}
            }
        }
        current = {
            'benchmarks': {
                'fps': {'average_fps': 35.0},
                'latency': {'average_latency_ms': 20.0}
            }
        }
        
        baseline_path = os.path.join(tmp_path, 'baseline.json')
        current_path = os.path.join(tmp_path, 'current.json')
        
        import json
        with open(baseline_path, 'w') as f:
            json.dump(baseline, f)
        with open(current_path, 'w') as f:
            json.dump(current, f)
        
        comparison = engine.compare_benchmarks(baseline_path, current_path)
        assert 'comparisons' in comparison


class TestPerformanceMonitor:
    """Test suite for PerformanceMonitor class."""
    
    @pytest.fixture
    def monitor(self):
        """Create a PerformanceMonitor instance."""
        return PerformanceMonitor()
    
    def test_monitor_initialization(self, monitor):
        """Test monitor initialization."""
        assert monitor is not None
        assert monitor.process is not None
    
    def test_get_current_metrics(self, monitor):
        """Test getting current metrics."""
        metrics = monitor.get_current_metrics()
        assert 'cpu_percent' in metrics
        assert 'memory_mb' in metrics
        assert 'timestamp' in metrics
    
    def test_get_average_metrics_empty(self, monitor):
        """Test getting average metrics with no history."""
        avg = monitor.get_average_metrics()
        assert isinstance(avg, dict)
    
    def test_reset(self, monitor):
        """Test monitor reset."""
        monitor.get_current_metrics()
        monitor.reset()
        assert len(monitor.metrics_history) == 0
