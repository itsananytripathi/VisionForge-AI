"""
VisionForge AI - Benchmark Engine
Real-Time Computer Vision Analytics Platform
"""

import cv2
import numpy as np
import time
import psutil
import os
from typing import Dict, Any, List, Callable, Optional
import logging
import json
from datetime import datetime
from .utils import VideoProcessor, PerformanceTimer, ConfigManager

logger = logging.getLogger(__name__)


class BenchmarkEngine:
    """Benchmark engine for measuring performance metrics."""
    
    def __init__(self, output_dir: str = "results"):
        """
        Initialize benchmark engine.
        
        Args:
            output_dir: Directory to save benchmark results
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.config = ConfigManager.get_config('benchmarking')
        logger.info("Benchmark engine initialized")
    
    def measure_fps(self, process_func: Callable, 
                   test_duration: float = 10.0) -> Dict[str, Any]:
        """
        Measure FPS of a processing function.
        
        Args:
            process_func: Function to benchmark
            test_duration: Duration of test in seconds
        
        Returns:
            FPS metrics
        """
        logger.info(f"Starting FPS benchmark for {test_duration} seconds")
        
        frame_times = []
        start_time = time.time()
        frame_count = 0
        
        while time.time() - start_time < test_duration:
            frame_start = time.time()
            
            try:
                process_func()
                frame_count += 1
            except Exception as e:
                logger.error(f"Error during FPS benchmark: {e}")
                break
            
            frame_end = time.time()
            frame_times.append(frame_end - frame_start)
        
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0.0
        avg_frame_time = np.mean(frame_times) if frame_times else 0.0
        
        results = {
            'total_frames': frame_count,
            'total_time': total_time,
            'average_fps': avg_fps,
            'average_frame_time_ms': avg_frame_time * 1000,
            'min_frame_time_ms': min(frame_times) * 1000 if frame_times else 0.0,
            'max_frame_time_ms': max(frame_times) * 1000 if frame_times else 0.0,
            'std_frame_time_ms': np.std(frame_times) * 1000 if frame_times else 0.0
        }
        
        logger.info(f"FPS benchmark complete: {avg_fps:.2f} FPS")
        return results
    
    def measure_latency(self, process_func: Callable, 
                       iterations: int = 100) -> Dict[str, Any]:
        """
        Measure latency of a processing function.
        
        Args:
            process_func: Function to benchmark
            iterations: Number of iterations
        
        Returns:
            Latency metrics
        """
        logger.info(f"Starting latency benchmark with {iterations} iterations")
        
        latencies = []
        
        for _ in range(iterations):
            start_time = time.time()
            
            try:
                process_func()
            except Exception as e:
                logger.error(f"Error during latency benchmark: {e}")
                continue
            
            end_time = time.time()
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
        
        results = {
            'iterations': len(latencies),
            'average_latency_ms': np.mean(latencies) if latencies else 0.0,
            'median_latency_ms': np.median(latencies) if latencies else 0.0,
            'min_latency_ms': min(latencies) if latencies else 0.0,
            'max_latency_ms': max(latencies) if latencies else 0.0,
            'p95_latency_ms': np.percentile(latencies, 95) if latencies else 0.0,
            'p99_latency_ms': np.percentile(latencies, 99) if latencies else 0.0,
            'std_latency_ms': np.std(latencies) if latencies else 0.0
        }
        
        logger.info(f"Latency benchmark complete: {results['average_latency_ms']:.2f} ms")
        return results
    
    def measure_cpu_memory(self, process_func: Callable, 
                          duration: float = 10.0) -> Dict[str, Any]:
        """
        Measure CPU and memory usage during processing.
        
        Args:
            process_func: Function to benchmark
            duration: Duration of monitoring in seconds
        
        Returns:
            CPU and memory metrics
        """
        logger.info(f"Starting CPU/memory benchmark for {duration} seconds")
        
        process = psutil.Process()
        cpu_samples = []
        memory_samples = []
        
        start_time = time.time()
        
        while time.time() - start_time < duration:
            try:
                # Run the function
                process_func()
                
                # Measure CPU and memory
                cpu_percent = process.cpu_percent(interval=0.1)
                memory_info = process.memory_info()
                memory_mb = memory_info.rss / (1024 * 1024)
                
                cpu_samples.append(cpu_percent)
                memory_samples.append(memory_mb)
                
            except Exception as e:
                logger.error(f"Error during CPU/memory benchmark: {e}")
                break
        
        results = {
            'duration': time.time() - start_time,
            'cpu_usage': {
                'average_percent': np.mean(cpu_samples) if cpu_samples else 0.0,
                'max_percent': max(cpu_samples) if cpu_samples else 0.0,
                'min_percent': min(cpu_samples) if cpu_samples else 0.0
            },
            'memory_usage': {
                'average_mb': np.mean(memory_samples) if memory_samples else 0.0,
                'max_mb': max(memory_samples) if memory_samples else 0.0,
                'min_mb': min(memory_samples) if memory_samples else 0.0
            }
        }
        
        logger.info(f"CPU/memory benchmark complete: CPU {results['cpu_usage']['average_percent']:.1f}%, Memory {results['memory_usage']['average_mb']:.1f} MB")
        return results
    
    def benchmark_video_processing(self, video_path: str, 
                                   process_func: Callable) -> Dict[str, Any]:
        """
        Benchmark video processing pipeline.
        
        Args:
            video_path: Path to video file
            process_func: Processing function that takes a frame and returns processed frame
        
        Returns:
            Video processing metrics
        """
        logger.info(f"Starting video processing benchmark: {video_path}")
        
        cap = VideoProcessor.load_video(video_path)
        props = VideoProcessor.get_video_properties(cap)
        
        frame_times = []
        frame_count = 0
        total_time = 0.0
        
        warmup_frames = self.config.get('warmup_frames', 10)
        test_frames = self.config.get('test_frames', 100)
        
        # Warmup
        for _ in range(warmup_frames):
            ret, frame = cap.read()
            if not ret:
                break
            try:
                process_func(frame)
            except Exception as e:
                logger.warning(f"Warmup frame error: {e}")
        
        # Benchmark
        for _ in range(test_frames):
            ret, frame = cap.read()
            if not ret:
                break
            
            start_time = time.time()
            
            try:
                process_func(frame)
                frame_count += 1
            except Exception as e:
                logger.error(f"Processing error: {e}")
                break
            
            end_time = time.time()
            frame_times.append(end_time - start_time)
        
        cap.release()
        
        total_time = sum(frame_times)
        avg_fps = frame_count / total_time if total_time > 0 else 0.0
        throughput_mbps = (props['width'] * props['height'] * 3 * frame_count) / (total_time * 1024 * 1024) if total_time > 0 else 0.0
        
        results = {
            'video_properties': props,
            'frames_processed': frame_count,
            'total_processing_time': total_time,
            'average_fps': avg_fps,
            'average_frame_time_ms': np.mean(frame_times) * 1000 if frame_times else 0.0,
            'throughput_mb_per_second': throughput_mbps,
            'processing_speed_pixels_per_second': (props['width'] * props['height'] * frame_count) / total_time if total_time > 0 else 0.0
        }
        
        logger.info(f"Video benchmark complete: {avg_fps:.2f} FPS, {throughput_mbps:.2f} MB/s")
        return results
    
    def run_comprehensive_benchmark(self, benchmark_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run comprehensive benchmark suite.
        
        Args:
            benchmark_config: Configuration dictionary with benchmark functions
        
        Returns:
            Comprehensive benchmark results
        """
        logger.info("Starting comprehensive benchmark suite")
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'benchmarks': {}
        }
        
        # FPS benchmark
        if 'fps_function' in benchmark_config:
            results['benchmarks']['fps'] = self.measure_fps(
                benchmark_config['fps_function'],
                benchmark_config.get('fps_duration', 10.0)
            )
        
        # Latency benchmark
        if 'latency_function' in benchmark_config:
            results['benchmarks']['latency'] = self.measure_latency(
                benchmark_config['latency_function'],
                benchmark_config.get('latency_iterations', 100)
            )
        
        # CPU/Memory benchmark
        if 'resource_function' in benchmark_config:
            results['benchmarks']['resources'] = self.measure_cpu_memory(
                benchmark_config['resource_function'],
                benchmark_config.get('resource_duration', 10.0)
            )
        
        # Video processing benchmark
        if 'video_path' in benchmark_config and 'video_function' in benchmark_config:
            results['benchmarks']['video'] = self.benchmark_video_processing(
                benchmark_config['video_path'],
                benchmark_config['video_function']
            )
        
        # Save results
        self.save_benchmark_results(results)
        
        logger.info("Comprehensive benchmark suite complete")
        return results
    
    def save_benchmark_results(self, results: Dict[str, Any], 
                              filename: Optional[str] = None) -> str:
        """
        Save benchmark results to JSON file.
        
        Args:
            results: Benchmark results
            filename: Optional filename (uses timestamp if None)
        
        Returns:
            Path to saved results
        """
        if filename is None:
            filename = f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Benchmark results saved to {filepath}")
        return filepath
    
    def compare_benchmarks(self, baseline_path: str, 
                         current_path: str) -> Dict[str, Any]:
        """
        Compare current benchmark results with baseline.
        
        Args:
            baseline_path: Path to baseline results
            current_path: Path to current results
        
        Returns:
            Comparison results
        """
        with open(baseline_path, 'r') as f:
            baseline = json.load(f)
        
        with open(current_path, 'r') as f:
            current = json.load(f)
        
        comparison = {
            'baseline': baseline_path,
            'current': current_path,
            'comparisons': {}
        }
        
        # Compare FPS
        if 'fps' in baseline.get('benchmarks', {}) and 'fps' in current.get('benchmarks', {}):
            baseline_fps = baseline['benchmarks']['fps']['average_fps']
            current_fps = current['benchmarks']['fps']['average_fps']
            fps_change = ((current_fps - baseline_fps) / baseline_fps) * 100 if baseline_fps > 0 else 0
            
            comparison['comparisons']['fps'] = {
                'baseline': baseline_fps,
                'current': current_fps,
                'change_percent': fps_change,
                'improvement': fps_change > 0
            }
        
        # Compare latency
        if 'latency' in baseline.get('benchmarks', {}) and 'latency' in current.get('benchmarks', {}):
            baseline_latency = baseline['benchmarks']['latency']['average_latency_ms']
            current_latency = current['benchmarks']['latency']['average_latency_ms']
            latency_change = ((current_latency - baseline_latency) / baseline_latency) * 100 if baseline_latency > 0 else 0
            
            comparison['comparisons']['latency'] = {
                'baseline': baseline_latency,
                'current': current_latency,
                'change_percent': latency_change,
                'improvement': latency_change < 0
            }
        
        return comparison


class PerformanceMonitor:
    """Real-time performance monitoring."""
    
    def __init__(self):
        """Initialize performance monitor."""
        self.process = psutil.Process()
        self.metrics_history = []
        logger.info("Performance monitor initialized")
    
    def get_current_metrics(self) -> Dict[str, float]:
        """Get current system metrics."""
        return {
            'cpu_percent': self.process.cpu_percent(interval=0.1),
            'memory_mb': self.process.memory_info().rss / (1024 * 1024),
            'memory_percent': self.process.memory_percent(),
            'threads': self.process.num_threads(),
            'timestamp': time.time()
        }
    
    def start_monitoring(self, interval: float = 1.0):
        """Start continuous monitoring (generator)."""
        while True:
            metrics = self.get_current_metrics()
            self.metrics_history.append(metrics)
            yield metrics
            time.sleep(interval)
    
    def get_average_metrics(self) -> Dict[str, float]:
        """Get average metrics over monitoring period."""
        if not self.metrics_history:
            return {}
        
        return {
            'avg_cpu_percent': np.mean([m['cpu_percent'] for m in self.metrics_history]),
            'avg_memory_mb': np.mean([m['memory_mb'] for m in self.metrics_history]),
            'avg_memory_percent': np.mean([m['memory_percent'] for m in self.metrics_history]),
            'max_cpu_percent': max([m['cpu_percent'] for m in self.metrics_history]),
            'max_memory_mb': max([m['memory_mb'] for m in self.metrics_history]),
            'samples': len(self.metrics_history)
        }
    
    def reset(self):
        """Reset monitoring history."""
        self.metrics_history = []
