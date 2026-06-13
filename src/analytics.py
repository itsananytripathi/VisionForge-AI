"""
VisionForge AI - Analytics Engine
Real-Time Computer Vision Analytics Platform
"""

import json
import os
from typing import Dict, Any, List, Optional
from datetime import datetime
import logging
import numpy as np

logger = logging.getLogger(__name__)


class AnalyticsEngine:
    """Main analytics engine for aggregating and analyzing detection data."""
    
    def __init__(self, output_dir: str = "results"):
        """
        Initialize analytics engine.
        
        Args:
            output_dir: Directory to save analytics reports
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.face_detection_data = []
        self.object_detection_data = []
        self.lane_detection_data = []
        self.traffic_data = []
        
        logger.info("Analytics engine initialized")
    
    def record_face_detection(self, results: Dict[str, Any]):
        """Record face detection results."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'face_count': results.get('face_count', 0),
            'eye_count': results.get('eye_count', 0),
            'processing_time': results.get('processing_time', 0.0),
            'statistics': results.get('statistics', {})
        }
        self.face_detection_data.append(entry)
    
    def record_object_detection(self, results: Dict[str, Any]):
        """Record object detection/tracking results."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'object_count': results.get('object_count', 0),
            'tracking_accuracy': results.get('tracking_accuracy', 0.0),
            'processing_time': results.get('processing_time', 0.0)
        }
        self.object_detection_data.append(entry)
    
    def record_lane_detection(self, results: Dict[str, Any]):
        """Record lane detection results."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'lane_count': results.get('lane_count', 0),
            'curvature': results.get('curvature', 0.0),
            'deviation': results.get('deviation', 0.0),
            'lane_confidence': results.get('lane_confidence', 0.0),
            'processing_time': results.get('processing_time', 0.0)
        }
        self.lane_detection_data.append(entry)
    
    def record_traffic_analysis(self, results: Dict[str, Any]):
        """Record traffic analysis results."""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'vehicle_count': results.get('vehicle_count', 0),
            'density': results.get('density', 0.0),
            'density_level': results.get('density_level', 'unknown'),
            'average_speed': results.get('average_speed', 0.0),
            'congestion_score': results.get('congestion_score', 0.0),
            'congestion_level': results.get('congestion_level', 'unknown'),
            'processing_time': results.get('processing_time', 0.0)
        }
        self.traffic_data.append(entry)
    
    def generate_detection_summary(self) -> Dict[str, Any]:
        """Generate comprehensive detection summary."""
        summary = {
            'total_frames_processed': 0,
            'face_detection': self._analyze_face_data(),
            'object_detection': self._analyze_object_data(),
            'lane_detection': self._analyze_lane_data(),
            'traffic_analysis': self._analyze_traffic_data(),
            'generated_at': datetime.now().isoformat()
        }
        
        total_frames = (
            len(self.face_detection_data) +
            len(self.object_detection_data) +
            len(self.lane_detection_data) +
            len(self.traffic_data)
        )
        summary['total_frames_processed'] = total_frames
        
        return summary
    
    def _analyze_face_data(self) -> Dict[str, Any]:
        """Analyze face detection data."""
        if not self.face_detection_data:
            return {'total_detections': 0, 'avg_faces_per_frame': 0.0, 'avg_processing_time': 0.0}
        
        total_faces = sum(entry['face_count'] for entry in self.face_detection_data)
        avg_faces = total_faces / len(self.face_detection_data)
        avg_processing_time = np.mean([entry['processing_time'] for entry in self.face_detection_data])
        
        return {
            'total_detections': total_faces,
            'frames_processed': len(self.face_detection_data),
            'avg_faces_per_frame': avg_faces,
            'avg_processing_time': avg_processing_time,
            'max_faces_in_frame': max(entry['face_count'] for entry in self.face_detection_data)
        }
    
    def _analyze_object_data(self) -> Dict[str, Any]:
        """Analyze object detection data."""
        if not self.object_detection_data:
            return {'total_detections': 0, 'avg_objects_per_frame': 0.0, 'avg_accuracy': 0.0}
        
        total_objects = sum(entry['object_count'] for entry in self.object_detection_data)
        avg_objects = total_objects / len(self.object_detection_data)
        avg_accuracy = np.mean([entry['tracking_accuracy'] for entry in self.object_detection_data])
        
        return {
            'total_detections': total_objects,
            'frames_processed': len(self.object_detection_data),
            'avg_objects_per_frame': avg_objects,
            'avg_tracking_accuracy': avg_accuracy,
            'max_objects_in_frame': max(entry['object_count'] for entry in self.object_detection_data)
        }
    
    def _analyze_lane_data(self) -> Dict[str, Any]:
        """Analyze lane detection data."""
        if not self.lane_detection_data:
            return {'total_detections': 0, 'avg_lanes_per_frame': 0.0, 'avg_deviation': 0.0}
        
        total_lanes = sum(entry['lane_count'] for entry in self.lane_detection_data)
        avg_lanes = total_lanes / len(self.lane_detection_data)
        avg_deviation = np.mean([abs(entry['deviation']) for entry in self.lane_detection_data])
        avg_confidence = np.mean([entry['lane_confidence'] for entry in self.lane_detection_data])
        
        return {
            'total_detections': total_lanes,
            'frames_processed': len(self.lane_detection_data),
            'avg_lanes_per_frame': avg_lanes,
            'avg_deviation': avg_deviation,
            'avg_confidence': avg_confidence,
            'max_lanes_in_frame': max(entry['lane_count'] for entry in self.lane_detection_data)
        }
    
    def _analyze_traffic_data(self) -> Dict[str, Any]:
        """Analyze traffic analysis data."""
        if not self.traffic_data:
            return {'total_vehicles': 0, 'avg_density': 0.0, 'avg_speed': 0.0}
        
        total_vehicles = sum(entry['vehicle_count'] for entry in self.traffic_data)
        avg_density = np.mean([entry['density'] for entry in self.traffic_data])
        avg_speed = np.mean([entry['average_speed'] for entry in self.traffic_data])
        avg_congestion = np.mean([entry['congestion_score'] for entry in self.traffic_data])
        
        # Count congestion levels
        congestion_levels = [entry['congestion_level'] for entry in self.traffic_data]
        congestion_distribution = {
            'free': congestion_levels.count('free'),
            'light': congestion_levels.count('light'),
            'moderate': congestion_levels.count('moderate'),
            'heavy': congestion_levels.count('heavy'),
            'severe': congestion_levels.count('severe')
        }
        
        return {
            'total_vehicles_detected': total_vehicles,
            'frames_processed': len(self.traffic_data),
            'avg_density': avg_density,
            'avg_speed': avg_speed,
            'avg_congestion_score': avg_congestion,
            'congestion_distribution': congestion_distribution,
            'max_vehicles_in_frame': max(entry['vehicle_count'] for entry in self.traffic_data)
        }
    
    def save_report(self, report: Optional[Dict[str, Any]] = None, 
                   filename: Optional[str] = None) -> str:
        """
        Save analytics report to JSON file.
        
        Args:
            report: Optional report to save (generates new if None)
            filename: Optional filename (uses timestamp if None)
        
        Returns:
            Path to saved report
        """
        if report is None:
            report = self.generate_detection_summary()
        
        if filename is None:
            filename = f"analytics_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Analytics report saved to {filepath}")
        return filepath
    
    def save_raw_data(self, data_type: str = 'all') -> str:
        """
        Save raw detection data to JSON file.
        
        Args:
            data_type: Type of data to save ('face', 'object', 'lane', 'traffic', or 'all')
        
        Returns:
            Path to saved data file
        """
        data = {}
        
        if data_type in ['face', 'all']:
            data['face_detection'] = self.face_detection_data
        if data_type in ['object', 'all']:
            data['object_detection'] = self.object_detection_data
        if data_type in ['lane', 'all']:
            data['lane_detection'] = self.lane_detection_data
        if data_type in ['traffic', 'all']:
            data['traffic_analysis'] = self.traffic_data
        
        filename = f"raw_data_{data_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Raw data saved to {filepath}")
        return filepath
    
    def reset(self):
        """Reset all analytics data."""
        self.face_detection_data = []
        self.object_detection_data = []
        self.lane_detection_data = []
        self.traffic_data = []
        logger.info("Analytics data reset")


class StatisticsCalculator:
    """Calculate statistical metrics from detection data."""
    
    @staticmethod
    def calculate_mean(data: List[float]) -> float:
        """Calculate mean of data."""
        if not data:
            return 0.0
        return np.mean(data)
    
    @staticmethod
    def calculate_median(data: List[float]) -> float:
        """Calculate median of data."""
        if not data:
            return 0.0
        return np.median(data)
    
    @staticmethod
    def calculate_std(data: List[float]) -> float:
        """Calculate standard deviation of data."""
        if not data:
            return 0.0
        return np.std(data)
    
    @staticmethod
    def calculate_percentile(data: List[float], percentile: float) -> float:
        """Calculate percentile of data."""
        if not data:
            return 0.0
        return np.percentile(data, percentile)
    
    @staticmethod
    def calculate_min_max(data: List[float]) -> tuple:
        """Calculate min and max of data."""
        if not data:
            return (0.0, 0.0)
        return (min(data), max(data))
    
    @staticmethod
    def generate_statistics_report(data: List[float]) -> Dict[str, float]:
        """Generate comprehensive statistics report."""
        return {
            'count': len(data),
            'mean': StatisticsCalculator.calculate_mean(data),
            'median': StatisticsCalculator.calculate_median(data),
            'std': StatisticsCalculator.calculate_std(data),
            'min': StatisticsCalculator.calculate_min_max(data)[0],
            'max': StatisticsCalculator.calculate_min_max(data)[1],
            'p25': StatisticsCalculator.calculate_percentile(data, 25),
            'p50': StatisticsCalculator.calculate_percentile(data, 50),
            'p75': StatisticsCalculator.calculate_percentile(data, 75),
            'p90': StatisticsCalculator.calculate_percentile(data, 90),
            'p95': StatisticsCalculator.calculate_percentile(data, 95),
            'p99': StatisticsCalculator.calculate_percentile(data, 99)
        }


class PerformanceProfiler:
    """Profile and analyze performance metrics."""
    
    def __init__(self):
        """Initialize performance profiler."""
        self.metrics = {
            'fps': [],
            'latency': [],
            'processing_time': [],
            'memory_usage': [],
            'cpu_usage': []
        }
    
    def record_fps(self, fps: float):
        """Record FPS value."""
        self.metrics['fps'].append(fps)
    
    def record_latency(self, latency: float):
        """Record latency in milliseconds."""
        self.metrics['latency'].append(latency)
    
    def record_processing_time(self, processing_time: float):
        """Record processing time in seconds."""
        self.metrics['processing_time'].append(processing_time)
    
    def record_memory_usage(self, memory_mb: float):
        """Record memory usage in MB."""
        self.metrics['memory_usage'].append(memory_mb)
    
    def record_cpu_usage(self, cpu_percent: float):
        """Record CPU usage percentage."""
        self.metrics['cpu_usage'].append(cpu_percent)
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary."""
        summary = {}
        
        for metric_name, values in self.metrics.items():
            if values:
                stats = StatisticsCalculator.generate_statistics_report(values)
                summary[metric_name] = stats
            else:
                summary[metric_name] = {'count': 0, 'mean': 0.0}
        
        return summary
    
    def reset(self):
        """Reset all metrics."""
        self.metrics = {
            'fps': [],
            'latency': [],
            'processing_time': [],
            'memory_usage': [],
            'cpu_usage': []
        }
