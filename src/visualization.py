"""
VisionForge AI - Visualization Module
Real-Time Computer Vision Analytics Platform
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, Any, List, Optional
import logging
import json
import os

logger = logging.getLogger(__name__)


class DetectionVisualizer:
    """Visualize detection results using Plotly."""
    
    @staticmethod
    def create_detection_chart(detection_counts: List[int], 
                             timestamps: List[str]) -> go.Figure:
        """
        Create detection count over time chart.
        
        Args:
            detection_counts: List of detection counts
            timestamps: List of timestamps
        
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=detection_counts,
            mode='lines+markers',
            name='Detection Count',
            line=dict(color='#00ff00', width=2),
            marker=dict(size=6)
        ))
        
        fig.update_layout(
            title='Detection Count Over Time',
            xaxis_title='Time',
            yaxis_title='Count',
            template='plotly_dark',
            height=400
        )
        
        return fig
    
    @staticmethod
    def create_face_detection_chart(face_data: List[Dict[str, Any]]) -> go.Figure:
        """
        Create face detection statistics chart.
        
        Args:
            face_data: List of face detection results
        
        Returns:
            Plotly figure
        """
        timestamps = [d['timestamp'] for d in face_data]
        face_counts = [d['face_count'] for d in face_data]
        eye_counts = [d['eye_count'] for d in face_data]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=face_counts,
            mode='lines+markers',
            name='Faces',
            line=dict(color='#00ccff', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=eye_counts,
            mode='lines+markers',
            name='Eyes',
            line=dict(color='#ff6600', width=2)
        ))
        
        fig.update_layout(
            title='Face Detection Statistics',
            xaxis_title='Time',
            yaxis_title='Count',
            template='plotly_dark',
            height=400
        )
        
        return fig


class TrafficVisualizer:
    """Visualize traffic analytics using Plotly."""
    
    @staticmethod
    def create_traffic_density_chart(traffic_data: List[Dict[str, Any]]) -> go.Figure:
        """
        Create traffic density chart.
        
        Args:
            traffic_data: List of traffic analysis results
        
        Returns:
            Plotly figure
        """
        timestamps = [d['timestamp'] for d in traffic_data]
        densities = [d['density'] for d in traffic_data]
        vehicle_counts = [d['vehicle_count'] for d in traffic_data]
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Traffic Density', 'Vehicle Count'),
            vertical_spacing=0.1
        )
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=densities,
            mode='lines+markers',
            name='Density',
            line=dict(color='#00ff00', width=2)
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=vehicle_counts,
            mode='lines+markers',
            name='Vehicles',
            line=dict(color='#ffcc00', width=2)
        ), row=2, col=1)
        
        fig.update_layout(
            title='Traffic Analytics',
            template='plotly_dark',
            height=600
        )
        
        return fig
    
    @staticmethod
    def create_congestion_chart(traffic_data: List[Dict[str, Any]]) -> go.Figure:
        """
        Create congestion level chart.
        
        Args:
            traffic_data: List of traffic analysis results
        
        Returns:
            Plotly figure
        """
        congestion_levels = [d['congestion_level'] for d in traffic_data]
        level_counts = {
            'free': congestion_levels.count('free'),
            'light': congestion_levels.count('light'),
            'moderate': congestion_levels.count('moderate'),
            'heavy': congestion_levels.count('heavy'),
            'severe': congestion_levels.count('severe')
        }
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(level_counts.keys()),
                y=list(level_counts.values()),
                marker_color=['#00ff00', '#66ff00', '#ffff00', '#ff9900', '#ff0000']
            )
        ])
        
        fig.update_layout(
            title='Congestion Level Distribution',
            xaxis_title='Congestion Level',
            yaxis_title='Count',
            template='plotly_dark',
            height=400
        )
        
        return fig
    
    @staticmethod
    def create_speed_chart(traffic_data: List[Dict[str, Any]]) -> go.Figure:
        """
        Create vehicle speed chart.
        
        Args:
            traffic_data: List of traffic analysis results
        
        Returns:
            Plotly figure
        """
        timestamps = [d['timestamp'] for d in traffic_data]
        speeds = [d['average_speed'] for d in traffic_data]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=speeds,
            mode='lines+markers',
            name='Average Speed (km/h)',
            line=dict(color='#00ccff', width=2),
            fill='tozeroy'
        ))
        
        fig.update_layout(
            title='Average Vehicle Speed Over Time',
            xaxis_title='Time',
            yaxis_title='Speed (km/h)',
            template='plotly_dark',
            height=400
        )
        
        return fig


class PerformanceVisualizer:
    """Visualize performance metrics using Plotly."""
    
    @staticmethod
    def create_fps_chart(fps_data: List[float]) -> go.Figure:
        """
        Create FPS chart.
        
        Args:
            fps_data: List of FPS values
        
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            y=fps_data,
            mode='lines',
            name='FPS',
            line=dict(color='#00ff00', width=2)
        ))
        
        fig.add_hline(
            y=np.mean(fps_data),
            line_dash="dash",
            line_color="red",
            annotation_text=f"Average: {np.mean(fps_data):.2f} FPS"
        )
        
        fig.update_layout(
            title='Frames Per Second',
            yaxis_title='FPS',
            template='plotly_dark',
            height=400
        )
        
        return fig
    
    @staticmethod
    def create_latency_chart(latency_data: List[float]) -> go.Figure:
        """
        Create latency chart.
        
        Args:
            latency_data: List of latency values in milliseconds
        
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            y=latency_data,
            mode='lines',
            name='Latency (ms)',
            line=dict(color='#ff6600', width=2)
        ))
        
        fig.add_hline(
            y=np.mean(latency_data),
            line_dash="dash",
            line_color="red",
            annotation_text=f"Average: {np.mean(latency_data):.2f} ms"
        )
        
        fig.update_layout(
            title='Processing Latency',
            yaxis_title='Latency (ms)',
            template='plotly_dark',
            height=400
        )
        
        return fig
    
    @staticmethod
    def create_cpu_memory_chart(cpu_data: List[float], 
                               memory_data: List[float]) -> go.Figure:
        """
        Create CPU and memory usage chart.
        
        Args:
            cpu_data: List of CPU usage percentages
            memory_data: List of memory usage in MB
        
        Returns:
            Plotly figure
        """
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('CPU Usage (%)', 'Memory Usage (MB)'),
            vertical_spacing=0.1
        )
        
        fig.add_trace(go.Scatter(
            y=cpu_data,
            mode='lines',
            name='CPU %',
            line=dict(color='#ff0000', width=2)
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            y=memory_data,
            mode='lines',
            name='Memory MB',
            line=dict(color='#0000ff', width=2)
        ), row=2, col=1)
        
        fig.update_layout(
            title='System Resource Usage',
            template='plotly_dark',
            height=600
        )
        
        return fig
    
    @staticmethod
    def create_benchmark_comparison(baseline: Dict[str, Any], 
                                   current: Dict[str, Any]) -> go.Figure:
        """
        Create benchmark comparison chart.
        
        Args:
            baseline: Baseline benchmark results
            current: Current benchmark results
        
        Returns:
            Plotly figure
        """
        metrics = []
        baseline_values = []
        current_values = []
        
        if 'fps' in baseline.get('benchmarks', {}) and 'fps' in current.get('benchmarks', {}):
            metrics.append('FPS')
            baseline_values.append(baseline['benchmarks']['fps']['average_fps'])
            current_values.append(current['benchmarks']['fps']['average_fps'])
        
        if 'latency' in baseline.get('benchmarks', {}) and 'latency' in current.get('benchmarks', {}):
            metrics.append('Latency (ms)')
            baseline_values.append(baseline['benchmarks']['latency']['average_latency_ms'])
            current_values.append(current['benchmarks']['latency']['average_latency_ms'])
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='Baseline',
            x=metrics,
            y=baseline_values,
            marker_color='#666666'
        ))
        
        fig.add_trace(go.Bar(
            name='Current',
            x=metrics,
            y=current_values,
            marker_color='#00ff00'
        ))
        
        fig.update_layout(
            title='Benchmark Comparison',
            yaxis_title='Value',
            template='plotly_dark',
            height=400,
            barmode='group'
        )
        
        return fig


class LaneVisualizer:
    """Visualize lane detection results."""
    
    @staticmethod
    def create_lane_deviation_chart(lane_data: List[Dict[str, Any]]) -> go.Figure:
        """
        Create lane deviation chart.
        
        Args:
            lane_data: List of lane detection results
        
        Returns:
            Plotly figure
        """
        timestamps = [d['timestamp'] for d in lane_data]
        deviations = [d['deviation'] for d in lane_data]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=deviations,
            mode='lines+markers',
            name='Lane Deviation (px)',
            line=dict(color='#00ccff', width=2)
        ))
        
        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="white",
            annotation_text="Center"
        )
        
        fig.update_layout(
            title='Lane Deviation from Center',
            xaxis_title='Time',
            yaxis_title='Deviation (pixels)',
            template='plotly_dark',
            height=400
        )
        
        return fig
    
    @staticmethod
    def create_lane_confidence_chart(lane_data: List[Dict[str, Any]]) -> go.Figure:
        """
        Create lane confidence chart.
        
        Args:
            lane_data: List of lane detection results
        
        Returns:
            Plotly figure
        """
        timestamps = [d['timestamp'] for d in lane_data]
        confidences = [d['lane_confidence'] for d in lane_data]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=confidences,
            mode='lines+markers',
            name='Confidence',
            line=dict(color='#00ff00', width=2),
            fill='tozeroy'
        ))
        
        fig.update_layout(
            title='Lane Detection Confidence',
            xaxis_title='Time',
            yaxis_title='Confidence (0-1)',
            template='plotly_dark',
            height=400,
            yaxis_range=[0, 1]
        )
        
        return fig


class AnalyticsDashboard:
    """Create comprehensive analytics dashboard."""
    
    @staticmethod
    def create_summary_dashboard(analytics_data: Dict[str, Any]) -> go.Figure:
        """
        Create summary analytics dashboard.
        
        Args:
            analytics_data: Comprehensive analytics data
        
        Returns:
            Plotly figure with subplots
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Face Detection Summary',
                'Object Detection Summary',
                'Lane Detection Summary',
                'Traffic Analysis Summary'
            ),
            specs=[
                [{"type": "indicator"}, {"type": "indicator"}],
                [{"type": "indicator"}, {"type": "indicator"}]
            ]
        )
        
        # Face detection indicator
        face_data = analytics_data.get('face_detection', {})
        fig.add_trace(go.Indicator(
            mode="number+delta",
            value=face_data.get('total_detections', 0),
            title={'text': "Total Faces"},
            delta={'reference': 0}
        ), row=1, col=1)
        
        # Object detection indicator
        object_data = analytics_data.get('object_detection', {})
        fig.add_trace(go.Indicator(
            mode="number+delta",
            value=object_data.get('total_detections', 0),
            title={'text': "Total Objects"},
            delta={'reference': 0}
        ), row=1, col=2)
        
        # Lane detection indicator
        lane_data = analytics_data.get('lane_detection', {})
        fig.add_trace(go.Indicator(
            mode="number+delta",
            value=lane_data.get('total_detections', 0),
            title={'text': "Total Lanes"},
            delta={'reference': 0}
        ), row=2, col=1)
        
        # Traffic analysis indicator
        traffic_data = analytics_data.get('traffic_analysis', {})
        fig.add_trace(go.Indicator(
            mode="number+delta",
            value=traffic_data.get('total_vehicles_detected', 0),
            title={'text': "Total Vehicles"},
            delta={'reference': 0}
        ), row=2, col=2)
        
        fig.update_layout(
            title='VisionForge AI - Analytics Summary',
            template='plotly_dark',
            height=600
        )
        
        return fig
    
    @staticmethod
    def save_figure(fig: go.Figure, output_path: str):
        """
        Save figure to HTML file.
        
        Args:
            fig: Plotly figure
            output_path: Path to save HTML file
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.write_html(output_path)
        logger.info(f"Figure saved to {output_path}")
