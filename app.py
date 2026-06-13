"""
VisionForge AI - Streamlit Dashboard
Real-Time Computer Vision Analytics Platform
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from typing import Dict, Any
import time

# Import modules
from src.face_detection import FaceDetector
from src.object_tracking import CentroidTracker, HSVTracker
from src.lane_detection import LaneDetector
from src.traffic_analysis import TrafficAnalytics
from src.analytics import AnalyticsEngine, PerformanceProfiler
from src.benchmarking import BenchmarkEngine
from src.visualization import (
    DetectionVisualizer,
    TrafficVisualizer,
    PerformanceVisualizer,
    LaneVisualizer,
    AnalyticsDashboard
)

# Page configuration
st.set_page_config(
    page_title="VisionForge AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #00ff00;
        text-align: center;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #00ccff;
        text-align: center;
    }
    .metric-card {
        background-color: #1a1a1a;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analytics_engine' not in st.session_state:
    st.session_state.analytics_engine = AnalyticsEngine()
if 'performance_profiler' not in st.session_state:
    st.session_state.performance_profiler = PerformanceProfiler()
if 'benchmark_engine' not in st.session_state:
    st.session_state.benchmark_engine = BenchmarkEngine()

# Sidebar
st.sidebar.title("VisionForge AI")
st.sidebar.markdown("### Real-Time Computer Vision Analytics Platform")

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Image Analysis", "Video Analysis", "Webcam Mode", "Benchmark Dashboard"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Author")
st.sidebar.markdown("**Anany Tripathi**")
st.sidebar.markdown("AI Engineer")


def overview_page():
    """Overview page with system metrics."""
    st.markdown('<h1 class="main-header">VisionForge AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Real-Time Computer Vision Analytics Platform</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # System metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Active Module", "Overview", delta="System Ready")
    
    with col2:
        st.metric("FPS", "0", delta="Waiting for input")
    
    with col3:
        st.metric("Detection Count", "0", delta="No detections")
    
    with col4:
        st.metric("Processing Time", "0 ms", delta="Ready")
    
    st.markdown("---")
    
    # Feature cards
    st.markdown("### Platform Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Detection Modules**
        - Face Detection
        - Eye Detection
        - Object Tracking
        - Lane Detection
        - Traffic Analysis
        """)
    
    with col2:
        st.markdown("""
        **Analytics & Benchmarking**
        - Real-time Performance Metrics
        - Detection Analytics
        - Traffic Statistics
        - CPU/Memory Monitoring
        - FPS & Latency Tracking
        """)
    
    st.markdown("---")
    st.markdown("### Quick Start")
    st.markdown("Select a module from the navigation menu to begin analysis.")


def image_analysis_page():
    """Image analysis page."""
    st.markdown('<h1 class="main-header">Image Analysis</h1>', unsafe_allow_html=True)
    
    # Upload image
    uploaded_file = st.file_uploader("Upload an image", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file is not None:
        # Read image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Display original image
        col1, col2 = st.columns(2)
        with col1:
            st.image(image_rgb, caption="Original Image", use_column_width=True)
        
        # Select analysis type
        analysis_type = st.selectbox(
            "Select Analysis Type",
            ["Face Detection", "Lane Detection"]
        )
        
        if st.button("Run Analysis"):
            with st.spinner("Processing..."):
                start_time = time.time()
                
                if analysis_type == "Face Detection":
                    detector = FaceDetector()
                    results = detector.detect_faces_with_eyes(image)
                    processed_image = detector.draw_detections(image, results['faces'], results['eyes'])
                    
                    # Display results
                    with col2:
                        processed_rgb = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
                        st.image(processed_rgb, caption="Processed Image", use_column_width=True)
                    
                    # Display statistics
                    st.markdown("### Detection Statistics")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Faces Detected", results['face_count'])
                    col2.metric("Eyes Detected", results['eye_count'])
                    col3.metric("Processing Time", f"{results['processing_time']:.3f} s")
                    
                    # Record analytics
                    st.session_state.analytics_engine.record_face_detection(results)
                
                elif analysis_type == "Lane Detection":
                    detector = LaneDetector()
                    results = detector.process_frame(image)
                    processed_image = detector.draw_lanes(image, results)
                    
                    # Display results
                    with col2:
                        processed_rgb = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
                        st.image(processed_rgb, caption="Processed Image", use_column_width=True)
                    
                    # Display statistics
                    st.markdown("### Detection Statistics")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Lanes Detected", results['lane_count'])
                    col2.metric("Lane Deviation", f"{results['deviation']:.1f} px")
                    col3.metric("Processing Time", f"{results['processing_time']:.3f} s")
                    
                    # Record analytics
                    st.session_state.analytics_engine.record_lane_detection(results)
                
                processing_time = time.time() - start_time
                st.session_state.performance_profiler.record_processing_time(processing_time)


def video_analysis_page():
    """Video analysis page."""
    st.markdown('<h1 class="main-header">Video Analysis</h1>', unsafe_allow_html=True)
    
    # Upload video
    uploaded_file = st.file_uploader("Upload a video", type=['mp4', 'avi', 'mov'])
    
    if uploaded_file is not None:
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            video_path = tmp_file.name
        
        # Select analysis type
        analysis_type = st.selectbox(
            "Select Analysis Type",
            ["Traffic Analysis", "Lane Detection"]
        )
        
        if st.button("Process Video"):
            with st.spinner("Processing video..."):
                cap = cv2.VideoCapture(video_path)
                
                if analysis_type == "Traffic Analysis":
                    analytics = TrafficAnalytics()
                    frame_count = 0
                    
                    placeholder = st.empty()
                    progress_bar = st.progress(0)
                    
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        
                        results = analytics.process_frame(frame)
                        st.session_state.analytics_engine.record_traffic_analysis(results)
                        
                        frame_count += 1
                        if frame_count % 30 == 0:
                            progress = min(frame_count / 300, 1.0)
                            progress_bar.progress(progress)
                            placeholder.text(f"Processed {frame_count} frames...")
                        
                        if frame_count >= 300:  # Limit to 300 frames for demo
                            break
                    
                    cap.release()
                    
                    # Generate report
                    report = analytics.generate_report()
                    st.markdown("### Traffic Analysis Report")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Total Vehicles", report['total_vehicles_detected'])
                    col2.metric("Avg Density", f"{report['average_density']:.2f}")
                    col3.metric("Avg Speed", f"{report['average_speed']:.2f} km/h")
                    col4.metric("Avg Congestion", f"{report['average_congestion']:.1f}")
                
                elif analysis_type == "Lane Detection":
                    detector = LaneDetector()
                    frame_count = 0
                    
                    placeholder = st.empty()
                    progress_bar = st.progress(0)
                    
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        
                        results = detector.process_frame(frame)
                        st.session_state.analytics_engine.record_lane_detection(results)
                        
                        frame_count += 1
                        if frame_count % 30 == 0:
                            progress = min(frame_count / 300, 1.0)
                            progress_bar.progress(progress)
                            placeholder.text(f"Processed {frame_count} frames...")
                        
                        if frame_count >= 300:
                            break
                    
                    cap.release()
                    
                    st.markdown("### Lane Detection Complete")
                    st.metric("Frames Processed", frame_count)
                
                # Cleanup
                os.unlink(video_path)


def webcam_mode_page():
    """Webcam mode page."""
    st.markdown('<h1 class="main-header">Webcam Mode</h1>', unsafe_allow_html=True)
    
    st.warning("Webcam mode requires camera access. Click 'Start Camera' to begin.")
    
    if st.button("Start Camera"):
        st.markdown("### Real-time Camera Stream")
        
        # Placeholder for camera feed
        camera_placeholder = st.empty()
        metrics_placeholder = st.empty()
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            st.error("Could not open camera")
            return
        
        detector = FaceDetector()
        frame_count = 0
        fps_values = []
        
        stop_button = st.button("Stop Camera")
        
        while not stop_button:
            ret, frame = cap.read()
            if not ret:
                break
            
            start_time = time.time()
            
            # Detect faces
            results = detector.detect_faces_with_eyes(frame)
            processed_frame = detector.draw_detections(frame, results['faces'], results['eyes'])
            
            # Calculate FPS
            processing_time = time.time() - start_time
            fps = 1.0 / processing_time if processing_time > 0 else 0
            fps_values.append(fps)
            if len(fps_values) > 30:
                fps_values.pop(0)
            avg_fps = np.mean(fps_values)
            
            # Display frame
            frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            camera_placeholder.image(frame_rgb, caption=f"FPS: {avg_fps:.1f}", use_column_width=True)
            
            # Display metrics
            with metrics_placeholder.container():
                col1, col2, col3 = st.columns(3)
                col1.metric("FPS", f"{avg_fps:.1f}")
                col2.metric("Faces", results['face_count'])
                col3.metric("Eyes", results['eye_count'])
            
            frame_count += 1
            
            if frame_count >= 100:  # Limit for demo
                break
        
        cap.release()
        st.success("Camera stopped")


def benchmark_dashboard_page():
    """Benchmark dashboard page."""
    st.markdown('<h1 class="main-header">Benchmark Dashboard</h1>', unsafe_allow_html=True)
    
    # Run benchmark
    if st.button("Run Performance Benchmark"):
        with st.spinner("Running benchmark..."):
            # Simple processing function for benchmark
            def dummy_process():
                img = np.random.randint(0, 255, (640, 480, 3), dtype=np.uint8)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(gray, 100, 200)
                return edges
            
            # Run FPS benchmark
            fps_results = st.session_state.benchmark_engine.measure_fps(
                dummy_process,
                test_duration=5.0
            )
            
            # Run latency benchmark
            latency_results = st.session_state.benchmark_engine.measure_latency(
                dummy_process,
                iterations=50
            )
            
            # Display results
            st.markdown("### FPS Benchmark")
            col1, col2, col3 = st.columns(3)
            col1.metric("Average FPS", f"{fps_results['average_fps']:.2f}")
            col2.metric("Min Frame Time", f"{fps_results['min_frame_time_ms']:.2f} ms")
            col3.metric("Max Frame Time", f"{fps_results['max_frame_time_ms']:.2f} ms")
            
            st.markdown("### Latency Benchmark")
            col1, col2, col3 = st.columns(3)
            col1.metric("Average Latency", f"{latency_results['average_latency_ms']:.2f} ms")
            col2.metric("Median Latency", f"{latency_results['median_latency_ms']:.2f} ms")
            col3.metric("P95 Latency", f"{latency_results['p95_latency_ms']:.2f} ms")
            
            # Create charts
            st.markdown("### Performance Charts")
            
            # FPS chart
            fps_chart = PerformanceVisualizer.create_fps_chart([fps_results['average_fps']] * 10)
            st.plotly_chart(fps_chart, use_container_width=True)
            
            # Latency chart
            latency_chart = PerformanceVisualizer.create_latency_chart([latency_results['average_latency_ms']] * 10)
            st.plotly_chart(latency_chart, use_container_width=True)


# Main navigation
if page == "Overview":
    overview_page()
elif page == "Image Analysis":
    image_analysis_page()
elif page == "Video Analysis":
    video_analysis_page()
elif page == "Webcam Mode":
    webcam_mode_page()
elif page == "Benchmark Dashboard":
    benchmark_dashboard_page()

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #666;'>VisionForge AI © 2024 | Anany Tripathi</p>", unsafe_allow_html=True)
