"""
VisionForge AI - Face Detection Tests
"""

import pytest
import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.face_detection import FaceDetector


class TestFaceDetector:
    """Test suite for FaceDetector class."""
    
    @pytest.fixture
    def detector(self):
        """Create a FaceDetector instance."""
        return FaceDetector()
    
    @pytest.fixture
    def sample_image(self):
        """Create a sample test image."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def test_detector_initialization(self, detector):
        """Test that detector initializes correctly."""
        assert detector is not None
        assert detector.face_cascade is not None
        assert detector.eye_cascade is not None
    
    def test_detect_faces_empty_image(self, detector, sample_image):
        """Test face detection on empty image."""
        faces = detector.detect_faces(sample_image)
        assert isinstance(faces, list)
        assert len(faces) == 0
    
    def test_detect_faces_returns_list(self, detector, sample_image):
        """Test that detect_faces returns a list."""
        faces = detector.detect_faces(sample_image)
        assert isinstance(faces, list)
    
    def test_detect_eyes_empty_image(self, detector, sample_image):
        """Test eye detection on empty image."""
        eyes = detector.detect_eyes(sample_image)
        assert isinstance(eyes, list)
    
    def test_detect_faces_with_eyes(self, detector, sample_image):
        """Test combined face and eye detection."""
        results = detector.detect_faces_with_eyes(sample_image)
        assert 'faces' in results
        assert 'eyes' in results
        assert 'face_count' in results
        assert 'eye_count' in results
        assert 'processing_time' in results
        assert isinstance(results['face_count'], int)
        assert isinstance(results['eye_count'], int)
    
    def test_draw_detections(self, detector, sample_image):
        """Test drawing detections on image."""
        faces = [(100, 100, 50, 50)]
        result = detector.draw_detections(sample_image, faces)
        assert result.shape == sample_image.shape
        assert result.dtype == sample_image.dtype
    
    def test_get_face_statistics_empty(self, detector):
        """Test face statistics with empty list."""
        stats = detector.get_face_statistics([])
        assert stats['count'] == 0
        assert stats['avg_width'] == 0
        assert stats['avg_height'] == 0
    
    def test_get_face_statistics_with_data(self, detector):
        """Test face statistics with data."""
        faces = [(100, 100, 50, 50), (200, 200, 60, 60)]
        stats = detector.get_face_statistics(faces)
        assert stats['count'] == 2
        assert stats['avg_width'] == 55.0
        assert stats['avg_height'] == 55.0
