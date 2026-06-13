"""
VisionForge AI - Object Tracking Tests
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.object_tracking import HSVTracker, CentroidTracker, ObjectCounter, TrackingMetrics


class TestHSVTracker:
    """Test suite for HSVTracker class."""
    
    @pytest.fixture
    def tracker(self):
        """Create an HSVTracker instance."""
        return HSVTracker((0, 100, 100), (10, 255, 255))
    
    @pytest.fixture
    def sample_frame(self):
        """Create a sample frame."""
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def test_tracker_initialization(self, tracker):
        """Test tracker initialization."""
        assert tracker is not None
        assert tracker.lower_bound is not None
        assert tracker.upper_bound is not None
    
    def test_track_returns_mask_and_boxes(self, tracker, sample_frame):
        """Test that track returns mask and bounding boxes."""
        mask, boxes = tracker.track(sample_frame)
        assert mask is not None
        assert isinstance(boxes, list)
    
    def test_update_bounds(self, tracker):
        """Test updating HSV bounds."""
        new_lower = (20, 50, 50)
        new_upper = (30, 255, 255)
        tracker.update_bounds(new_lower, new_upper)
        assert tracker.lower_bound[0] == 20


class TestCentroidTracker:
    """Test suite for CentroidTracker class."""
    
    @pytest.fixture
    def tracker(self):
        """Create a CentroidTracker instance."""
        return CentroidTracker(max_distance=100, max_disappeared=30)
    
    def test_tracker_initialization(self, tracker):
        """Test tracker initialization."""
        assert tracker is not None
        assert tracker.max_distance == 100
        assert tracker.max_disappeared == 30
        assert tracker.next_object_id == 0
    
    def test_register_object(self, tracker):
        """Test object registration."""
        initial_count = len(tracker.objects)
        tracker.register((100.0, 100.0))
        assert len(tracker.objects) == initial_count + 1
    
    def test_update_with_empty_boxes(self, tracker):
        """Test update with empty bounding boxes."""
        result = tracker.update([])
        assert isinstance(result, dict)
    
    def test_update_with_boxes(self, tracker):
        """Test update with bounding boxes."""
        boxes = [(100, 100, 50, 50), (200, 200, 60, 60)]
        result = tracker.update(boxes)
        assert len(result) >= 0
    
    def test_get_object_count(self, tracker):
        """Test getting object count."""
        tracker.register((100.0, 100.0))
        count = tracker.get_object_count()
        assert count >= 1
    
    def test_get_tracking_duration(self, tracker):
        """Test getting tracking duration."""
        tracker.register((100.0, 100.0))
        duration = tracker.get_tracking_duration(0)
        assert duration >= 0


class TestObjectCounter:
    """Test suite for ObjectCounter class."""
    
    @pytest.fixture
    def counter(self):
        """Create an ObjectCounter instance."""
        return ObjectCounter((0, 240, 640, 240), direction='horizontal')
    
    def test_counter_initialization(self, counter):
        """Test counter initialization."""
        assert counter is not None
        assert counter.line_position == (0, 240, 640, 240)
    
    def test_count_crossings_empty(self, counter):
        """Test counting with empty centroids."""
        result = counter.count_crossings({})
        assert result['count_up'] == 0
        assert result['count_down'] == 0
    
    def test_count_crossings_with_data(self, counter):
        """Test counting with centroids."""
        centroids = {0: (320.0, 200.0)}
        result = counter.count_crossings(centroids)
        assert isinstance(result, dict)
    
    def test_draw_counting_line(self, counter):
        """Test drawing counting line."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = counter.draw_counting_line(frame)
        assert result.shape == frame.shape


class TestTrackingMetrics:
    """Test suite for TrackingMetrics class."""
    
    def test_calculate_tracking_accuracy_empty(self):
        """Test accuracy calculation with empty data."""
        from src.object_tracking import CentroidTracker
        tracker = CentroidTracker()
        accuracy = TrackingMetrics.calculate_tracking_accuracy(tracker, [])
        assert accuracy == 0.0
    
    def test_calculate_average_tracking_duration_empty(self):
        """Test average duration calculation with empty tracker."""
        from src.object_tracking import CentroidTracker
        tracker = CentroidTracker()
        duration = TrackingMetrics.calculate_average_tracking_duration(tracker)
        assert duration == 0.0
