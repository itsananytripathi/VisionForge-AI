"""
VisionForge AI - Face Detection Module
Real-Time Computer Vision Analytics Platform
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import logging
import time
from .utils import ImageProcessor, DrawingUtils, PerformanceTimer, ConfigManager

logger = logging.getLogger(__name__)


class FaceDetector:
    """Face detection using Haar Cascade classifiers."""
    
    def __init__(self, face_cascade_path: Optional[str] = None, 
                 eye_cascade_path: Optional[str] = None):
        """
        Initialize face detector.
        
        Args:
            face_cascade_path: Path to face cascade XML file
            eye_cascade_path: Path to eye cascade XML file
        """
        self.config = ConfigManager.get_config('face_detection')
        
        # Load Haar Cascade classifiers
        if face_cascade_path is None:
            face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if eye_cascade_path is None:
            eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        
        if self.face_cascade.empty():
            raise ValueError(f"Failed to load face cascade from {face_cascade_path}")
        if self.eye_cascade.empty():
            raise ValueError(f"Failed to load eye cascade from {eye_cascade_path}")
        
        logger.info("Face detector initialized successfully")
    
    def detect_faces(self, image: np.ndarray, 
                    scale_factor: Optional[float] = None,
                    min_neighbors: Optional[int] = None,
                    min_size: Optional[Tuple[int, int]] = None) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in an image.
        
        Args:
            image: Input image (BGR format)
            scale_factor: Scale factor for image pyramid
            min_neighbors: Minimum number of neighbors for detection
            min_size: Minimum face size (width, height)
        
        Returns:
            List of bounding boxes as (x, y, w, h)
        """
        if scale_factor is None:
            scale_factor = self.config['scale_factor']
        if min_neighbors is None:
            min_neighbors = self.config['min_neighbors']
        if min_size is None:
            min_size = self.config['min_size']
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        with PerformanceTimer("Face detection"):
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=min_size
            )
        
        logger.info(f"Detected {len(faces)} faces")
        return faces.tolist()
    
    def detect_eyes(self, image: np.ndarray, 
                   face_region: Optional[Tuple[int, int, int, int]] = None) -> List[Tuple[int, int, int, int]]:
        """
        Detect eyes in an image or face region.
        
        Args:
            image: Input image (BGR format)
            face_region: Optional face region (x, y, w, h) to search within
        
        Returns:
            List of eye bounding boxes as (x, y, w, h)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if face_region is not None:
            x, y, w, h = face_region
            roi_gray = gray[y:y+h, x:x+w]
            eyes = self.eye_cascade.detectMultiScale(roi_gray)
            # Adjust coordinates to image space
            eyes = [(x + ex, y + ey, ew, eh) for ex, ey, ew, eh in eyes]
        else:
            eyes = self.eye_cascade.detectMultiScale(gray)
        
        logger.info(f"Detected {len(eyes)} eyes")
        return eyes
    
    def detect_faces_with_eyes(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect faces and eyes simultaneously.
        
        Args:
            image: Input image (BGR format)
        
        Returns:
            Dictionary with faces, eyes, and metadata
        """
        start_time = time.time()
        
        faces = self.detect_faces(image)
        all_eyes = []
        
        for face in faces:
            eyes = self.detect_eyes(image, face)
            all_eyes.extend(eyes)
        
        processing_time = time.time() - start_time
        
        return {
            'faces': faces,
            'eyes': all_eyes,
            'face_count': len(faces),
            'eye_count': len(all_eyes),
            'processing_time': processing_time
        }
    
    def draw_detections(self, image: np.ndarray, 
                      faces: List[Tuple[int, int, int, int]],
                      eyes: List[Tuple[int, int, int, int]] = None,
                      show_confidence: bool = False) -> np.ndarray:
        """
        Draw face and eye detections on image.
        
        Args:
            image: Input image
            faces: List of face bounding boxes
            eyes: Optional list of eye bounding boxes
            show_confidence: Whether to show confidence scores
        
        Returns:
            Image with drawn detections
        """
        result = image.copy()
        
        # Draw faces
        for i, (x, y, w, h) in enumerate(faces):
            DrawingUtils.draw_bounding_box(result, (x, y, w, h), (255, 0, 0), 2)
            label = f"Face {i+1}"
            DrawingUtils.draw_label(result, label, (x, y - 10), (255, 0, 0), 0.7, 2)
        
        # Draw eyes
        if eyes:
            for (ex, ey, ew, eh) in eyes:
                DrawingUtils.draw_bounding_box(result, (ex, ey, ew, eh), (0, 0, 255), 2)
        
        return result
    
    def get_face_statistics(self, faces: List[Tuple[int, int, int, int]]) -> Dict[str, Any]:
        """
        Calculate statistics about detected faces.
        
        Args:
            faces: List of face bounding boxes
        
        Returns:
            Dictionary with face statistics
        """
        if not faces:
            return {
                'count': 0,
                'avg_width': 0,
                'avg_height': 0,
                'avg_area': 0,
                'total_area': 0
            }
        
        widths = [w for _, _, w, h in faces]
        heights = [h for _, _, w, h in faces]
        areas = [w * h for _, _, w, h in faces]
        
        return {
            'count': len(faces),
            'avg_width': np.mean(widths),
            'avg_height': np.mean(heights),
            'avg_area': np.mean(areas),
            'total_area': sum(areas),
            'min_area': min(areas),
            'max_area': max(areas)
        }
    
    def process_image(self, image_path: str, output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Process an image file for face detection.
        
        Args:
            image_path: Path to input image
            output_path: Optional path to save output image
        
        Returns:
            Dictionary with detection results
        """
        image = ImageProcessor.load_image(image_path)
        results = self.detect_faces_with_eyes(image)
        
        if output_path:
            result_image = self.draw_detections(image, results['faces'], results['eyes'])
            ImageProcessor.save_image(result_image, output_path)
        
        results['image_shape'] = image.shape
        results['statistics'] = self.get_face_statistics(results['faces'])
        
        return results


class FaceRecognition:
    """Face recognition capabilities (placeholder for future implementation)."""
    
    def __init__(self):
        logger.info("Face recognition module initialized")
    
    def recognize_faces(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Recognize faces in an image.
        
        Args:
            image: Input image
        
        Returns:
            List of recognized face data
        """
        # Placeholder for future implementation with deep learning models
        logger.warning("Face recognition not yet implemented")
        return []
