"""
Droplet Detector for the Droplet Freezing Detection System.
Handles automatic droplet identification, tracking, and grid pattern detection.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from dataclasses import dataclass
from sklearn.cluster import KMeans
import time

from src.utils.logger import LoggerMixin


@dataclass
class Droplet:
    """
    Data class representing a detected droplet.
    """
    id: int
    x: int
    y: int
    radius: float
    area: float
    confidence: float
    grid_row: Optional[int] = None
    grid_col: Optional[int] = None
    
    def center(self) -> Tuple[int, int]:
        """Get the center coordinates of the droplet."""
        return (self.x, self.y)
    
    def bbox(self) -> Tuple[int, int, int, int]:
        """Get bounding box (x, y, width, height)."""
        r = int(self.radius)
        return (self.x - r, self.y - r, 2 * r, 2 * r)


@dataclass
class TrackingResult:
    """
    Data class representing droplet tracking results.
    """
    droplet_id: int
    frame_number: int
    x: int
    y: int
    confidence: float
    status: str = "tracked"  # tracked, lost, frozen


class DropletDetector(LoggerMixin):
    """
    Droplet detector for identifying and tracking droplets in video frames.
    
    Uses blob detection and optical flow tracking to maintain droplet identities
    throughout the video sequence.
    """
    
    def __init__(self, config: object, logger: Optional[object] = None):
        """
        Initialize the droplet detector.
        
        Args:
            config (ConfigManager): Configuration manager instance
            logger (Logger, optional): Logger instance
        """
        super().__init__(logger)
        self.config = config
        self.detection_config = config.get_droplet_detection_config()
        self.performance_config = config.get_performance_config()
        
        # Detection parameters
        self.min_droplet_size = self.detection_config.get('min_droplet_size', 10)
        self.max_droplet_size = self.detection_config.get('max_droplet_size', 500)
        self.detection_method = self.detection_config.get('detection_method', 'blob')
        
        # Blob detection parameters
        self.blob_params = self.detection_config.get('blob_params', {})
        self._setup_blob_detector()
        
        # Grid detection parameters
        self.grid_config = self.detection_config.get('grid_detection', {})
        self.expected_rows = self.grid_config.get('expected_rows', 8)
        self.expected_cols = self.grid_config.get('expected_cols', 12)
        self.grid_tolerance = self.grid_config.get('tolerance', 0.1)
        
        # Tracking parameters
        self.tracking_points = []
        self.tracking_ids = []
        self.next_droplet_id = 1
        
        # LK optical flow parameters
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
    
    def _setup_blob_detector(self):
        """Set up the blob detector with configured parameters."""
        params = cv2.SimpleBlobDetector_Params()
        
        # Threshold parameters
        params.minThreshold = self.blob_params.get('min_threshold', 50)
        params.maxThreshold = self.blob_params.get('max_threshold', 200)
        params.thresholdStep = self.blob_params.get('threshold_step', 10)
        
        # Area parameters
        params.filterByArea = True
        params.minArea = self.blob_params.get('min_area', 100)
        params.maxArea = self.blob_params.get('max_area', 5000)
        
        # Circularity parameters
        params.filterByCircularity = True
        params.minCircularity = self.blob_params.get('min_circularity', 0.1)
        
        # Convexity parameters
        params.filterByConvexity = True
        params.minConvexity = self.blob_params.get('min_convexity', 0.5)
        
        # Inertia parameters
        params.filterByInertia = True
        params.minInertiaRatio = self.blob_params.get('min_inertia_ratio', 0.1)
        
        # Create detector
        self.blob_detector = cv2.SimpleBlobDetector_create(params)
    
    def detect_droplets(self, frame: np.ndarray) -> List[Droplet]:
        """
        Detect droplets in a single frame.
        
        Args:
            frame (np.ndarray): Input frame
        
        Returns:
            List[Droplet]: List of detected droplets
        """
        self.log_step("Droplet Detection", f"Detecting droplets in frame")
        
        start_time = time.time()
        
        if self.detection_method == 'blob':
            droplets = self._detect_with_blob_detector(frame)
        elif self.detection_method == 'contour':
            droplets = self._detect_with_contour_analysis(frame)
        elif self.detection_method == 'watershed':
            droplets = self._detect_with_watershed(frame)
        else:
            raise ValueError(f"Unknown detection method: {self.detection_method}")
        
        # Detect grid pattern and assign grid coordinates
        if len(droplets) > 0:
            droplets = self._detect_grid_pattern(droplets)
        
        # Calculate performance metrics
        detection_time = time.time() - start_time
        self.log_info(f"Detected {len(droplets)} droplets in {detection_time:.2f}s")
        
        return droplets
    
    def _detect_with_blob_detector(self, frame: np.ndarray) -> List[Droplet]:
        """
        Detect droplets using blob detection.
        
        Args:
            frame (np.ndarray): Input frame
        
        Returns:
            List[Droplet]: List of detected droplets
        """
        # Detect blobs
        keypoints = self.blob_detector.detect(frame)
        
        droplets = []
        for i, kp in enumerate(keypoints):
            droplet = Droplet(
                id=self.next_droplet_id,
                x=int(kp.pt[0]),
                y=int(kp.pt[1]),
                radius=kp.size / 2,
                area=np.pi * (kp.size / 2) ** 2,
                confidence=kp.response
            )
            droplets.append(droplet)
            self.next_droplet_id += 1
        
        return droplets
    
    def _detect_with_contour_analysis(self, frame: np.ndarray) -> List[Droplet]:
        """
        Detect droplets using contour analysis.
        
        Args:
            frame (np.ndarray): Input frame
        
        Returns:
            List[Droplet]: List of detected droplets
        """
        # Apply threshold
        _, thresh = cv2.threshold(frame, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        droplets = []
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area
            if self.min_droplet_size <= area <= self.max_droplet_size:
                # Calculate center and radius
                (x, y), radius = cv2.minEnclosingCircle(contour)
                
                # Calculate circularity
                perimeter = cv2.arcLength(contour, True)
                circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
                
                # Filter by circularity
                if circularity > 0.5:
                    droplet = Droplet(
                        id=self.next_droplet_id,
                        x=int(x),
                        y=int(y),
                        radius=radius,
                        area=area,
                        confidence=circularity
                    )
                    droplets.append(droplet)
                    self.next_droplet_id += 1
        
        return droplets
    
    def _detect_with_watershed(self, frame: np.ndarray) -> List[Droplet]:
        """
        Detect droplets using watershed segmentation.
        
        Args:
            frame (np.ndarray): Input frame
        
        Returns:
            List[Droplet]: List of detected droplets
        """
        # Apply morphological operations
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(frame, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Sure background area
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        
        # Find sure foreground area
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
        
        # Find unknown region
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        # Marker labelling
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        # Apply watershed
        frame_color = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(frame_color, markers)
        
        # Extract droplets from markers
        droplets = []
        for marker_id in np.unique(markers):
            if marker_id <= 1:  # Skip background and border
                continue
            
            mask = (markers == marker_id).astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) > 0:
                contour = contours[0]
                area = cv2.contourArea(contour)
                
                if self.min_droplet_size <= area <= self.max_droplet_size:
                    (x, y), radius = cv2.minEnclosingCircle(contour)
                    
                    droplet = Droplet(
                        id=self.next_droplet_id,
                        x=int(x),
                        y=int(y),
                        radius=radius,
                        area=area,
                        confidence=0.8  # Default confidence for watershed
                    )
                    droplets.append(droplet)
                    self.next_droplet_id += 1
        
        return droplets
    
    def _detect_grid_pattern(self, droplets: List[Droplet]) -> List[Droplet]:
        """
        Detect grid pattern and assign grid coordinates to droplets.
        
        Args:
            droplets (List[Droplet]): List of detected droplets
        
        Returns:
            List[Droplet]: Droplets with grid coordinates assigned
        """
        if len(droplets) < 4:
            return droplets
        
        # Extract droplet positions
        positions = np.array([(d.x, d.y) for d in droplets])
        
        # Use K-means clustering to identify grid structure
        try:
            # Cluster by rows
            row_clusters = KMeans(n_clusters=min(self.expected_rows, len(droplets)), random_state=42)
            row_labels = row_clusters.fit_predict(positions[:, 1].reshape(-1, 1))
            
            # Cluster by columns
            col_clusters = KMeans(n_clusters=min(self.expected_cols, len(droplets)), random_state=42)
            col_labels = col_clusters.fit_predict(positions[:, 0].reshape(-1, 1))
            
            # Assign grid coordinates
            for i, droplet in enumerate(droplets):
                droplet.grid_row = row_labels[i]
                droplet.grid_col = col_labels[i]
            
            self.log_info(f"Grid pattern detected: {len(set(row_labels))} rows, {len(set(col_labels))} columns")
            
        except Exception as e:
            self.log_warning(f"Grid pattern detection failed: {e}")
        
        return droplets
    
    def track_droplets(self, frames: List[np.ndarray], initial_droplets: List[Droplet]) -> List[TrackingResult]:
        """
        Track droplets throughout the video sequence.
        
        Args:
            frames (List[np.ndarray]): List of video frames
            initial_droplets (List[Droplet]): Initial droplet detections
        
        Returns:
            List[TrackingResult]: Tracking results for all frames
        """
        self.log_step("Droplet Tracking", f"Tracking {len(initial_droplets)} droplets across {len(frames)} frames")
        
        tracking_results = []
        
        if len(frames) == 0 or len(initial_droplets) == 0:
            return tracking_results
        
        # Initialize tracking points
        prev_frame = frames[0]
        prev_points = np.array([droplet.center() for droplet in initial_droplets], dtype=np.float32)
        droplet_ids = [droplet.id for droplet in initial_droplets]
        
        # Add initial frame results
        for i, droplet in enumerate(initial_droplets):
            result = TrackingResult(
                droplet_id=droplet.id,
                frame_number=0,
                x=droplet.x,
                y=droplet.y,
                confidence=droplet.confidence,
                status="tracked"
            )
            tracking_results.append(result)
        
        # Track through subsequent frames
        for frame_idx in range(1, len(frames)):
            current_frame = frames[frame_idx]
            
            # Calculate optical flow
            next_points, status, error = cv2.calcOpticalFlowPyrLK(
                prev_frame, current_frame, prev_points, None, **self.lk_params
            )
            
            # Filter good points
            status_flat = status.flatten()
            good_indices = np.where(status_flat == 1)[0]
            good_new = next_points[status_flat == 1]
            good_old = prev_points[status_flat == 1]
            good_ids = [droplet_ids[i] for i in good_indices]
            good_errors = error.flatten()[good_indices] if error is not None else None
            
            # Add tracking results for current frame
            for i, (point, droplet_id) in enumerate(zip(good_new, good_ids)):
                x, y = point.ravel()
                
                confidence = 1.0 - good_errors[i] if good_errors is not None and i < len(good_errors) else 0.5
                
                result = TrackingResult(
                    droplet_id=droplet_id,
                    frame_number=frame_idx,
                    x=int(x),
                    y=int(y),
                    confidence=confidence,
                    status="tracked"
                )
                tracking_results.append(result)
            
            # Update for next iteration
            prev_frame = current_frame
            prev_points = good_new.reshape(-1, 1, 2)
            droplet_ids = good_ids
            
            # Log progress
            if frame_idx % 100 == 0:
                self.log_info(f"Tracking progress: {frame_idx}/{len(frames)} frames")
        
        self.log_info(f"Tracking completed: {len(tracking_results)} tracking points generated")
        
        return tracking_results
    
    def get_droplet_regions(self, frame: np.ndarray, droplets: List[Droplet], padding: int = 10) -> Dict[int, np.ndarray]:
        """
        Extract regions around detected droplets.
        
        Args:
            frame (np.ndarray): Input frame
            droplets (List[Droplet]): List of droplets
            padding (int): Padding around droplet region
        
        Returns:
            Dict[int, np.ndarray]: Dictionary mapping droplet IDs to their regions
        """
        regions = {}
        
        for droplet in droplets:
            # Calculate region bounds
            x, y, w, h = droplet.bbox()
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(frame.shape[1], x + w + padding)
            y2 = min(frame.shape[0], y + h + padding)
            
            # Extract region
            region = frame[y1:y2, x1:x2]
            regions[droplet.id] = region
        
        return regions
    
    def visualize_detections(self, frame: np.ndarray, droplets: List[Droplet]) -> np.ndarray:
        """
        Visualize detected droplets on the frame.
        
        Args:
            frame (np.ndarray): Input frame
            droplets (List[Droplet]): List of detected droplets
        
        Returns:
            np.ndarray: Frame with visualized detections
        """
        # Convert to color if needed
        if len(frame.shape) == 2:
            vis_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        else:
            vis_frame = frame.copy()
        
        # Draw droplets
        for droplet in droplets:
            center = (droplet.x, droplet.y)
            radius = int(droplet.radius)
            
            # Draw circle
            cv2.circle(vis_frame, center, radius, (0, 255, 0), 2)
            
            # Draw center point
            cv2.circle(vis_frame, center, 2, (0, 0, 255), -1)
            
            # Draw ID
            cv2.putText(vis_frame, str(droplet.id), (droplet.x + 5, droplet.y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Draw grid coordinates if available
            if droplet.grid_row is not None and droplet.grid_col is not None:
                grid_text = f"({droplet.grid_row},{droplet.grid_col})"
                cv2.putText(vis_frame, grid_text, (droplet.x + 5, droplet.y + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
        
        return vis_frame
    
    def calculate_detection_metrics(self, droplets: List[Droplet]) -> Dict[str, Any]:
        """
        Calculate detection performance metrics.
        
        Args:
            droplets (List[Droplet]): List of detected droplets
        
        Returns:
            Dict[str, Any]: Detection metrics
        """
        if len(droplets) == 0:
            return {
                'total_droplets': 0,
                'average_confidence': 0,
                'average_area': 0,
                'average_radius': 0,
                'grid_coverage': 0
            }
        
        confidences = [d.confidence for d in droplets]
        areas = [d.area for d in droplets]
        radii = [d.radius for d in droplets]
        
        # Calculate grid coverage
        grid_droplets = [d for d in droplets if d.grid_row is not None and d.grid_col is not None]
        grid_coverage = len(grid_droplets) / len(droplets) if len(droplets) > 0 else 0
        
        metrics = {
            'total_droplets': len(droplets),
            'average_confidence': np.mean(confidences),
            'average_area': np.mean(areas),
            'average_radius': np.mean(radii),
            'grid_coverage': grid_coverage,
            'confidence_std': np.std(confidences),
            'area_std': np.std(areas),
            'radius_std': np.std(radii)
        }
        
        return metrics 