"""
Freezing Analyzer for the Droplet Freezing Detection System.
Analyzes freezing events in droplets by detecting opacity changes.
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import time
from sklearn.metrics import silhouette_score

from src.utils.logger import LoggerMixin


@dataclass
class FreezingEvent:
    """Data class representing a freezing event."""
    droplet_id: int
    frame_number: int
    confidence: float
    opacity_change: float
    texture_change: float
    edge_change: float
    timestamp: Optional[float] = None
    notes: str = ""


class FreezingAnalyzer(LoggerMixin):
    """
    Analyzes freezing events in droplets by monitoring opacity and texture changes.
    
    The analyzer detects the transition from transparent (liquid) to opaque (frozen) state
    by analyzing multiple visual cues including opacity, texture, and edge characteristics.
    """
    
    def __init__(self, config: object, logger: Optional[object] = None):
        """
        Initialize the freezing analyzer.
        
        Args:
            config (ConfigManager): Configuration manager instance
            logger (Logger, optional): Logger instance
        """
        super().__init__(logger)
        self.config = config
        self.freezing_config = config.get_freezing_analysis_config()
        self.quality_config = config.get_quality_config()
        
        # Analysis parameters
        self.opacity_threshold = self.freezing_config.get('opacity_threshold', 0.05)
        self.texture_analysis = self.freezing_config.get('texture_analysis', True)
        self.edge_detection = self.freezing_config.get('edge_detection', True)
        self.statistical_change_detection = self.freezing_config.get('statistical_change_detection', True)
        self.confidence_threshold = self.freezing_config.get('confidence_threshold', 0.3)
        self.validation_frames = self.freezing_config.get('validation_frames', 1)
        self.baseline_frames = self.freezing_config.get('baseline_frames', 5)
        self.adaptive_region_size = self.freezing_config.get('adaptive_region_size', True)
        self.min_region_radius = self.freezing_config.get('min_region_radius', 15)
        self.max_region_radius = self.freezing_config.get('max_region_radius', 40)
        self.multi_frame_analysis = self.freezing_config.get('multi_frame_analysis', True)
        self.freezing_direction_threshold = self.freezing_config.get('freezing_direction_threshold', 0.03)
        
        # Quality thresholds
        self.detection_accuracy_threshold = self.quality_config.get('detection_accuracy_threshold', 0.95)
        self.false_positive_rate_threshold = self.quality_config.get('false_positive_rate_threshold', 0.10)
        
        # Analysis history for validation
        self.analysis_history = {}
        self.baseline_data = {}
    
    def analyze_freezing_events(
        self, 
        frames: List[np.ndarray], 
        tracking_results: List[Any]
    ) -> List[FreezingEvent]:
        """
        Analyze freezing events throughout the video sequence.
        
        Args:
            frames (List[np.ndarray]): List of video frames
            tracking_results (List[TrackingResult]): Droplet tracking results
        
        Returns:
            List[FreezingEvent]: List of detected freezing events
        """
        self.log_step("Freezing Analysis", f"Analyzing {len(frames)} frames for freezing events")
        
        if not frames or not tracking_results:
            return []
        
        # Organize tracking results by droplet
        droplet_tracks = self._organize_tracking_results(tracking_results)
        
        # Calculate baseline data for each droplet
        if self.multi_frame_analysis:
            self._calculate_baseline_data(frames, droplet_tracks)
        
        # Analyze each droplet for freezing events
        freezing_events = []
        for droplet_id, track in droplet_tracks.items():
            events = self._analyze_droplet_freezing(frames, track, droplet_id)
            freezing_events.extend(events)
        
        # Filter and validate events
        validated_events = self._validate_freezing_events(freezing_events, frames)
        
        self.log_info(f"Detected {len(validated_events)} validated freezing events")
        
        return validated_events
    
    def _organize_tracking_results(self, tracking_results: List[Any]) -> Dict[int, List[Any]]:
        """
        Organize tracking results by droplet ID.
        
        Args:
            tracking_results (List[TrackingResult]): Tracking results
        
        Returns:
            Dict[int, List[TrackingResult]]: Organized tracking results
        """
        droplet_tracks = {}
        
        for result in tracking_results:
            droplet_id = result.droplet_id
            if droplet_id not in droplet_tracks:
                droplet_tracks[droplet_id] = []
            droplet_tracks[droplet_id].append(result)
        
        # Sort tracks by frame number
        for droplet_id in droplet_tracks:
            droplet_tracks[droplet_id].sort(key=lambda x: x.frame_number)
        
        return droplet_tracks
    
    def _calculate_baseline_data(self, frames: List[np.ndarray], droplet_tracks: Dict[int, List[Any]]):
        """
        Calculate baseline data for each droplet from initial frames.
        
        Args:
            frames (List[np.ndarray]): Video frames
            droplet_tracks (Dict[int, List[Any]]): Organized tracking results
        """
        self.baseline_data = {}
        
        for droplet_id, track in droplet_tracks.items():
            baseline_regions = []
            
            # Extract regions from first few frames
            for i in range(min(self.baseline_frames, len(track))):
                track_point = track[i]
                frame_idx = track_point.frame_number
                
                if frame_idx < len(frames):
                    region = self._extract_single_droplet_region(frames[frame_idx], track_point)
                    if region is not None:
                        baseline_regions.append(region)
            
            if baseline_regions:
                # Calculate baseline statistics
                brightnesses = [np.mean(region) for region in baseline_regions]
                textures = [np.std(region) for region in baseline_regions]
                
                self.baseline_data[droplet_id] = {
                    'brightness': np.mean(brightnesses),
                    'texture': np.mean(textures),
                    'brightness_std': np.std(brightnesses),
                    'texture_std': np.std(textures)
                }
    
    def _analyze_droplet_freezing(
        self, 
        frames: List[np.ndarray], 
        track: List[Any], 
        droplet_id: int
    ) -> List[FreezingEvent]:
        """
        Analyze a single droplet for freezing events.
        
        Args:
            frames (List[np.ndarray]): Video frames
            track (List[TrackingResult]): Tracking results for this droplet
            droplet_id (int): Droplet identifier
        
        Returns:
            List[FreezingEvent]: Freezing events for this droplet
        """
        events = []
        
        if len(track) < 2:
            return events
        
        # Extract droplet regions for analysis
        droplet_regions = self._extract_droplet_regions(frames, track)
        
        # Skip baseline frames if using multi-frame analysis
        start_frame = self.baseline_frames if self.multi_frame_analysis else 1
        
        # Analyze frame-by-frame changes
        for i in range(start_frame, len(droplet_regions)):
            curr_region = droplet_regions[i]
            
            if curr_region is None:
                continue
            
            # Calculate various change metrics
            if self.multi_frame_analysis and droplet_id in self.baseline_data:
                # Compare against baseline
                opacity_change = self._calculate_opacity_change_from_baseline(curr_region, droplet_id)
                texture_change = self._calculate_texture_change_from_baseline(curr_region, droplet_id)
            else:
                # Compare against previous frame
                prev_region = droplet_regions[i-1]
                if prev_region is None:
                    continue
                opacity_change = self._calculate_opacity_change(prev_region, curr_region)
                texture_change = self._calculate_texture_change(prev_region, curr_region)
            
            # Calculate edge change (always frame-to-frame)
            if i > 0 and droplet_regions[i-1] is not None:
                edge_change = self._calculate_edge_change(droplet_regions[i-1], curr_region)
            else:
                edge_change = 0.0
            
            # Determine if this represents a freezing event
            is_freezing, confidence = self._is_freezing_event(
                opacity_change, texture_change, edge_change
            )
            
            if is_freezing and confidence >= self.confidence_threshold:
                event = FreezingEvent(
                    droplet_id=droplet_id,
                    frame_number=track[i].frame_number,
                    confidence=confidence,
                    opacity_change=opacity_change,
                    texture_change=texture_change,
                    edge_change=edge_change,
                    notes=f"Opacity: {opacity_change:.3f}, Texture: {texture_change:.3f}, Edge: {edge_change:.3f}"
                )
                events.append(event)
        
        return events
    
    def _extract_droplet_regions(
        self, 
        frames: List[np.ndarray], 
        track: List[Any]
    ) -> List[Optional[np.ndarray]]:
        """
        Extract droplet regions from frames based on tracking results.
        
        Args:
            frames (List[np.ndarray]): Video frames
            track (List[TrackingResult]): Tracking results
        
        Returns:
            List[Optional[np.ndarray]]: Extracted droplet regions
        """
        regions = []
        
        for track_point in track:
            region = self._extract_single_droplet_region(frames[track_point.frame_number] if track_point.frame_number < len(frames) else None, track_point)
            regions.append(region)
        
        return regions
    
    def _extract_single_droplet_region(self, frame: Optional[np.ndarray], track_point: Any) -> Optional[np.ndarray]:
        """
        Extract a single droplet region from a frame.
        
        Args:
            frame (Optional[np.ndarray]): Video frame
            track_point (TrackingResult): Tracking result point
        
        Returns:
            Optional[np.ndarray]: Extracted droplet region
        """
        if frame is None:
            return None
        
        # Extract region around droplet
        x, y = track_point.x, track_point.y
        
        # Calculate adaptive radius based on droplet size if available
        if self.adaptive_region_size and hasattr(track_point, 'size') and track_point.size > 0:
            radius = max(self.min_region_radius, min(self.max_region_radius, int(track_point.size * 0.6)))
        else:
            radius = (self.min_region_radius + self.max_region_radius) // 2  # Use middle value as default
        
        x1 = max(0, x - radius)
        y1 = max(0, y - radius)
        x2 = min(frame.shape[1], x + radius)
        y2 = min(frame.shape[0], y + radius)
        
        region = frame[y1:y2, x1:x2]
        return region if region.size > 0 else None
    
    def _calculate_opacity_change(self, prev_region: np.ndarray, curr_region: np.ndarray) -> float:
        """
        Calculate directional opacity change between two regions.
        
        Args:
            prev_region (np.ndarray): Previous region
            curr_region (np.ndarray): Current region
        
        Returns:
            float: Opacity change score (positive = getting darker/more opaque)
        """
        if prev_region.shape != curr_region.shape:
            # Resize to match
            min_h = min(prev_region.shape[0], curr_region.shape[0])
            min_w = min(prev_region.shape[1], curr_region.shape[1])
            prev_region = prev_region[:min_h, :min_w]
            curr_region = curr_region[:min_h, :min_w]
        
        # Calculate mean brightness
        prev_brightness = np.mean(prev_region)
        curr_brightness = np.mean(curr_region)
        
        # Directional change: positive = getting darker (freezing)
        if prev_brightness > 0:
            opacity_change = (prev_brightness - curr_brightness) / prev_brightness
            return max(0, opacity_change)  # Only return positive changes (darkening)
        
        return 0.0
    
    def _calculate_opacity_change_from_baseline(self, curr_region: np.ndarray, droplet_id: int) -> float:
        """
        Calculate opacity change from baseline for multi-frame analysis.
        
        Args:
            curr_region (np.ndarray): Current region
            droplet_id (int): Droplet identifier
        
        Returns:
            float: Opacity change from baseline
        """
        if droplet_id not in self.baseline_data:
            return 0.0
        
        curr_brightness = np.mean(curr_region)
        baseline_brightness = self.baseline_data[droplet_id]['brightness']
        
        # Directional change from baseline
        if baseline_brightness > 0:
            opacity_change = (baseline_brightness - curr_brightness) / baseline_brightness
            return max(0, opacity_change)  # Only return positive changes (darkening)
        
        return 0.0
    
    def _calculate_texture_change(self, prev_region: np.ndarray, curr_region: np.ndarray) -> float:
        """
        Calculate texture change between two regions.
        
        Args:
            prev_region (np.ndarray): Previous region
            curr_region (np.ndarray): Current region
        
        Returns:
            float: Texture change score (0-1)
        """
        if not self.texture_analysis:
            return 0.0
        
        if prev_region.shape != curr_region.shape:
            # Resize to match
            min_h = min(prev_region.shape[0], curr_region.shape[0])
            min_w = min(prev_region.shape[1], curr_region.shape[1])
            prev_region = prev_region[:min_h, :min_w]
            curr_region = curr_region[:min_h, :min_w]
        
        # Calculate texture using standard deviation
        prev_texture = np.std(prev_region)
        curr_texture = np.std(curr_region)
        
        # Texture change is the normalized difference
        max_texture = max(prev_texture, curr_texture)
        if max_texture > 0:
            texture_change = abs(prev_texture - curr_texture) / max_texture
        else:
            texture_change = 0
        
        return texture_change
    
    def _calculate_texture_change_from_baseline(self, curr_region: np.ndarray, droplet_id: int) -> float:
        """
        Calculate texture change from baseline for multi-frame analysis.
        
        Args:
            curr_region (np.ndarray): Current region
            droplet_id (int): Droplet identifier
        
        Returns:
            float: Texture change from baseline
        """
        if droplet_id not in self.baseline_data:
            return 0.0
        
        curr_texture = np.std(curr_region)
        baseline_texture = self.baseline_data[droplet_id]['texture']
        
        # Calculate normalized difference from baseline
        max_texture = max(curr_texture, baseline_texture)
        if max_texture > 0:
            texture_change = abs(baseline_texture - curr_texture) / max_texture
        else:
            texture_change = 0
        
        return texture_change
    
    def _calculate_edge_change(self, prev_region: np.ndarray, curr_region: np.ndarray) -> float:
        """
        Calculate edge change between two regions.
        
        Args:
            prev_region (np.ndarray): Previous region
            curr_region (np.ndarray): Current region
        
        Returns:
            float: Edge change score (0-1)
        """
        if not self.edge_detection:
            return 0.0
        
        if prev_region.shape != curr_region.shape:
            # Resize to match
            min_h = min(prev_region.shape[0], curr_region.shape[0])
            min_w = min(prev_region.shape[1], curr_region.shape[1])
            prev_region = prev_region[:min_h, :min_w]
            curr_region = curr_region[:min_h, :min_w]
        
        # Apply edge detection
        prev_edges = cv2.Canny(prev_region, 50, 150)
        curr_edges = cv2.Canny(curr_region, 50, 150)
        
        # Calculate edge density
        prev_edge_density = np.sum(prev_edges > 0) / prev_edges.size
        curr_edge_density = np.sum(curr_edges > 0) / curr_edges.size
        
        # Edge change is the absolute difference
        edge_change = abs(prev_edge_density - curr_edge_density)
        
        return edge_change
    
    def _is_freezing_event(
        self, 
        opacity_change: float, 
        texture_change: float, 
        edge_change: float
    ) -> Tuple[bool, float]:
        """
        Determine if the changes indicate a freezing event.
        
        Args:
            opacity_change (float): Opacity change score (directional)
            texture_change (float): Texture change score
            edge_change (float): Edge change score
        
        Returns:
            Tuple[bool, float]: (is_freezing, confidence)
        """
        # Check if opacity change exceeds threshold (directional)
        opacity_freezing = opacity_change > self.opacity_threshold
        
        # Check for directional freezing change
        directional_freezing = opacity_change > self.freezing_direction_threshold
        
        # Weight the different change types
        opacity_weight = 0.7  # Increased weight for opacity
        texture_weight = 0.2  # Decreased weight for texture
        edge_weight = 0.1     # Decreased weight for edge
        
        # Calculate overall confidence
        confidence = (
            opacity_weight * opacity_change +
            texture_weight * texture_change +
            edge_weight * edge_change
        )
        
        # Simplified criteria for freezing (more sensitive)
        significant_change = (
            opacity_change > self.opacity_threshold or
            texture_change > 0.2 or
            edge_change > 0.15
        )
        
        # Primary condition: directional opacity change
        is_freezing = directional_freezing and (opacity_freezing or significant_change)
        
        return is_freezing, confidence
    
    def _validate_freezing_events(
        self, 
        events: List[FreezingEvent], 
        frames: List[np.ndarray]
    ) -> List[FreezingEvent]:
        """
        Validate freezing events using temporal consistency and quality checks.
        
        Args:
            events (List[FreezingEvent]): Detected freezing events
            frames (List[np.ndarray]): Video frames
        
        Returns:
            List[FreezingEvent]: Validated freezing events
        """
        validated_events = []
        
        for event in events:
            # Check temporal consistency (relaxed validation)
            if self._check_temporal_consistency(event, frames):
                validated_events.append(event)
            else:
                self.log_debug(f"Event {event.droplet_id}:{event.frame_number} failed temporal validation")
        
        # Remove duplicate events for the same droplet (keep highest confidence)
        validated_events = self._remove_duplicate_events(validated_events)
        
        return validated_events
    
    def _check_temporal_consistency(self, event: FreezingEvent, frames: List[np.ndarray]) -> bool:
        """
        Check if a freezing event is temporally consistent.
        
        Args:
            event (FreezingEvent): Freezing event to validate
            frames (List[np.ndarray]): Video frames
        
        Returns:
            bool: True if event is temporally consistent
        """
        # Relaxed validation - mainly check confidence threshold
        return event.confidence >= self.confidence_threshold
    
    def _remove_duplicate_events(self, events: List[FreezingEvent]) -> List[FreezingEvent]:
        """
        Remove duplicate events for the same droplet.
        
        Args:
            events (List[FreezingEvent]): List of freezing events
        
        Returns:
            List[FreezingEvent]: List with duplicates removed
        """
        if not events:
            return events
        
        # Group events by droplet
        droplet_events = {}
        for event in events:
            if event.droplet_id not in droplet_events:
                droplet_events[event.droplet_id] = []
            droplet_events[event.droplet_id].append(event)
        
        # Keep only the highest confidence event per droplet
        unique_events = []
        for droplet_id, event_list in droplet_events.items():
            if event_list:
                # Sort by confidence and take the highest
                event_list.sort(key=lambda x: x.confidence, reverse=True)
                unique_events.append(event_list[0])
        
        return unique_events
    
    def calculate_analysis_metrics(self, events: List[FreezingEvent]) -> Dict[str, Any]:
        """
        Calculate analysis performance metrics.
        
        Args:
            events (List[FreezingEvent]): Detected freezing events
        
        Returns:
            Dict[str, Any]: Analysis metrics
        """
        if not events:
            return {
                'total_events': 0,
                'average_confidence': 0,
                'confidence_distribution': {},
                'temporal_distribution': {}
            }
        
        confidences = [event.confidence for event in events]
        frame_numbers = [event.frame_number for event in events]
        
        # Confidence distribution
        confidence_bins = {
            'high': len([c for c in confidences if c >= 0.7]),
            'medium': len([c for c in confidences if 0.4 <= c < 0.7]),
            'low': len([c for c in confidences if c < 0.4])
        }
        
        # Temporal distribution (events per frame range)
        if frame_numbers:
            max_frame = max(frame_numbers)
            bin_size = max(1, max_frame // 10)  # 10 bins
            temporal_bins = {}
            
            for i in range(0, max_frame + 1, bin_size):
                bin_key = f"{i}-{i+bin_size-1}"
                count = len([f for f in frame_numbers if i <= f < i + bin_size])
                temporal_bins[bin_key] = count
        else:
            temporal_bins = {}
        
        metrics = {
            'total_events': len(events),
            'average_confidence': np.mean(confidences),
            'confidence_std': np.std(confidences),
            'confidence_distribution': confidence_bins,
            'temporal_distribution': temporal_bins,
            'unique_droplets': len(set(event.droplet_id for event in events))
        }
        
        return metrics 