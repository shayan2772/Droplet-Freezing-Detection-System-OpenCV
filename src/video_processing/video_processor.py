"""
Video Processor for the Droplet Freezing Detection System.
Handles video file input, frame extraction, preprocessing, and region of interest detection.
"""

import cv2
import numpy as np
import time
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from tqdm import tqdm

from src.utils.logger import LoggerMixin


class VideoProcessor(LoggerMixin):
    """
    Video processor for handling video files and extracting frames.
    
    Supports common video formats (MP4, AVI, MOV) and provides preprocessing
    capabilities including noise reduction and histogram equalization.
    """
    
    def __init__(self, config: object, logger: Optional[object] = None):
        """
        Initialize the video processor.
        
        Args:
            config (ConfigManager): Configuration manager instance
            logger (Logger, optional): Logger instance
        """
        super().__init__(logger)
        self.config = config
        self.video_config = config.get_video_processing_config()
        self.performance_config = config.get_performance_config()
        
        # Supported video formats
        self.supported_formats = self.video_config.get('supported_formats', ['mp4', 'avi', 'mov'])
        
        # Processing settings
        self.frame_rate = self.video_config.get('frame_rate', 30)
        self.max_duration = self.video_config.get('max_video_duration', 3600)  # seconds
        
        # Preprocessing settings
        self.preprocessing_config = self.video_config.get('preprocessing', {})
        self.noise_reduction = self.preprocessing_config.get('noise_reduction', True)
        self.histogram_equalization = self.preprocessing_config.get('histogram_equalization', True)
        self.gaussian_blur_kernel = self.preprocessing_config.get('gaussian_blur_kernel', 3)
        
        # Performance settings
        self.memory_optimization = self.performance_config.get('memory_optimization', True)
        self.max_processing_speed = self.performance_config.get('max_processing_speed', 2.0)
    
    def process_video(self, video_path: Path) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """
        Process a video file and extract frames with metadata.
        
        Args:
            video_path (Path): Path to the video file
        
        Returns:
            Tuple[List[np.ndarray], Dict[str, Any]]: List of frames and metadata
        
        Raises:
            FileNotFoundError: If video file doesn't exist
            ValueError: If video format is not supported
            RuntimeError: If video processing fails
        """
        self.log_step("Video Processing", f"Processing video: {video_path}")
        
        # Validate video file
        self._validate_video_file(video_path)
        
        # Open video capture
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")
        
        try:
            # Get video properties
            metadata = self._get_video_metadata(cap)
            self.log_info(f"Video metadata: {metadata}")
            
            # Extract frames
            frames = self._extract_frames(cap, metadata)
            
            # Update metadata with processing info
            metadata['frames_extracted'] = len(frames)
            metadata['processing_time'] = time.time() - metadata.get('start_time', time.time())
            
            self.log_info(f"Successfully processed video: {len(frames)} frames extracted")
            
            return frames, metadata
            
        finally:
            cap.release()
    
    def _validate_video_file(self, video_path: Path):
        """
        Validate video file existence and format.
        
        Args:
            video_path (Path): Path to the video file
        
        Raises:
            FileNotFoundError: If video file doesn't exist
            ValueError: If video format is not supported
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        file_extension = video_path.suffix.lower().lstrip('.')
        if file_extension not in self.supported_formats:
            raise ValueError(
                f"Unsupported video format: {file_extension}. "
                f"Supported formats: {self.supported_formats}"
            )
    
    def _get_video_metadata(self, cap: cv2.VideoCapture) -> Dict[str, Any]:
        """
        Extract metadata from video capture.
        
        Args:
            cap (cv2.VideoCapture): Video capture object
        
        Returns:
            Dict[str, Any]: Video metadata
        """
        metadata = {
            'start_time': time.time(),
            'frame_width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'frame_height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS),
            'fourcc': int(cap.get(cv2.CAP_PROP_FOURCC))
        }
        
        # Validate video duration
        if metadata['duration'] > self.max_duration:
            self.log_warning(
                f"Video duration ({metadata['duration']:.1f}s) exceeds maximum "
                f"allowed duration ({self.max_duration}s)"
            )
        
        return metadata
    
    def _extract_frames(self, cap: cv2.VideoCapture, metadata: Dict[str, Any]) -> List[np.ndarray]:
        """
        Extract frames from video with preprocessing.
        
        Args:
            cap (cv2.VideoCapture): Video capture object
            metadata (Dict[str, Any]): Video metadata
        
        Returns:
            List[np.ndarray]: List of processed frames
        """
        frames = []
        frame_count = metadata['frame_count']
        
        self.log_info(f"Extracting {frame_count} frames from video")
        
        # Calculate frame skip for performance optimization
        frame_skip = self._calculate_frame_skip(metadata)
        
        with tqdm(total=frame_count, desc="Extracting frames") as pbar:
            frame_index = 0
            
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                # Skip frames if needed for performance
                if frame_index % frame_skip == 0:
                    # Preprocess frame
                    processed_frame = self._preprocess_frame(frame)
                    frames.append(processed_frame)
                
                frame_index += 1
                pbar.update(1)
                
                # Memory optimization: limit frames in memory
                if self.memory_optimization and len(frames) > 1000:
                    self.log_warning("Memory optimization: limiting frames in memory")
                    break
        
        return frames
    
    def _calculate_frame_skip(self, metadata: Dict[str, Any]) -> int:
        """
        Calculate frame skip for performance optimization.
        
        Args:
            metadata (Dict[str, Any]): Video metadata
        
        Returns:
            int: Number of frames to skip between extractions
        """
        video_fps = metadata['fps']
        target_fps = min(video_fps, self.frame_rate)
        
        # Calculate skip to achieve target processing speed
        if video_fps > target_fps:
            frame_skip = int(video_fps / target_fps)
        else:
            frame_skip = 1
        
        self.log_debug(f"Frame skip calculated: {frame_skip} (video_fps={video_fps}, target_fps={target_fps})")
        
        return frame_skip
    
    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess a single frame with noise reduction and enhancement.
        
        Args:
            frame (np.ndarray): Original frame
        
        Returns:
            np.ndarray: Preprocessed frame
        """
        processed_frame = frame.copy()
        
        # Convert to grayscale for processing
        if len(processed_frame.shape) == 3:
            processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2GRAY)
        
        # Apply noise reduction
        if self.noise_reduction:
            processed_frame = cv2.GaussianBlur(
                processed_frame, 
                (self.gaussian_blur_kernel, self.gaussian_blur_kernel), 
                0
            )
        
        # Apply histogram equalization
        if self.histogram_equalization:
            processed_frame = cv2.equalizeHist(processed_frame)
        
        return processed_frame
    
    def extract_roi(self, frame: np.ndarray, roi_coords: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
        """
        Extract region of interest from frame.
        
        Args:
            frame (np.ndarray): Input frame
            roi_coords (Tuple[int, int, int, int], optional): ROI coordinates (x, y, width, height)
        
        Returns:
            np.ndarray: ROI frame
        """
        if roi_coords is None:
            return frame
        
        x, y, w, h = roi_coords
        return frame[y:y+h, x:x+w]
    
    def detect_roi_automatically(self, frame: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Automatically detect region of interest containing droplets.
        
        Args:
            frame (np.ndarray): Input frame
        
        Returns:
            Tuple[int, int, int, int]: ROI coordinates (x, y, width, height)
        """
        # Simple ROI detection based on brightness variation
        # This is a basic implementation - can be enhanced with more sophisticated algorithms
        
        # Apply edge detection to find regions with high variation
        edges = cv2.Canny(frame, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Find the largest contour (assumed to be the droplet array)
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Add some padding
            padding = 20
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(frame.shape[1] - x, w + 2 * padding)
            h = min(frame.shape[0] - y, h + 2 * padding)
            
            return x, y, w, h
        else:
            # Return entire frame if no ROI detected
            return 0, 0, frame.shape[1], frame.shape[0]
    
    def get_frame_at_time(self, video_path: Path, timestamp: float) -> np.ndarray:
        """
        Extract a specific frame at a given timestamp.
        
        Args:
            video_path (Path): Path to the video file
            timestamp (float): Timestamp in seconds
        
        Returns:
            np.ndarray: Frame at the specified timestamp
        """
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")
        
        try:
            # Set video position to timestamp
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            
            ret, frame = cap.read()
            
            if not ret:
                raise RuntimeError(f"Failed to read frame at timestamp {timestamp}")
            
            return self._preprocess_frame(frame)
            
        finally:
            cap.release()
    
    def save_frame(self, frame: np.ndarray, output_path: Path):
        """
        Save a frame to file.
        
        Args:
            frame (np.ndarray): Frame to save
            output_path (Path): Output file path
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), frame)
        self.log_debug(f"Frame saved to: {output_path}")
    
    def calculate_processing_metrics(self, start_time: float, frame_count: int) -> Dict[str, Any]:
        """
        Calculate processing performance metrics.
        
        Args:
            start_time (float): Processing start time
            frame_count (int): Number of frames processed
        
        Returns:
            Dict[str, Any]: Performance metrics
        """
        processing_time = time.time() - start_time
        fps = frame_count / processing_time if processing_time > 0 else 0
        
        metrics = {
            'processing_time': processing_time,
            'frames_processed': frame_count,
            'processing_fps': fps,
            'processing_speed_ratio': fps / self.frame_rate if self.frame_rate > 0 else 0
        }
        
        return metrics 