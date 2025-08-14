"""
Video Processing Manager for handling async video processing tasks.
"""

import asyncio
import time
from pathlib import Path
from typing import Dict, Any, Callable, Optional, List
import json
import pandas as pd
import numpy as np

from src.utils.logger import LoggerMixin
from src.video_processing.video_processor import VideoProcessor
from src.droplet_detection.droplet_detector import DropletDetector
from src.freezing_analysis.freezing_analyzer import FreezingAnalyzer
from src.data_integration.data_integrator import DataIntegrator
from src.output_generation.output_generator import OutputGenerator


class VideoProcessingManager(LoggerMixin):
    """
    Manages video processing tasks asynchronously.
    
    Handles the complete pipeline from video input to results generation.
    """
    
    def __init__(self, config: object, logger: Optional[object] = None):
        """
        Initialize the video processing manager.
        
        Args:
            config (ConfigManager): Configuration manager instance
            logger (Logger, optional): Logger instance
        """
        super().__init__(logger)
        self.config = config
        
        # Initialize processing components
        self.video_processor = VideoProcessor(config, logger)
        self.droplet_detector = DropletDetector(config, logger)
        self.freezing_analyzer = FreezingAnalyzer(config, logger)
        self.data_integrator = DataIntegrator(config, logger)
        self.output_generator = OutputGenerator(config, logger)
    
    async def process_video_async(
        self,
        video_path: Path,
        temp_log_path: Path,
        output_dir: Path,
        progress_callback: Optional[Callable[[int, str], None]] = None
    ) -> Dict[str, Any]:
        """
        Process a video file asynchronously.
        
        Args:
            video_path (Path): Path to the video file
            temp_log_path (Path): Path to the temperature log file
            output_dir (Path): Output directory for results
            progress_callback (Callable, optional): Progress callback function
        
        Returns:
            Dict[str, Any]: Processing results
        """
        start_time = time.time()
        
        try:
            # Step 1: Process video and extract frames
            if progress_callback:
                progress_callback(10, "Processing video and extracting frames...")
            
            frames, frame_metadata = await self._run_in_executor(
                self.video_processor.process_video,
                video_path
            )
            
            if progress_callback:
                progress_callback(25, f"Extracted {len(frames)} frames from video")
            
            # Step 2: Detect droplets
            if progress_callback:
                progress_callback(35, "Detecting droplets...")
            
            droplets = await self._run_in_executor(
                self.droplet_detector.detect_droplets,
                frames[0] if frames else None
            )
            
            if not droplets:
                raise ValueError("No droplets detected in the video")
            
            if progress_callback:
                progress_callback(45, f"Detected {len(droplets)} droplets")
            
            # Step 3: Track droplets
            if progress_callback:
                progress_callback(50, "Tracking droplets throughout video...")
            
            tracking_results = await self._run_in_executor(
                self.droplet_detector.track_droplets,
                frames,
                droplets
            )
            
            if progress_callback:
                progress_callback(65, "Analyzing freezing events...")
            
            # Step 4: Analyze freezing events
            freezing_events = await self._run_in_executor(
                self.freezing_analyzer.analyze_freezing_events,
                frames,
                tracking_results
            )
            
            if progress_callback:
                progress_callback(75, f"Detected {len(freezing_events)} freezing events")
            
            # Step 5: Integrate with temperature data
            if progress_callback:
                progress_callback(85, "Integrating with temperature data...")
            
            temperature_data = await self._run_in_executor(
                self.data_integrator.load_temperature_data,
                temp_log_path
            )
            
            integrated_data = await self._run_in_executor(
                self.data_integrator.correlate_temperature_with_events,
                freezing_events,
                temperature_data,
                frame_metadata
            )
            
            # Step 6: Generate output
            if progress_callback:
                progress_callback(95, "Generating output files...")
            
            output_files = await self._run_in_executor(
                self.output_generator.generate_output,
                integrated_data,
                tracking_results,
                output_dir,
                video_path.stem
            )
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Prepare results
            results = self._prepare_results(
                integrated_data,
                tracking_results,
                droplets,
                freezing_events,
                output_files,
                processing_time,
                frame_metadata
            )
            
            if progress_callback:
                progress_callback(100, "Processing completed successfully!")
            
            return results
            
        except Exception as e:
            self.log_error(f"Video processing failed: {e}")
            raise
    
    async def _run_in_executor(self, func, *args):
        """
        Run a synchronous function in a thread executor.
        
        Args:
            func: Function to run
            *args: Function arguments
        
        Returns:
            Function result
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, func, *args)
    
    def _prepare_results(
        self,
        integrated_data: List[Dict[str, Any]],
        tracking_results: List[Any],
        droplets: List[Any],
        freezing_events: List[Any],
        output_files: Dict[str, Any],
        processing_time: float,
        frame_metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Prepare results dictionary for API response.
        
        Args:
            integrated_data: Integrated droplet and temperature data
            tracking_results: Droplet tracking results
            droplets: Detected droplets
            freezing_events: Freezing events
            output_files: Generated output files
            processing_time: Total processing time
            frame_metadata: Video frame metadata
        
        Returns:
            Dict[str, Any]: Prepared results
        """
        # Calculate statistics
        frozen_droplets = len([d for d in integrated_data if d.get('freezing_temperature') is not None])
        total_droplets = len(droplets)
        
        # Temperature statistics
        freezing_temps = [d.get('freezing_temperature') for d in integrated_data if d.get('freezing_temperature') is not None]
        
        temp_stats = {}
        if freezing_temps:
            temp_stats = {
                'mean_freezing_temperature': float(np.mean(freezing_temps)),
                'std_freezing_temperature': float(np.std(freezing_temps)),
                'min_freezing_temperature': float(np.min(freezing_temps)),
                'max_freezing_temperature': float(np.max(freezing_temps))
            }
        
        # Prepare droplet data
        droplet_data = []
        for data in integrated_data:
            droplet_data.append({
                'droplet_id': str(data.get('droplet_id', '')),
                'x_coordinate': float(data.get('x_coordinate', 0)),
                'y_coordinate': float(data.get('y_coordinate', 0)),
                'freezing_frame': data.get('freezing_frame'),
                'freezing_time': data.get('freezing_time'),
                'freezing_temperature': data.get('freezing_temperature'),
                'confidence_score': float(data.get('confidence_score', 0)),
                'notes': data.get('notes', '')
            })
        
        # Performance metrics
        fps = frame_metadata.get('fps', 30)
        processing_fps = len(tracking_results) / processing_time if processing_time > 0 else 0
        
        # Calculate detection accuracy safely
        frames_count = len(frame_metadata.get('frames', []))
        if frames_count > 0 and len(tracking_results) > 0:
            tracking_density = len(tracking_results) / frames_count
            detection_accuracy = min(1.0, total_droplets / max(1, tracking_density))
        else:
            detection_accuracy = 0.0
        
        results = {
            'total_droplets': total_droplets,
            'frozen_droplets': frozen_droplets,
            'processing_time': processing_time,
            'droplet_data': droplet_data,
            'detection_accuracy': detection_accuracy,
            'processing_fps': processing_fps,
            **temp_stats,
            **output_files
        }
        
        return results 