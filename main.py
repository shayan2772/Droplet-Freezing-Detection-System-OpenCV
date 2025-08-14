#!/usr/bin/env python3
"""
Droplet Freezing Detection System
Main entry point for the automated computer vision system that detects and analyzes 
freezing events in water droplet arrays from video recordings.
"""

import argparse
import logging
import sys
from pathlib import Path

from src.utils.config_manager import ConfigManager
from src.utils.logger import setup_logger
from src.video_processing.video_processor import VideoProcessor
from src.droplet_detection.droplet_detector import DropletDetector
from src.freezing_analysis.freezing_analyzer import FreezingAnalyzer
from src.data_integration.data_integrator import DataIntegrator
from src.output_generation.output_generator import OutputGenerator


def main():
    """Main function to run the Droplet Freezing Detection System."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Droplet Freezing Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--video", "-v",
        type=str,
        required=True,
        help="Path to the video file to analyze"
    )
    
    parser.add_argument(
        "--temperature-log", "-t",
        type=str,
        required=True,
        help="Path to the temperature data log CSV file"
    )
    
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="results",
        help="Output directory for results (default: results)"
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config/settings.yaml",
        help="Path to configuration file (default: config/settings.yaml)"
    )
    
    parser.add_argument(
        "--verbose", "-V",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process multiple videos in batch mode"
    )
    
    args = parser.parse_args()
    
    try:
        # Load configuration
        config = ConfigManager(args.config)
        
        # Setup logging
        log_level = logging.DEBUG if args.verbose else logging.INFO
        logger = setup_logger(
            name="droplet_freezing_detection",
            level=log_level,
            config=config
        )
        
        logger.info("Starting Droplet Freezing Detection System")
        logger.info(f"Video file: {args.video}")
        logger.info(f"Temperature log: {args.temperature_log}")
        logger.info(f"Output directory: {args.output_dir}")
        
        # Validate input files
        video_path = Path(args.video)
        temp_log_path = Path(args.temperature_log)
        output_dir = Path(args.output_dir)
        
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        if not temp_log_path.exists():
            raise FileNotFoundError(f"Temperature log file not found: {temp_log_path}")
        
        # Create output directory if it doesn't exist
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process the video
        success = process_video(
            video_path=video_path,
            temp_log_path=temp_log_path,
            output_dir=output_dir,
            config=config,
            logger=logger
        )
        
        if success:
            logger.info("Video processing completed successfully")
            return 0
        else:
            logger.error("Video processing failed")
            return 1
            
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def process_video(video_path, temp_log_path, output_dir, config, logger):
    """
    Process a single video file through the complete analysis pipeline.
    
    Args:
        video_path (Path): Path to the video file
        temp_log_path (Path): Path to the temperature log file
        output_dir (Path): Output directory for results
        config (ConfigManager): Configuration manager
        logger (Logger): Logger instance
    
    Returns:
        bool: True if processing succeeded, False otherwise
    """
    try:
        # Initialize components
        logger.info("Initializing processing components...")
        
        video_processor = VideoProcessor(config, logger)
        droplet_detector = DropletDetector(config, logger)
        freezing_analyzer = FreezingAnalyzer(config, logger)
        data_integrator = DataIntegrator(config, logger)
        output_generator = OutputGenerator(config, logger)
        
        # Step 1: Process video and extract frames
        logger.info("Step 1: Processing video and extracting frames...")
        frames, frame_metadata = video_processor.process_video(video_path)
        
        # Step 2: Detect droplets in the first frame and setup tracking
        logger.info("Step 2: Detecting droplets and setting up tracking...")
        droplets = droplet_detector.detect_droplets(frames[0])
        logger.info(f"Detected {len(droplets)} droplets")
        
        # Step 3: Track droplets throughout the video
        logger.info("Step 3: Tracking droplets throughout video...")
        tracking_results = droplet_detector.track_droplets(frames, droplets)
        
        # Step 4: Analyze freezing events
        logger.info("Step 4: Analyzing freezing events...")
        freezing_events = freezing_analyzer.analyze_freezing_events(
            frames, tracking_results
        )
        logger.info(f"Detected {len(freezing_events)} freezing events")
        
        # Step 5: Integrate with temperature data
        logger.info("Step 5: Integrating with temperature data...")
        temperature_data = data_integrator.load_temperature_data(temp_log_path)
        integrated_data = data_integrator.correlate_temperature_with_events(
            freezing_events, temperature_data, frame_metadata
        )
        
        # Step 6: Generate output
        logger.info("Step 6: Generating output files...")
        output_generator.generate_output(
            integrated_data, 
            tracking_results, 
            output_dir, 
            video_path.stem
        )
        
        logger.info("Processing completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Error during video processing: {e}")
        return False


if __name__ == "__main__":
    sys.exit(main()) 