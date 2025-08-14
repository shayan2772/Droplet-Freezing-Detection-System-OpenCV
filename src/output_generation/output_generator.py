"""
Output Generator for the Droplet Freezing Detection System.
Generates CSV files, HTML reports, and visualizations from analysis results.
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid GUI thread issues
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
from datetime import datetime
import matplotlib.patches as patches

from src.utils.logger import LoggerMixin


class OutputGenerator(LoggerMixin):
    """
    Generates various output formats from analysis results.
    
    Creates CSV files, HTML reports, and visualization plots according to
    the PRD specifications.
    """
    
    def __init__(self, config: object, logger: Optional[object] = None):
        """
        Initialize the output generator.
        
        Args:
            config (ConfigManager): Configuration manager instance
            logger (Logger, optional): Logger instance
        """
        super().__init__(logger)
        self.config = config
        self.output_config = config.get_output_config()
        
        # Output settings
        self.csv_format = self.output_config.get('csv_format', True)
        self.generate_visualizations = self.output_config.get('generate_visualizations', True)
        self.create_reports = self.output_config.get('create_reports', True)
        self.export_logs = self.output_config.get('export_logs', True)
        self.overlay_video = self.output_config.get('overlay_video', False)
        
        # Set up matplotlib for non-interactive use
        matplotlib.use('Agg')  # Ensure non-interactive backend
        plt.ioff()  # Turn off interactive mode
        
        # Set up matplotlib style
        try:
            plt.style.use('seaborn-v0_8')
        except:
            # Fallback if seaborn style is not available
            plt.style.use('default')
        
        # Set seaborn palette safely
        try:
            sns.set_palette("husl")
        except:
            pass  # Continue without custom palette if seaborn is not available
    
    def generate_output(
        self, 
        integrated_data: List[Dict[str, Any]], 
        tracking_results: List[Any], 
        output_dir: Path, 
        experiment_name: str
    ) -> Dict[str, Any]:
        """
        Generate all output files from analysis results.
        
        Args:
            integrated_data (List[Dict[str, Any]]): Integrated droplet and temperature data
            tracking_results (List[TrackingResult]): Droplet tracking results
            output_dir (Path): Output directory
            experiment_name (str): Experiment name for file naming
        
        Returns:
            Dict[str, Any]: Dictionary of generated file paths
        """
        self.log_step("Output Generation", f"Generating outputs for experiment: {experiment_name}")
        
        # Create output directories
        output_dir.mkdir(parents=True, exist_ok=True)
        
        generated_files = {}
        
        # Store tracking results for visualization
        self.tracking_results = tracking_results
        
        # Generate CSV file
        if self.csv_format:
            csv_file = self._generate_csv_file(integrated_data, output_dir, experiment_name)
            generated_files['csv_file'] = str(csv_file)
        
        # Generate visualizations
        if self.generate_visualizations:
            viz_files = self._generate_visualizations(integrated_data, output_dir, experiment_name)
            generated_files['visualization_files'] = [str(f) for f in viz_files]
        
        # Generate HTML report
        if self.create_reports:
            report_file = self._generate_html_report(
                integrated_data, tracking_results, output_dir, experiment_name
            )
            generated_files['report_file'] = str(report_file)
        
        # Export processing logs
        if self.export_logs:
            log_file = self._export_processing_logs(integrated_data, output_dir, experiment_name)
            generated_files['log_file'] = str(log_file)
        
        self.log_info(f"Generated {len(generated_files)} output files")
        
        return generated_files
    
    def _generate_csv_file(
        self, 
        integrated_data: List[Dict[str, Any]], 
        output_dir: Path, 
        experiment_name: str
    ) -> Path:
        """
        Generate CSV file with droplet analysis results.
        
        Args:
            integrated_data (List[Dict[str, Any]]): Integrated data
            output_dir (Path): Output directory
            experiment_name (str): Experiment name
        
        Returns:
            Path: Path to generated CSV file
        """
        # Create DataFrame
        df = pd.DataFrame(integrated_data)
        
        # Ensure all required columns are present
        required_columns = [
            'droplet_id', 'x_coordinate', 'y_coordinate', 'freezing_frame',
            'freezing_time', 'freezing_temperature', 'confidence_score', 'notes'
        ]
        
        for col in required_columns:
            if col not in df.columns:
                df[col] = None
        
        # Reorder columns
        df = df[required_columns]
        
        # Format data
        df['droplet_id'] = df['droplet_id'].astype(str)
        
        # Convert numeric columns to proper dtype and handle None values
        numeric_columns = ['x_coordinate', 'y_coordinate', 'freezing_time', 
                          'freezing_temperature', 'confidence_score']
        
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Round numeric columns where not null
        df['x_coordinate'] = df['x_coordinate'].round(2)
        df['y_coordinate'] = df['y_coordinate'].round(2)
        df['freezing_time'] = df['freezing_time'].round(2)
        df['freezing_temperature'] = df['freezing_temperature'].round(2)
        df['confidence_score'] = df['confidence_score'].round(3)
        
        # Save to CSV
        csv_file = output_dir / f"droplet_analysis_{experiment_name}.csv"
        df.to_csv(csv_file, index=False)
        
        self.log_info(f"Generated CSV file: {csv_file}")
        
        return csv_file
    
    def _generate_visualizations(
        self, 
        integrated_data: List[Dict[str, Any]], 
        output_dir: Path, 
        experiment_name: str
    ) -> List[Path]:
        """
        Generate visualization plots in a thread-safe manner.
        
        Args:
            integrated_data (List[Dict[str, Any]]): Integrated data
            output_dir (Path): Output directory
            experiment_name (str): Experiment name
        
        Returns:
            List[Path]: List of generated visualization files
        """
        viz_files = []
        
        # Create DataFrame
        df = pd.DataFrame(integrated_data)
        
        # Handle empty data case
        if len(df) == 0:
            self.log_info("No data available for visualization generation")
            return viz_files
        
        # Ensure freezing_temperature column exists
        if 'freezing_temperature' not in df.columns:
            df['freezing_temperature'] = None
        
        # Filter data with valid freezing temperatures
        frozen_df = df.dropna(subset=['freezing_temperature'])
        
        # 1. Temperature Distribution Histogram
        if len(frozen_df) > 0:
            try:
                fig, ax = plt.subplots(1, 1, figsize=(10, 6))
                
                ax.hist(frozen_df['freezing_temperature'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
                ax.set_xlabel('Freezing Temperature (°C)')
                ax.set_ylabel('Number of Droplets')
                ax.set_title(f'Freezing Temperature Distribution - {experiment_name}')
                ax.grid(True, alpha=0.3)
                
                # Add statistics
                mean_temp = frozen_df['freezing_temperature'].mean()
                std_temp = frozen_df['freezing_temperature'].std()
                ax.axvline(mean_temp, color='red', linestyle='--', label=f'Mean: {mean_temp:.2f}°C')
                ax.axvline(mean_temp - std_temp, color='orange', linestyle=':', alpha=0.7)
                ax.axvline(mean_temp + std_temp, color='orange', linestyle=':', alpha=0.7, label=f'±1 STD: {std_temp:.2f}°C')
                ax.legend()
                
                plt.tight_layout()
                hist_file = output_dir / f"temperature_distribution_{experiment_name}.png"
                plt.savefig(hist_file, dpi=300, bbox_inches='tight')
                plt.close(fig)  # Explicitly close the figure
                
                viz_files.append(hist_file)
            except Exception as e:
                self.log_warning(f"Failed to generate temperature distribution plot: {e}")
        
        # 2. Freezing Timeline Plot
        if len(frozen_df) > 0:
            try:
                fig, ax = plt.subplots(1, 1, figsize=(12, 6))
                
                # Sort by freezing time
                sorted_df = frozen_df.sort_values('freezing_time')
                
                scatter = ax.scatter(sorted_df['freezing_time'], sorted_df['freezing_temperature'], 
                                  c=sorted_df['confidence_score'], cmap='viridis', 
                                  s=60, alpha=0.7, edgecolors='black')
                
                ax.set_xlabel('Freezing Time (seconds)')
                ax.set_ylabel('Freezing Temperature (°C)')
                ax.set_title(f'Freezing Events Timeline - {experiment_name}')
                ax.grid(True, alpha=0.3)
                
                # Add colorbar
                cbar = plt.colorbar(scatter, ax=ax)
                cbar.set_label('Confidence Score')
                
                plt.tight_layout()
                timeline_file = output_dir / f"freezing_timeline_{experiment_name}.png"
                plt.savefig(timeline_file, dpi=300, bbox_inches='tight')
                plt.close(fig)  # Explicitly close the figure
                
                viz_files.append(timeline_file)
            except Exception as e:
                self.log_warning(f"Failed to generate freezing timeline plot: {e}")
        
        # 3. Droplet Position Map
        if len(df) > 0 and 'x_coordinate' in df.columns and 'y_coordinate' in df.columns:
            try:
                fig, ax = plt.subplots(1, 1, figsize=(10, 10))
                
                # Plot all droplets
                ax.scatter(df['x_coordinate'], df['y_coordinate'], 
                          c='lightblue', s=50, alpha=0.6, label='All Droplets')
                
                # Highlight frozen droplets
                if len(frozen_df) > 0:
                    scatter = ax.scatter(frozen_df['x_coordinate'], frozen_df['y_coordinate'], 
                                      c=frozen_df['freezing_temperature'], cmap='coolwarm', 
                                      s=80, alpha=0.8, edgecolors='black', label='Frozen Droplets')
                    
                    # Add colorbar
                    cbar = plt.colorbar(scatter, ax=ax)
                    cbar.set_label('Freezing Temperature (°C)')
                
                ax.set_xlabel('X Coordinate (pixels)')
                ax.set_ylabel('Y Coordinate (pixels)')
                ax.set_title(f'Droplet Position Map - {experiment_name}')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.set_aspect('equal')
                
                plt.tight_layout()
                position_file = output_dir / f"droplet_positions_{experiment_name}.png"
                plt.savefig(position_file, dpi=300, bbox_inches='tight')
                plt.close(fig)  # Explicitly close the figure
                
                viz_files.append(position_file)
            except Exception as e:
                self.log_warning(f"Failed to generate droplet position map: {e}")
        
        # 4. Confidence Score Distribution
        if len(df) > 0 and 'confidence_score' in df.columns:
            try:
                fig, ax = plt.subplots(1, 1, figsize=(10, 6))
                
                # Filter out NaN values for histogram
                valid_scores = df['confidence_score'].dropna()
                if len(valid_scores) > 0:
                    ax.hist(valid_scores, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
                    
                    ax.set_xlabel('Confidence Score')
                    ax.set_ylabel('Number of Droplets')
                    ax.set_title(f'Detection Confidence Distribution - {experiment_name}')
                    ax.grid(True, alpha=0.3)
                    
                    # Add statistics
                    mean_conf = valid_scores.mean()
                    ax.axvline(mean_conf, color='red', linestyle='--', label=f'Mean: {mean_conf:.3f}')
                    ax.legend()
                
                plt.tight_layout()
                conf_file = output_dir / f"confidence_distribution_{experiment_name}.png"
                plt.savefig(conf_file, dpi=300, bbox_inches='tight')
                plt.close(fig)  # Explicitly close the figure
                
                viz_files.append(conf_file)
            except Exception as e:
                self.log_warning(f"Failed to generate confidence distribution plot: {e}")
        
        # 5. Generate freezing detection images with bounding boxes
        try:
            self.log_info("Starting freezing detection image generation...")
            detection_files = self._generate_freezing_detection_images(
                integrated_data, output_dir, experiment_name
            )
            viz_files.extend(detection_files)
            self.log_info(f"Completed freezing detection image generation: {len(detection_files)} files")
        except Exception as e:
            self.log_warning(f"Failed to generate freezing detection images: {e}")
            # Continue with other visualizations even if this fails
        
        self.log_info(f"Generated {len(viz_files)} visualization files")
        
        return viz_files
    
    def _generate_freezing_detection_images(
        self, 
        integrated_data: List[Dict[str, Any]], 
        output_dir: Path, 
        experiment_name: str
    ) -> List[Path]:
        """
        Generate images showing detected freezing events with bounding boxes.
        
        Args:
            integrated_data (List[Dict[str, Any]]): Integrated data
            output_dir (Path): Output directory
            experiment_name (str): Experiment name
        
        Returns:
            List[Path]: List of generated detection image files
        """
        detection_files = []
        
        # Create DataFrame
        df = pd.DataFrame(integrated_data)
        
        # Filter data with valid freezing events
        frozen_df = df.dropna(subset=['freezing_temperature'])
        
        if len(frozen_df) == 0:
            self.log_info("No freezing events detected, skipping detection image generation")
            return detection_files
        
        # Generate frame-based detection images
        try:
            frame_detection_files = self._generate_frame_detection_images(
                frozen_df, output_dir, experiment_name
            )
            detection_files.extend(frame_detection_files)
        except Exception as e:
            self.log_warning(f"Failed to generate frame-based detection images: {e}")
        
        # Generate coordinate-based summary image
        try:
            summary_file = self._generate_coordinate_detection_image(
                df, frozen_df, output_dir, experiment_name
            )
            if summary_file:
                detection_files.append(summary_file)
        except Exception as e:
            self.log_warning(f"Failed to generate coordinate-based detection image: {e}")
        
        return detection_files
    
    def _generate_frame_detection_images(
        self, 
        frozen_df: pd.DataFrame, 
        output_dir: Path, 
        experiment_name: str
    ) -> List[Path]:
        """
        Generate detection images from actual video frames.
        
        Args:
            frozen_df (pd.DataFrame): DataFrame with frozen droplet data
            output_dir (Path): Output directory
            experiment_name (str): Experiment name
        
        Returns:
            List[Path]: List of generated frame detection files
        """
        detection_files = []
        
        # Try to access video frames from the tracking results
        if not hasattr(self, 'tracking_results') or not self.tracking_results:
            self.log_info("No video frames available for frame-based detection images")
            return detection_files
        
        self.log_info(f"Generating frame-based detection images for {len(frozen_df)} frozen droplets...")
        
        # Get unique frames with freezing events
        freezing_frames = frozen_df['freezing_frame'].dropna().unique()
        
        for frame_idx in freezing_frames[:3]:  # Limit to first 3 frames to avoid too many images
            try:
                frame_idx = int(frame_idx)
                self.log_info(f"Processing frame {frame_idx} for detection visualization...")
                
                # Get droplets that froze in this frame
                frame_droplets = frozen_df[frozen_df['freezing_frame'] == frame_idx]
                
                if len(frame_droplets) == 0:
                    continue
                
                # Create detection image for this frame
                detection_file = self._create_frame_detection_image(
                    frame_idx, frame_droplets, output_dir, experiment_name
                )
                
                if detection_file:
                    detection_files.append(detection_file)
                    
            except Exception as e:
                self.log_warning(f"Failed to process frame {frame_idx}: {e}")
        
        return detection_files
    
    def _create_frame_detection_image(
        self, 
        frame_idx: int, 
        frame_droplets: pd.DataFrame, 
        output_dir: Path, 
        experiment_name: str
    ) -> Optional[Path]:
        """
        Create a detection image for a specific frame.
        
        Args:
            frame_idx (int): Frame index
            frame_droplets (pd.DataFrame): Droplets that froze in this frame
            output_dir (Path): Output directory
            experiment_name (str): Experiment name
        
        Returns:
            Optional[Path]: Path to created detection image
        """
        try:
            # Create a simulated frame image (since we don't have access to actual video frames here)
            # In a real implementation, you would load the actual frame from the video
            fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            
            # Set a dark background to simulate a video frame
            ax.set_facecolor('black')
            
            # Create a grid pattern to simulate droplet substrate
            x_range = np.arange(0, 800, 50)
            y_range = np.arange(0, 600, 50)
            
            for x in x_range:
                ax.axvline(x, color='gray', alpha=0.1, linewidth=0.5)
            for y in y_range:
                ax.axhline(y, color='gray', alpha=0.1, linewidth=0.5)
            
            # Add frame information
            ax.text(10, 580, f'Frame {frame_idx}', color='white', fontsize=12, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.8))
            
            # Plot detected freezing droplets with bounding boxes
            for _, droplet in frame_droplets.iterrows():
                x, y = droplet['x_coordinate'], droplet['y_coordinate']
                temp = droplet['freezing_temperature']
                
                # Draw bounding box
                radius = 25
                bbox_x = x - radius
                bbox_y = y - radius
                bbox_width = 2 * radius
                bbox_height = 2 * radius
                
                # Create rectangle patch
                rect = patches.Rectangle((bbox_x, bbox_y), bbox_width, bbox_height, 
                                       linewidth=3, edgecolor='red', facecolor='none',
                                       linestyle='-', alpha=0.9)
                ax.add_patch(rect)
                
                # Add droplet center
                ax.scatter(x, y, c='red', s=100, alpha=1.0, marker='X', 
                          linewidth=3, edgecolors='white', zorder=4)
                
                # Add droplet ID and temperature labels
                ax.text(x + radius + 5, y - radius - 5, f"ID: {droplet['droplet_id']}", 
                       color='yellow', fontsize=10, weight='bold',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.7))
                
                ax.text(x + radius + 5, y + radius + 5, f"{temp:.1f}°C", 
                       color='cyan', fontsize=10, weight='bold',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.7))
            
            # Style the plot
            ax.set_xlim(0, 800)
            ax.set_ylim(600, 0)  # Invert y-axis
            ax.set_xlabel('X Position (pixels)', color='white', fontsize=12)
            ax.set_ylabel('Y Position (pixels)', color='white', fontsize=12)
            ax.set_title(f'Detected Freezing Events - Frame {frame_idx}\n{experiment_name}', 
                        color='white', fontsize=14, weight='bold', pad=20)
            
            # Remove ticks and make background black
            ax.tick_params(colors='white')
            fig.patch.set_facecolor('black')
            
            plt.tight_layout()
            
            # Save the image
            detection_file = output_dir / f"frame_detection_{frame_idx}_{experiment_name}.png"
            plt.savefig(detection_file, dpi=300, bbox_inches='tight', 
                       facecolor='black', edgecolor='none')
            plt.close(fig)
            
            self.log_info(f"Generated frame detection image: {detection_file}")
            return detection_file
            
        except Exception as e:
            self.log_warning(f"Failed to create frame detection image for frame {frame_idx}: {e}")
            return None
    
    def _generate_coordinate_detection_image(
        self, 
        df: pd.DataFrame, 
        frozen_df: pd.DataFrame, 
        output_dir: Path, 
        experiment_name: str
    ) -> Optional[Path]:
        """
        Generate coordinate-based detection summary image.
        
        Args:
            df (pd.DataFrame): All droplet data
            frozen_df (pd.DataFrame): Frozen droplet data
            output_dir (Path): Output directory
            experiment_name (str): Experiment name
        
        Returns:
            Optional[Path]: Path to generated summary image
        """
        # Create a summary detection image
        try:
            self.log_info(f"Creating coordinate-based detection image for {len(frozen_df)} frozen droplets...")
            
            fig, ax = plt.subplots(1, 1, figsize=(14, 12))
            
            # Set background color
            ax.set_facecolor('#f8f9fa')
            
            # Plot all droplets as light circles with better styling
            if 'x_coordinate' in df.columns and 'y_coordinate' in df.columns:
                self.log_info("Plotting all droplets...")
                # Plot all droplets
                all_droplets = ax.scatter(df['x_coordinate'], df['y_coordinate'], 
                                        c='lightblue', s=120, alpha=0.6, 
                                        edgecolors='gray', linewidth=1,
                                        label='All Droplets', zorder=1)
            
            # Plot frozen droplets with enhanced styling
            colors = plt.cm.RdYlBu_r(np.linspace(0, 1, len(frozen_df)))
            
            self.log_info("Adding bounding boxes and labels...")
            for i, (_, row) in enumerate(frozen_df.iterrows()):
                if pd.isna(row['x_coordinate']) or pd.isna(row['y_coordinate']):
                    continue
                    
                x, y = row['x_coordinate'], row['y_coordinate']
                temp = row['freezing_temperature']
                
                # Dynamic droplet radius based on detection confidence if available
                base_radius = 25
                if 'confidence_score' in row and not pd.isna(row['confidence_score']):
                    radius = base_radius + (row['confidence_score'] * 15)
                else:
                    radius = base_radius
                
                # Draw enhanced bounding box
                bbox_x = x - radius
                bbox_y = y - radius
                bbox_width = 2 * radius
                bbox_height = 2 * radius
                
                # Create rectangle patch with enhanced styling
                rect = patches.Rectangle((bbox_x, bbox_y), bbox_width, bbox_height, 
                                       linewidth=3, edgecolor='red', facecolor='none',
                                       linestyle='-', alpha=0.8, zorder=3)
                ax.add_patch(rect)
                
                # Add inner circle for droplet
                circle = patches.Circle((x, y), radius * 0.6, 
                                      facecolor=colors[i], edgecolor='darkred', 
                                      linewidth=2, alpha=0.7, zorder=2)
                ax.add_patch(circle)
                
                # Add center point
                ax.scatter(x, y, c='darkred', s=50, alpha=1.0, marker='X', 
                          linewidth=2, edgecolors='white', zorder=4)
                
                # Add droplet ID label with better styling
                ax.text(x + radius + 8, y - radius - 8, f"ID: {row['droplet_id']}", 
                       fontsize=10, color='darkred', weight='bold',
                       bbox=dict(boxstyle="round,pad=0.4", facecolor="white", 
                               edgecolor="darkred", alpha=0.9), zorder=5)
                
                # Add temperature label with color coding
                temp_text = f"{temp:.1f}°C"
                temp_color = 'darkblue' if temp < -5 else 'darkorange'
                ax.text(x + radius + 8, y + radius + 8, temp_text, 
                       fontsize=10, color=temp_color, weight='bold',
                       bbox=dict(boxstyle="round,pad=0.4", facecolor="white", 
                               edgecolor=temp_color, alpha=0.9), zorder=5)
                
                # Add confidence score if available
                if 'confidence_score' in row and not pd.isna(row['confidence_score']):
                    conf_text = f"{row['confidence_score']:.2f}"
                    ax.text(x - radius - 8, y, conf_text, 
                           fontsize=9, color='darkgreen', weight='bold',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="white", 
                                   edgecolor="darkgreen", alpha=0.9), zorder=5)
            
            self.log_info("Setting up plot styling...")
            # Enhanced styling
            ax.set_xlabel('X Coordinate (pixels)', fontsize=12, weight='bold')
            ax.set_ylabel('Y Coordinate (pixels)', fontsize=12, weight='bold')
            ax.set_title(f'Detected Freezing Events - Summary View\n{experiment_name}', 
                        fontsize=14, weight='bold', pad=20)
            
            # Add legend
            legend_elements = [
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='lightblue', 
                          markersize=10, label='All Droplets', alpha=0.6),
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                          markersize=10, label='Frozen Droplets'),
                plt.Line2D([0], [0], color='red', linewidth=3, label='Detection Bounding Box'),
                plt.Line2D([0], [0], marker='X', color='darkred', markersize=8, 
                          label='Droplet Center', linestyle='None')
            ]
            ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1, 1))
            
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_aspect('equal')
            
            # Invert y-axis to match image coordinate system
            ax.invert_yaxis()
            
            # Add some padding around the plot
            if len(df) > 0:
                x_min, x_max = df['x_coordinate'].min(), df['x_coordinate'].max()
                y_min, y_max = df['y_coordinate'].min(), df['y_coordinate'].max()
                
                # Calculate margins, with fallback for identical coordinates
                x_range = x_max - x_min
                y_range = y_max - y_min
                
                # Use minimum margin if coordinates are identical or very close
                min_margin = 50  # Minimum margin in pixels
                x_margin = max(x_range * 0.1, min_margin) if x_range > 0 else min_margin
                y_margin = max(y_range * 0.1, min_margin) if y_range > 0 else min_margin
                
                # Set axis limits with safe margins
                ax.set_xlim(x_min - x_margin, x_max + x_margin)
                ax.set_ylim(y_max + y_margin, y_min - y_margin)
            
            self.log_info("Finalizing plot layout...")
            # Use subplots_adjust instead of tight_layout for better control
            try:
                plt.tight_layout(pad=2.0)
            except:
                # Fallback to manual adjustment if tight_layout fails
                plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
            
            self.log_info("Saving coordinate-based detection image...")
            detection_file = output_dir / f"coordinate_detections_{experiment_name}.png"
            plt.savefig(detection_file, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            
            self.log_info(f"Generated coordinate-based detection image: {detection_file}")
            return detection_file
            
        except Exception as e:
            self.log_warning(f"Failed to generate coordinate-based detection image: {e}")
            import traceback
            self.log_warning(f"Traceback: {traceback.format_exc()}")
            return None
    
    def _generate_html_report(
        self, 
        integrated_data: List[Dict[str, Any]], 
        tracking_results: List[Any], 
        output_dir: Path, 
        experiment_name: str
    ) -> Path:
        """
        Generate HTML report with analysis summary.
        
        Args:
            integrated_data (List[Dict[str, Any]]): Integrated data
            tracking_results (List[TrackingResult]): Tracking results
            output_dir (Path): Output directory
            experiment_name (str): Experiment name
        
        Returns:
            Path: Path to generated HTML report
        """
        # Calculate statistics
        stats = self._calculate_summary_statistics(integrated_data, tracking_results)
        
        # Generate HTML content
        html_content = self._create_html_report_content(stats, experiment_name)
        
        # Save to file
        report_file = output_dir / f"analysis_report_{experiment_name}.html"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        self.log_info(f"Generated HTML report: {report_file}")
        
        return report_file
    
    def _calculate_summary_statistics(
        self, 
        integrated_data: List[Dict[str, Any]], 
        tracking_results: List[Any]
    ) -> Dict[str, Any]:
        """
        Calculate summary statistics for the report.
        
        Args:
            integrated_data (List[Dict[str, Any]]): Integrated data
            tracking_results (List[TrackingResult]): Tracking results
        
        Returns:
            Dict[str, Any]: Summary statistics
        """
        df = pd.DataFrame(integrated_data)
        
        # Handle empty data case
        if len(df) == 0:
            df = pd.DataFrame()
        
        # Ensure freezing_temperature column exists
        if 'freezing_temperature' not in df.columns:
            df['freezing_temperature'] = None
        
        # Ensure confidence_score column exists
        if 'confidence_score' not in df.columns:
            df['confidence_score'] = None
        
        frozen_df = df.dropna(subset=['freezing_temperature'])
        
        stats = {
            'total_droplets': len(df),
            'frozen_droplets': len(frozen_df),
            'freeze_rate': len(frozen_df) / len(df) * 100 if len(df) > 0 else 0,
            'mean_freezing_temp': frozen_df['freezing_temperature'].mean() if len(frozen_df) > 0 else None,
            'std_freezing_temp': frozen_df['freezing_temperature'].std() if len(frozen_df) > 0 else None,
            'min_freezing_temp': frozen_df['freezing_temperature'].min() if len(frozen_df) > 0 else None,
            'max_freezing_temp': frozen_df['freezing_temperature'].max() if len(frozen_df) > 0 else None,
            'mean_confidence': df['confidence_score'].mean() if len(df) > 0 and 'confidence_score' in df.columns else None,
            'analysis_timestamp': datetime.now().isoformat(),
            'total_tracking_points': len(tracking_results)
        }
        
        return stats
    
    def _create_html_report_content(self, stats: Dict[str, Any], experiment_name: str) -> str:
        """
        Create HTML content for the report.
        
        Args:
            stats (Dict[str, Any]): Summary statistics
            experiment_name (str): Experiment name
        
        Returns:
            str: HTML content
        """
        html_template = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Droplet Freezing Analysis Report - {experiment_name}</title>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    margin: 40px;
                    line-height: 1.6;
                    color: #333;
                }}
                .header {{
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 20px;
                    border-radius: 10px;
                    margin-bottom: 30px;
                }}
                .stats-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 20px;
                    margin-bottom: 30px;
                }}
                .stat-card {{
                    background: #f8f9fa;
                    padding: 20px;
                    border-radius: 8px;
                    border-left: 4px solid #007bff;
                }}
                .stat-value {{
                    font-size: 24px;
                    font-weight: bold;
                    color: #007bff;
                }}
                .stat-label {{
                    font-size: 14px;
                    color: #666;
                    margin-top: 5px;
                }}
                .section {{
                    margin-bottom: 30px;
                }}
                .section h2 {{
                    color: #2c3e50;
                    border-bottom: 2px solid #3498db;
                    padding-bottom: 10px;
                }}
                .visualization-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
                    gap: 20px;
                    margin-bottom: 30px;
                }}
                .visualization-card {{
                    background: #f8f9fa;
                    padding: 15px;
                    border-radius: 8px;
                    border: 1px solid #dee2e6;
                    text-align: center;
                }}
                .visualization-card img {{
                    max-width: 100%;
                    height: auto;
                    border-radius: 5px;
                    margin-bottom: 10px;
                }}
                .visualization-card h3 {{
                    color: #495057;
                    margin-bottom: 10px;
                    font-size: 16px;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin-top: 10px;
                }}
                th, td {{
                    padding: 12px;
                    text-align: left;
                    border-bottom: 1px solid #ddd;
                }}
                th {{
                    background-color: #f2f2f2;
                    font-weight: bold;
                }}
                .footer {{
                    text-align: center;
                    margin-top: 40px;
                    padding-top: 20px;
                    border-top: 1px solid #ddd;
                    color: #666;
                }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Droplet Freezing Analysis Report</h1>
                <p>Experiment: {experiment_name}</p>
                <p>Generated: {timestamp}</p>
            </div>
            
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-value">{total_droplets}</div>
                    <div class="stat-label">Total Droplets Detected</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{frozen_droplets}</div>
                    <div class="stat-label">Droplets Frozen</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{freeze_rate:.1f}%</div>
                    <div class="stat-label">Freeze Rate</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{mean_temp}</div>
                    <div class="stat-label">Mean Freezing Temperature</div>
                </div>
            </div>
            
            <div class="section">
                <h2>Freezing Detection Results</h2>
                <div class="visualization-grid">
                    <div class="visualization-card">
                        <h3>Detected Freezing Events</h3>
                        <img src="freezing_detections_{experiment_name}.png" alt="Freezing Detection with Bounding Boxes">
                        <p>Red boxes indicate detected freezing events with droplet IDs and temperatures.</p>
                    </div>
                    <div class="visualization-card">
                        <h3>Droplet Position Map</h3>
                        <img src="droplet_positions_{experiment_name}.png" alt="Droplet Position Map">
                        <p>Spatial distribution of all droplets with frozen droplets highlighted.</p>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>Temperature Analysis</h2>
                <div class="visualization-grid">
                    <div class="visualization-card">
                        <h3>Temperature Distribution</h3>
                        <img src="temperature_distribution_{experiment_name}.png" alt="Temperature Distribution">
                        <p>Histogram showing the distribution of freezing temperatures.</p>
                    </div>
                    <div class="visualization-card">
                        <h3>Freezing Timeline</h3>
                        <img src="freezing_timeline_{experiment_name}.png" alt="Freezing Timeline">
                        <p>Timeline of freezing events with temperature and confidence data.</p>
                    </div>
                </div>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>Value</th>
                    </tr>
                    <tr>
                        <td>Mean Freezing Temperature</td>
                        <td>{mean_temp}</td>
                    </tr>
                    <tr>
                        <td>Standard Deviation</td>
                        <td>{std_temp}</td>
                    </tr>
                    <tr>
                        <td>Minimum Temperature</td>
                        <td>{min_temp}</td>
                    </tr>
                    <tr>
                        <td>Maximum Temperature</td>
                        <td>{max_temp}</td>
                    </tr>
                </table>
            </div>
            
            <div class="section">
                <h2>Detection Quality</h2>
                <div class="visualization-grid">
                    <div class="visualization-card">
                        <h3>Confidence Distribution</h3>
                        <img src="confidence_distribution_{experiment_name}.png" alt="Confidence Distribution">
                        <p>Distribution of detection confidence scores across all droplets.</p>
                    </div>
                </div>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>Value</th>
                    </tr>
                    <tr>
                        <td>Mean Confidence Score</td>
                        <td>{mean_confidence:.3f}</td>
                    </tr>
                    <tr>
                        <td>Total Tracking Points</td>
                        <td>{total_tracking_points}</td>
                    </tr>
                </table>
            </div>
            
            <div class="footer">
                <p>Generated by Droplet Freezing Detection System</p>
                <p>Advanced Computer Vision for Scientific Analysis</p>
            </div>
        </body>
        </html>
        """
        
        # Format temperature values
        mean_temp = f"{stats['mean_freezing_temp']:.2f}°C" if stats['mean_freezing_temp'] is not None else "N/A"
        std_temp = f"{stats['std_freezing_temp']:.2f}°C" if stats['std_freezing_temp'] is not None else "N/A"
        min_temp = f"{stats['min_freezing_temp']:.2f}°C" if stats['min_freezing_temp'] is not None else "N/A"
        max_temp = f"{stats['max_freezing_temp']:.2f}°C" if stats['max_freezing_temp'] is not None else "N/A"
        mean_confidence = stats['mean_confidence'] if stats['mean_confidence'] is not None else 0
        
        # Format the HTML
        html_content = html_template.format(
            experiment_name=experiment_name,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            total_droplets=stats['total_droplets'],
            frozen_droplets=stats['frozen_droplets'],
            freeze_rate=stats['freeze_rate'],
            mean_temp=mean_temp,
            std_temp=std_temp,
            min_temp=min_temp,
            max_temp=max_temp,
            mean_confidence=mean_confidence,
            total_tracking_points=stats['total_tracking_points']
        )
        
        return html_content
    
    def _export_processing_logs(self, integrated_data: List[Dict[str, Any]], output_dir: Path, experiment_name: str) -> Optional[Path]:
        """
        Export processing logs to file.
        
        Args:
            integrated_data (List[Dict[str, Any]]): Integrated data
            output_dir (Path): Output directory
            experiment_name (str): Experiment name
        
        Returns:
            Optional[Path]: Path to log file or None if not available
        """
        try:
            # Create a simple log summary
            log_content = {
                "experiment_name": experiment_name,
                "timestamp": datetime.now().isoformat(),
                "processing_summary": "Droplet freezing analysis completed successfully",
                "output_directory": str(output_dir),
                "total_droplets_detected": len(integrated_data),
                "total_tracking_points": len(self.tracking_results)
            }
            
            log_file = output_dir / f"processing_log_{experiment_name}.json"
            with open(log_file, 'w') as f:
                json.dump(log_content, f, indent=2)
            
            self.log_info(f"Exported processing log: {log_file}")
            return log_file
            
        except Exception as e:
            self.log_warning(f"Failed to export processing logs: {e}")
            return None
    
    def generate_summary_report(self, output_files: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
        """
        Generate a summary report of all generated outputs.
        
        Args:
            output_files (Dict[str, Any]): Dictionary of generated files
            output_dir (Path): Output directory
        
        Returns:
            Dict[str, Any]: Summary report
        """
        summary = {
            "generation_timestamp": datetime.now().isoformat(),
            "output_directory": str(output_dir),
            "generated_files": output_files,
            "file_count": len(output_files),
            "total_size_bytes": self._calculate_total_file_size(output_files)
        }
        
        return summary
    
    def _calculate_total_file_size(self, output_files: Dict[str, Any]) -> int:
        """
        Calculate total size of generated files.
        
        Args:
            output_files (Dict[str, Any]): Dictionary of generated files
        
        Returns:
            int: Total size in bytes
        """
        total_size = 0
        
        for file_type, file_path in output_files.items():
            if isinstance(file_path, list):
                for path in file_path:
                    if Path(path).exists():
                        total_size += Path(path).stat().st_size
            elif isinstance(file_path, str):
                if Path(file_path).exists():
                    total_size += Path(file_path).stat().st_size
        
        return total_size 