"""
Pydantic models for the Droplet Freezing Detection API.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class UploadResponse(BaseModel):
    """Response model for file uploads."""
    file_id: str = Field(..., description="Unique identifier for the uploaded file")
    filename: str = Field(..., description="Original filename")
    file_size: int = Field(..., description="File size in bytes")
    file_path: str = Field(..., description="Server file path")
    upload_timestamp: str = Field(..., description="Upload timestamp")


class ProcessingStatus(BaseModel):
    """Model for processing job status."""
    job_id: str = Field(..., description="Job identifier")
    status: str = Field(..., description="Current status (queued, processing, completed, failed)")
    progress: int = Field(..., description="Progress percentage (0-100)")
    message: str = Field(..., description="Current status message")
    start_time: str = Field(..., description="Processing start time")
    end_time: Optional[str] = Field(None, description="Processing end time")
    error: Optional[str] = Field(None, description="Error message if failed")


class DropletData(BaseModel):
    """Model for individual droplet data."""
    droplet_id: str = Field(..., description="Droplet identifier")
    x_coordinate: float = Field(..., description="X coordinate")
    y_coordinate: float = Field(..., description="Y coordinate")
    freezing_frame: Optional[int] = Field(None, description="Frame number when freezing occurred")
    freezing_time: Optional[float] = Field(None, description="Time when freezing occurred")
    freezing_temperature: Optional[float] = Field(None, description="Temperature when freezing occurred")
    confidence_score: float = Field(..., description="Detection confidence score")
    notes: Optional[str] = Field(None, description="Additional notes")


class ProcessingResult(BaseModel):
    """Model for processing results."""
    job_id: str = Field(..., description="Job identifier")
    total_droplets: int = Field(..., description="Total number of droplets detected")
    frozen_droplets: int = Field(..., description="Number of droplets that froze")
    processing_time: float = Field(..., description="Total processing time in seconds")
    
    # Summary statistics
    mean_freezing_temperature: Optional[float] = Field(None, description="Mean freezing temperature")
    std_freezing_temperature: Optional[float] = Field(None, description="Standard deviation of freezing temperature")
    min_freezing_temperature: Optional[float] = Field(None, description="Minimum freezing temperature")
    max_freezing_temperature: Optional[float] = Field(None, description="Maximum freezing temperature")
    
    # File paths
    csv_file: Optional[str] = Field(None, description="Path to CSV results file")
    report_file: Optional[str] = Field(None, description="Path to HTML report file")
    visualization_files: Optional[List[str]] = Field(None, description="Paths to visualization files")
    
    # Detailed data
    droplet_data: List[DropletData] = Field(..., description="Individual droplet data")
    
    # Performance metrics
    detection_accuracy: Optional[float] = Field(None, description="Detection accuracy")
    processing_fps: Optional[float] = Field(None, description="Processing frames per second")


class ProcessingRequest(BaseModel):
    """Model for processing requests."""
    video_file_id: str = Field(..., description="ID of uploaded video file")
    temperature_file_id: str = Field(..., description="ID of uploaded temperature log file")
    config_overrides: Optional[Dict[str, Any]] = Field(None, description="Configuration overrides")


class ErrorResponse(BaseModel):
    """Model for error responses."""
    detail: str = Field(..., description="Error detail message")
    error_code: Optional[str] = Field(None, description="Error code")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class JobSummary(BaseModel):
    """Model for job summary in listings."""
    job_id: str = Field(..., description="Job identifier")
    status: str = Field(..., description="Current status")
    start_time: str = Field(..., description="Start time")
    end_time: Optional[str] = Field(None, description="End time")
    progress: int = Field(..., description="Progress percentage")
    total_droplets: Optional[int] = Field(None, description="Total droplets (if completed)")
    frozen_droplets: Optional[int] = Field(None, description="Frozen droplets (if completed)")


class SystemStatus(BaseModel):
    """Model for system status."""
    status: str = Field(..., description="System status")
    timestamp: str = Field(..., description="Status timestamp")
    active_jobs: int = Field(..., description="Number of active jobs")
    total_jobs: int = Field(..., description="Total number of jobs")
    system_info: Dict[str, Any] = Field(..., description="System information")


class ConfigResponse(BaseModel):
    """Model for configuration responses."""
    video_processing: Dict[str, Any] = Field(..., description="Video processing configuration")
    droplet_detection: Dict[str, Any] = Field(..., description="Droplet detection configuration")
    freezing_analysis: Dict[str, Any] = Field(..., description="Freezing analysis configuration")
    data_integration: Dict[str, Any] = Field(..., description="Data integration configuration")
    output: Dict[str, Any] = Field(..., description="Output configuration")
    performance: Dict[str, Any] = Field(..., description="Performance configuration")
    quality: Dict[str, Any] = Field(..., description="Quality configuration") 