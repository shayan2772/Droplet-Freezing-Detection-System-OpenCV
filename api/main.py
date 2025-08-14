"""
FastAPI backend for the Droplet Freezing Detection System.
Provides endpoints for video upload, processing, and results retrieval.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Depends
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from starlette.requests import Request
import asyncio
import aiofiles
import json
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

from src.utils.config_manager import ConfigManager
from src.utils.logger import setup_logger
from api.processing import VideoProcessingManager
from api.models import ProcessingStatus, ProcessingResult, UploadResponse, ProcessingRequest

# Initialize FastAPI app
app = FastAPI(
    title="Droplet Freezing Detection System",
    description="Automated computer vision system for detecting freezing events in water droplet arrays",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="web/static"), name="static")

# Templates
templates = Jinja2Templates(directory="web/templates")

# Initialize configuration and logging
config = ConfigManager()
logger = setup_logger("droplet_detection_api", config=config)

# Initialize processing manager
processing_manager = VideoProcessingManager(config, logger)

# Create upload directories
UPLOAD_DIR = Path("uploads")
VIDEO_DIR = UPLOAD_DIR / "videos"
TEMP_LOG_DIR = UPLOAD_DIR / "temperature_logs"
RESULTS_DIR = Path("results")

for directory in [VIDEO_DIR, TEMP_LOG_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# In-memory storage for processing jobs (in production, use Redis or database)
processing_jobs: Dict[str, Dict[str, Any]] = {}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the main application page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.post("/api/upload/video", response_model=UploadResponse)
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a video file for processing.
    
    Args:
        file: Video file (MP4, AVI, MOV)
    
    Returns:
        UploadResponse with file ID and metadata
    """
    try:
        # Validate file type
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")
        
        file_extension = Path(file.filename).suffix.lower()
        allowed_extensions = ['.mp4', '.avi', '.mov']
        
        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type. Allowed: {', '.join(allowed_extensions)}"
            )
        
        # Generate unique file ID
        file_id = str(uuid.uuid4())
        file_path = VIDEO_DIR / f"{file_id}{file_extension}"
        
        # Save file
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            await f.write(content)
        
        # Get file metadata
        file_size = len(content)
        
        logger.info(f"Video uploaded: {file.filename} -> {file_path} ({file_size} bytes)")
        
        return UploadResponse(
            file_id=file_id,
            filename=file.filename,
            file_size=file_size,
            file_path=str(file_path),
            upload_timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Video upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.post("/api/upload/temperature", response_model=UploadResponse)
async def upload_temperature_log(file: UploadFile = File(...)):
    """
    Upload a temperature log CSV file.
    
    Args:
        file: Temperature log CSV file
    
    Returns:
        UploadResponse with file ID and metadata
    """
    try:
        # Validate file type
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")
        
        file_extension = Path(file.filename).suffix.lower()
        if file_extension != '.csv':
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Only CSV files are allowed for temperature logs."
            )
        
        # Generate unique file ID
        file_id = str(uuid.uuid4())
        file_path = TEMP_LOG_DIR / f"{file_id}.csv"
        
        # Save file
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            await f.write(content)
        
        # Get file metadata
        file_size = len(content)
        
        logger.info(f"Temperature log uploaded: {file.filename} -> {file_path} ({file_size} bytes)")
        
        return UploadResponse(
            file_id=file_id,
            filename=file.filename,
            file_size=file_size,
            file_path=str(file_path),
            upload_timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Temperature log upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.post("/api/process", response_model=Dict[str, str])
async def start_processing(
    request: ProcessingRequest,
    background_tasks: BackgroundTasks
):
    """
    Start processing a video with temperature data.
    
    Args:
        request: ProcessingRequest with video_file_id and temperature_file_id
        background_tasks: FastAPI background tasks
    
    Returns:
        Dict with job ID for tracking processing
    """
    try:
        # Validate file IDs
        video_files = list(VIDEO_DIR.glob(f"{request.video_file_id}.*"))
        temp_log_files = list(TEMP_LOG_DIR.glob(f"{request.temperature_file_id}.*"))
        
        if not video_files:
            raise HTTPException(status_code=404, detail="Video file not found")
        
        if not temp_log_files:
            raise HTTPException(status_code=404, detail="Temperature log file not found")
        
        video_path = video_files[0]
        temp_log_path = temp_log_files[0]
        
        # Generate job ID
        job_id = str(uuid.uuid4())
        
        # Initialize job status
        processing_jobs[job_id] = {
            "status": "queued",
            "video_file_id": request.video_file_id,
            "temperature_file_id": request.temperature_file_id,
            "video_path": str(video_path),
            "temp_log_path": str(temp_log_path),
            "start_time": datetime.now().isoformat(),
            "progress": 0,
            "message": "Processing queued",
            "results": None,
            "error": None
        }
        
        # Start background processing
        background_tasks.add_task(
            process_video_background,
            job_id,
            video_path,
            temp_log_path
        )
        
        logger.info(f"Processing started: Job {job_id}")
        
        return {"job_id": job_id, "status": "queued"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to start processing: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to start processing: {str(e)}")


@app.get("/api/status/{job_id}", response_model=ProcessingStatus)
async def get_processing_status(job_id: str):
    """
    Get the status of a processing job.
    
    Args:
        job_id: Job ID from start_processing
    
    Returns:
        ProcessingStatus with current job status
    """
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = processing_jobs[job_id]
    
    return ProcessingStatus(
        job_id=job_id,
        status=job["status"],
        progress=job["progress"],
        message=job["message"],
        start_time=job["start_time"],
        end_time=job.get("end_time"),
        error=job.get("error")
    )


@app.get("/api/results/{job_id}", response_model=ProcessingResult)
async def get_processing_results(job_id: str):
    """
    Get the results of a completed processing job.
    
    Args:
        job_id: Job ID from start_processing
    
    Returns:
        ProcessingResult with analysis results
    """
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = processing_jobs[job_id]
    
    if job["status"] != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Job not completed. Current status: {job['status']}"
        )
    
    if not job["results"]:
        raise HTTPException(status_code=500, detail="Results not available")
    
    # Add job_id to results data
    results_data = job["results"].copy()
    results_data["job_id"] = job_id
    
    return ProcessingResult(**results_data)


@app.get("/api/download/{job_id}/{file_type}")
async def download_file(job_id: str, file_type: str):
    """
    Download result files (CSV, visualizations, reports).
    
    Args:
        job_id: Job ID from start_processing
        file_type: Type of file to download (csv, report, visualization)
    
    Returns:
        FileResponse with the requested file
    """
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = processing_jobs[job_id]
    
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail="Job not completed")
    
    results = job.get("results", {})
    
    if file_type == "csv" and "csv_file" in results:
        file_path = Path(results["csv_file"])
        if file_path.exists():
            return FileResponse(
                path=str(file_path),
                filename=file_path.name,
                media_type="text/csv"
            )
    
    elif file_type == "report" and "report_file" in results:
        file_path = Path(results["report_file"])
        if file_path.exists():
            return FileResponse(
                path=str(file_path),
                filename=file_path.name,
                media_type="text/html"
            )
    
    elif file_type == "visualization" and "visualization_files" in results:
        # Return the first visualization file
        vis_files = results["visualization_files"]
        if vis_files:
            file_path = Path(vis_files[0])
            if file_path.exists():
                return FileResponse(
                    path=str(file_path),
                    filename=file_path.name,
                    media_type="image/png"
                )
    
    raise HTTPException(status_code=404, detail="File not found")


@app.get("/api/images/{job_id}")
async def get_image_list(job_id: str):
    """
    Get a list of all generated images for a job.
    
    Args:
        job_id: Job ID from start_processing
    
    Returns:
        Dict with list of image files and their metadata
    """
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = processing_jobs[job_id]
    
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail="Job not completed")
    
    results = job.get("results", {})
    
    if "visualization_files" not in results:
        return {"images": []}
    
    images = []
    for file_path in results["visualization_files"]:
        path = Path(file_path)
        if path.exists():
            # Determine image type from filename
            filename = path.name
            image_type = "unknown"
            description = "Visualization"
            
            if "freezing_detections" in filename:
                image_type = "freezing_detection"
                description = "Freezing Detection with Bounding Boxes"
            elif "coordinate_detections" in filename:
                image_type = "coordinate_detection"
                description = "Coordinate-based Detection Summary"
            elif "frame_detection" in filename:
                image_type = "frame_detection"
                description = f"Frame Detection - {filename.split('_')[2]}"
            elif "temperature_distribution" in filename:
                image_type = "temperature_distribution"
                description = "Temperature Distribution"
            elif "freezing_timeline" in filename:
                image_type = "freezing_timeline"
                description = "Freezing Events Timeline"
            elif "droplet_positions" in filename:
                image_type = "droplet_positions"
                description = "Droplet Position Map"
            elif "confidence_distribution" in filename:
                image_type = "confidence_distribution"
                description = "Detection Confidence Distribution"
            
            images.append({
                "filename": filename,
                "type": image_type,
                "description": description,
                "url": f"/api/image/{job_id}/{filename}"
            })
    
    return {"images": images}


@app.get("/api/image/{job_id}/{filename}")
async def get_image(job_id: str, filename: str):
    """
    Get a specific image file.
    
    Args:
        job_id: Job ID from start_processing
        filename: Name of the image file
    
    Returns:
        FileResponse with the requested image
    """
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = processing_jobs[job_id]
    
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail="Job not completed")
    
    results = job.get("results", {})
    
    if "visualization_files" not in results:
        raise HTTPException(status_code=404, detail="No visualization files found")
    
    # Find the requested file
    for file_path in results["visualization_files"]:
        path = Path(file_path)
        if path.name == filename and path.exists():
            return FileResponse(
                path=str(path),
                filename=filename,
                media_type="image/png"
            )
    
    raise HTTPException(status_code=404, detail="Image not found")


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """
    Delete a processing job and its associated files.
    
    Args:
        job_id: Job ID to delete
    
    Returns:
        Success message
    """
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = processing_jobs[job_id]
    
    # Clean up result files
    if job.get("results"):
        results = job["results"]
        for key in ["csv_file", "report_file"]:
            if key in results:
                file_path = Path(results[key])
                if file_path.exists():
                    file_path.unlink()
        
        if "visualization_files" in results:
            for vis_file in results["visualization_files"]:
                file_path = Path(vis_file)
                if file_path.exists():
                    file_path.unlink()
    
    # Remove job from memory
    del processing_jobs[job_id]
    
    logger.info(f"Job {job_id} deleted")
    
    return {"message": "Job deleted successfully"}


@app.get("/api/jobs")
async def list_jobs():
    """
    List all processing jobs.
    
    Returns:
        List of job summaries
    """
    jobs = []
    for job_id, job in processing_jobs.items():
        jobs.append({
            "job_id": job_id,
            "status": job["status"],
            "start_time": job["start_time"],
            "end_time": job.get("end_time"),
            "progress": job["progress"]
        })
    
    return {"jobs": jobs}


async def process_video_background(job_id: str, video_path: Path, temp_log_path: Path):
    """
    Background task for processing video.
    
    Args:
        job_id: Job ID for tracking
        video_path: Path to video file
        temp_log_path: Path to temperature log file
    """
    try:
        # Update job status
        processing_jobs[job_id]["status"] = "processing"
        processing_jobs[job_id]["message"] = "Processing started"
        processing_jobs[job_id]["progress"] = 0
        
        # Create output directory for this job
        output_dir = RESULTS_DIR / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process video using the processing manager
        results = await processing_manager.process_video_async(
            video_path=video_path,
            temp_log_path=temp_log_path,
            output_dir=output_dir,
            progress_callback=lambda progress, message: update_job_progress(job_id, progress, message)
        )
        
        # Update job with results
        processing_jobs[job_id]["status"] = "completed"
        processing_jobs[job_id]["end_time"] = datetime.now().isoformat()
        processing_jobs[job_id]["progress"] = 100
        processing_jobs[job_id]["message"] = "Processing completed"
        processing_jobs[job_id]["results"] = results
        
        logger.info(f"Processing completed: Job {job_id}")
        
    except Exception as e:
        # Update job with error
        processing_jobs[job_id]["status"] = "failed"
        processing_jobs[job_id]["end_time"] = datetime.now().isoformat()
        processing_jobs[job_id]["error"] = str(e)
        processing_jobs[job_id]["message"] = f"Processing failed: {str(e)}"
        
        logger.error(f"Processing failed: Job {job_id} - {e}")


def update_job_progress(job_id: str, progress: int, message: str):
    """
    Update job progress.
    
    Args:
        job_id: Job ID
        progress: Progress percentage (0-100)
        message: Progress message
    """
    if job_id in processing_jobs:
        processing_jobs[job_id]["progress"] = progress
        processing_jobs[job_id]["message"] = message


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 