# Droplet Freezing Detection System

An automated computer vision system that detects and analyzes freezing events in water droplet arrays from video recordings, correlating each freezing event with precise temperature measurements.

## Features

- 🎥 **Video Processing**: Support for MP4, AVI, and MOV video formats
- 🔍 **Droplet Detection**: Automatic identification and tracking of droplets in grid patterns
- ❄️ **Freezing Analysis**: Detection of transition from liquid to frozen state
- 🌡️ **Temperature Correlation**: Integration with temperature log data
- 📊 **Comprehensive Reports**: CSV output, HTML reports, and visualizations
- 🖥️ **Web Interface**: Clean, modern web interface for easy operation
- 🚀 **Fast Processing**: Optimized for real-time analysis

## Project Structure

```
droplet-freezing-detection-system/
├── api/                        # FastAPI backend
│   ├── main.py                 # Main API application
│   ├── models.py               # Pydantic models
│   └── processing.py           # Async processing manager
├── src/                        # Core processing modules
│   ├── video_processing/       # Video handling and preprocessing
│   ├── droplet_detection/      # Droplet detection and tracking
│   ├── freezing_analysis/      # Freezing event analysis
│   ├── data_integration/       # Temperature data integration
│   ├── output_generation/      # Report and visualization generation
│   └── utils/                  # Configuration and logging utilities
├── web/                        # Frontend web interface
│   ├── templates/              # HTML templates
│   └── static/                 # CSS, JS, and images
├── config/                     # Configuration files
├── data/                       # Input data directories
├── results/                    # Output directories
├── uploads/                    # Temporary upload storage
├── main.py                     # CLI interface
├── run_server.py               # Web server startup script
└── requirements.txt            # Python dependencies
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or download the project**
   ```bash
   cd droplet-freezing-detection-system
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**
   ```bash
   python -c "import cv2, numpy, pandas; print('Dependencies installed successfully')"
   ```

## Usage

### Web Interface (Recommended)

1. **Start the web server**
   ```bash
   python run_server.py
   ```

2. **Open your browser** and navigate to:
   ```
   http://localhost:8000
   ```

3. **Upload files**:
   - **Video File**: Upload your droplet video (MP4, AVI, or MOV)
   - **Temperature Log**: Upload your temperature data as a CSV file

4. **Start Analysis**: Click "Start Analysis" to begin processing

5. **View Results**: Once complete, view the results, download reports, and visualizations

### Command Line Interface

For advanced users or batch processing:

```bash
python main.py --video data/video_files/experiment_001.mp4 \
               --temperature-log data/data_logs/temperature_log_001.csv \
               --output-dir results/experiment_001 \
               --config config/settings.yaml
```

### Command Line Options

- `--video, -v`: Path to the video file to analyze
- `--temperature-log, -t`: Path to the temperature data log CSV file
- `--output-dir, -o`: Output directory for results (default: results)
- `--config, -c`: Path to configuration file (default: config/settings.yaml)
- `--verbose, -V`: Enable verbose logging
- `--batch`: Process multiple videos in batch mode

## Input Data Format

### Video Files
- **Supported formats**: MP4, AVI, MOV
- **Content**: Array of water droplets on metallic surface
- **Requirements**: 
  - Droplets should be visible and in a grid-like pattern
  - Frozen droplets appear opaque/dark
  - Liquid droplets appear transparent showing metallic surface

### Temperature Log (CSV)
The temperature log should contain at least two columns:
- **Time/Frame**: Timestamp or frame number
- **Temperature**: Temperature reading in Celsius

Example CSV format:
```csv
time,temperature
0.0,-2.5
0.1,-2.6
0.2,-2.7
...
```

Or with frame numbers:
```csv
frame,temperature
1,-2.5
2,-2.6
3,-2.7
...
```

## Output Files

The system generates several types of output:

### 1. CSV Data File
- **Filename**: `droplet_analysis_[experiment_name].csv`
- **Content**: Detailed analysis results for each droplet
- **Columns**: 
  - `droplet_id`: Unique identifier
  - `x_coordinate`, `y_coordinate`: Droplet position
  - `freezing_frame`: Frame number when freezing occurred
  - `freezing_time`: Time when freezing occurred
  - `freezing_temperature`: Temperature when freezing occurred
  - `confidence_score`: Detection confidence (0-1)
  - `notes`: Additional information

### 2. HTML Report
- **Filename**: `analysis_report_[experiment_name].html`
- **Content**: Comprehensive analysis summary with statistics and visualizations

### 3. Visualization Files
- `temperature_distribution_[experiment_name].png`: Histogram of freezing temperatures
- `freezing_timeline_[experiment_name].png`: Timeline of freezing events
- `droplet_positions_[experiment_name].png`: Spatial distribution of droplets
- `confidence_distribution_[experiment_name].png`: Detection confidence distribution

## Configuration

The system behavior can be customized via the `config/settings.yaml` file:

### Key Configuration Sections

- **Video Processing**: Frame rate, preprocessing options
- **Droplet Detection**: Blob detection parameters, grid settings
- **Freezing Analysis**: Thresholds for opacity change detection
- **Data Integration**: Temperature precision, interpolation method
- **Output**: File formats, visualization options
- **Performance**: Processing speed, memory optimization

### Example Configuration
```yaml
video_processing:
  frame_rate: 30
  preprocessing:
    noise_reduction: true
    histogram_equalization: true

droplet_detection:
  detection_method: "blob"
  blob_params:
    min_area: 100
    max_area: 5000
    min_circularity: 0.1

freezing_analysis:
  opacity_threshold: 0.3
  confidence_threshold: 0.8
```

## API Documentation

When running the web server, visit `http://localhost:8000/docs` for interactive API documentation.

### Key API Endpoints

- `POST /api/upload/video`: Upload video file
- `POST /api/upload/temperature`: Upload temperature log
- `POST /api/process`: Start analysis
- `GET /api/status/{job_id}`: Check processing status
- `GET /api/results/{job_id}`: Get analysis results
- `GET /api/download/{job_id}/{file_type}`: Download result files

## Technical Details

### Detection Algorithm

1. **Video Preprocessing**: Noise reduction, histogram equalization
2. **Droplet Detection**: Blob detection with circular shape filtering
3. **Grid Recognition**: Clustering analysis to identify regular patterns
4. **Tracking**: Optical flow-based tracking across frames
5. **Freezing Detection**: Opacity change analysis with validation
6. **Temperature Correlation**: Interpolation-based temperature mapping

### Performance Specifications

- **Processing Speed**: Up to 2x real-time (configurable)
- **Detection Accuracy**: >95% (as per requirements)
- **Temperature Precision**: ±0.1°C
- **Supported Video Duration**: Up to 60 minutes
- **Maximum Droplets**: 100 simultaneous droplets

## Troubleshooting

### Common Issues

1. **"No droplets detected"**
   - Check video quality and lighting
   - Adjust blob detection parameters in config
   - Ensure droplets are clearly visible

2. **"Temperature correlation failed"**
   - Verify CSV format and column names
   - Check timestamp alignment
   - Ensure temperature values are numeric

3. **"Processing too slow"**
   - Reduce video resolution
   - Adjust frame rate in config
   - Enable memory optimization

4. **"Web interface not loading"**
   - Check if port 8000 is available
   - Verify all dependencies are installed
   - Check console for error messages

### Debug Mode

For debugging, run with verbose logging:
```bash
python main.py --verbose --video your_video.mp4 --temperature-log your_temp.csv
```

## Development

### Adding New Features

1. **Core Processing**: Add modules to `src/` directories
2. **API Endpoints**: Extend `api/main.py`
3. **Web Interface**: Modify `web/templates/` and `web/static/`
4. **Configuration**: Update `config/settings.yaml`

### Testing

Run basic functionality test:
```bash
python -c "
from src.utils.config_manager import ConfigManager
config = ConfigManager()
print('Configuration loaded successfully')
"
```

## License

This project is designed for scientific research and educational purposes.

## Support

For issues, questions, or contributions:
1. Check the troubleshooting section
2. Review the configuration options
3. Examine the log files in `results/logs/`

## Citation

If you use this system in your research, please cite:

```
Droplet Freezing Detection System - Advanced Computer Vision for Scientific Analysis
``` 