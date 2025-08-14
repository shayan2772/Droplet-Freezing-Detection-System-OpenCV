# Getting Started - Droplet Freezing Detection System

## Quick Start (Web Interface)

### 1. Setup
```bash
# Install dependencies and setup
python setup.py

# Or manually:
pip install -r requirements.txt
```

### 2. Start the Web Server
```bash
python run_server.py
```

### 3. Open Your Browser
Navigate to: **http://localhost:8000**

### 4. Upload Your Files
- **Video File**: Upload your droplet video (MP4, AVI, MOV)
- **Temperature Log**: Upload your temperature CSV file

### 5. Start Analysis
Click "Start Analysis" and wait for results!

## Expected Input Format

### Video Requirements
- Shows water droplets arranged in a grid pattern
- Frozen droplets appear dark/opaque
- Liquid droplets appear transparent (showing metallic surface)
- Based on your provided images, the system is designed for this exact type of experiment

### Temperature Log Format
CSV file with columns:
```csv
frame,temperature
1,-2.5
2,-2.6
3,-2.7
...
```

Or with timestamps:
```csv
time,temperature
0.0,-2.5
0.1,-2.6
0.2,-2.7
...
```

## What You'll Get

### 1. Analysis Results
- Total droplets detected
- Number of frozen droplets
- Mean freezing temperature
- Processing time and accuracy

### 2. Downloadable Files
- **CSV**: Detailed data for each droplet
- **HTML Report**: Comprehensive analysis summary
- **Visualizations**: Charts and graphs

### 3. Visual Analytics
- Temperature distribution histogram
- Freezing events timeline
- Droplet position mapping
- Confidence score distribution

## Sample Data

Use the provided sample temperature log:
```
data/data_logs/sample_temperature_log.csv
```

## Troubleshooting

### Common Issues

1. **"No droplets detected"**
   - Check video quality and lighting
   - Ensure droplets are clearly visible
   - Try adjusting detection parameters in config

2. **"Temperature correlation failed"**
   - Verify CSV format matches expected structure
   - Check that temperature values are numeric
   - Ensure frame/time alignment

3. **Web interface not loading**
   - Make sure port 8000 is available
   - Check console for error messages
   - Try restarting the server

### Debug Mode
For detailed logging:
```bash
python main.py --verbose --video your_video.mp4 --temperature-log your_temp.csv
```

## Next Steps

1. **Review the full README.md** for detailed documentation
2. **Check the configuration** in `config/settings.yaml`
3. **Explore the API documentation** at http://localhost:8000/docs

## Support

The system is designed specifically for the type of droplet freezing experiments shown in your images. If you encounter any issues or need customization, the codebase is well-documented and modular for easy modification. 