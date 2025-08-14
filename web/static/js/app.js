/**
 * Droplet Freezing Detection System - Frontend Application
 * Handles file uploads, API communication, and results visualization
 */

class DropletDetectionApp {
    constructor() {
        this.videoFileId = null;
        this.tempFileId = null;
        this.currentJobId = null;
        this.processingTimer = null;
        this.statusCheckInterval = null;
        
        this.initializeEventListeners();
        this.checkSystemStatus();
    }

    // Initialize all event listeners
    initializeEventListeners() {
        // File upload handlers
        document.getElementById('video-upload').addEventListener('change', (e) => {
            this.handleVideoUpload(e.target.files[0]);
        });

        document.getElementById('temp-upload').addEventListener('change', (e) => {
            this.handleTempUpload(e.target.files[0]);
        });

        // File remove handlers
        document.getElementById('video-remove').addEventListener('click', () => {
            this.removeVideoFile();
        });

        document.getElementById('temp-remove').addEventListener('click', () => {
            this.removeTempFile();
        });

        // Process button
        document.getElementById('start-processing').addEventListener('click', () => {
            this.startProcessing();
        });

        // Download buttons
        document.getElementById('download-csv').addEventListener('click', () => {
            this.downloadFile('csv');
        });

        document.getElementById('download-report').addEventListener('click', () => {
            this.downloadFile('report');
        });

        document.getElementById('download-visualization').addEventListener('click', () => {
            this.downloadFile('visualization');
        });

        // Drag and drop handlers
        this.setupDragAndDrop();
    }

    // Setup drag and drop functionality
    setupDragAndDrop() {
        const videoDropZone = document.querySelector('#video-upload').parentElement;
        const tempDropZone = document.querySelector('#temp-upload').parentElement;

        [videoDropZone, tempDropZone].forEach(zone => {
            zone.addEventListener('dragover', (e) => {
                e.preventDefault();
                zone.classList.add('border-blue-400', 'bg-blue-50');
            });

            zone.addEventListener('dragleave', (e) => {
                e.preventDefault();
                zone.classList.remove('border-blue-400', 'bg-blue-50');
            });

            zone.addEventListener('drop', (e) => {
                e.preventDefault();
                zone.classList.remove('border-blue-400', 'bg-blue-50');

                const files = e.dataTransfer.files;
                if (files.length > 0) {
                    if (zone === videoDropZone) {
                        this.handleVideoUpload(files[0]);
                    } else {
                        this.handleTempUpload(files[0]);
                    }
                }
            });
        });
    }

    // Handle video file upload
    async handleVideoUpload(file) {
        if (!file) return;

        // Validate file type
        const allowedTypes = ['video/mp4', 'video/avi', 'video/mov'];
        if (!allowedTypes.includes(file.type)) {
            this.showError('Invalid file type. Please upload MP4, AVI, or MOV files.');
            return;
        }

        // Validate file size (max 500MB)
        const maxSize = 500 * 1024 * 1024; // 500MB
        if (file.size > maxSize) {
            this.showError('File size too large. Maximum size is 500MB.');
            return;
        }

        this.showLoading();

        try {
            const formData = new FormData();
            formData.append('file', file);

            const response = await fetch('/api/upload/video', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();

            if (response.ok) {
                this.videoFileId = result.file_id;
                this.showVideoUploadSuccess(result);
                this.checkProcessingReady();
            } else {
                this.showError(result.detail || 'Video upload failed');
            }
        } catch (error) {
            this.showError('Video upload failed: ' + error.message);
        } finally {
            this.hideLoading();
        }
    }

    // Handle temperature log upload
    async handleTempUpload(file) {
        if (!file) return;

        // Validate file type
        if (!file.name.toLowerCase().endsWith('.csv')) {
            this.showError('Invalid file type. Please upload CSV files only.');
            return;
        }

        // Validate file size (max 10MB)
        const maxSize = 10 * 1024 * 1024; // 10MB
        if (file.size > maxSize) {
            this.showError('File size too large. Maximum size is 10MB.');
            return;
        }

        this.showLoading();

        try {
            const formData = new FormData();
            formData.append('file', file);

            const response = await fetch('/api/upload/temperature', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();

            if (response.ok) {
                this.tempFileId = result.file_id;
                this.showTempUploadSuccess(result);
                this.checkProcessingReady();
            } else {
                this.showError(result.detail || 'Temperature log upload failed');
            }
        } catch (error) {
            this.showError('Temperature log upload failed: ' + error.message);
        } finally {
            this.hideLoading();
        }
    }

    // Show video upload success
    showVideoUploadSuccess(result) {
        document.getElementById('video-filename').textContent = result.filename;
        document.getElementById('video-filesize').textContent = this.formatFileSize(result.file_size);
        document.getElementById('video-upload-status').classList.remove('hidden');
    }

    // Show temperature upload success
    showTempUploadSuccess(result) {
        document.getElementById('temp-filename').textContent = result.filename;
        document.getElementById('temp-filesize').textContent = this.formatFileSize(result.file_size);
        document.getElementById('temp-upload-status').classList.remove('hidden');
    }

    // Remove video file
    removeVideoFile() {
        this.videoFileId = null;
        document.getElementById('video-upload').value = '';
        document.getElementById('video-upload-status').classList.add('hidden');
        this.checkProcessingReady();
    }

    // Remove temperature file
    removeTempFile() {
        this.tempFileId = null;
        document.getElementById('temp-upload').value = '';
        document.getElementById('temp-upload-status').classList.add('hidden');
        this.checkProcessingReady();
    }

    // Check if processing can be started
    checkProcessingReady() {
        const ready = this.videoFileId && this.tempFileId;
        document.getElementById('start-processing').disabled = !ready;
    }

    // Start processing
    async startProcessing() {
        if (!this.videoFileId || !this.tempFileId) {
            this.showError('Please upload both video and temperature log files.');
            return;
        }

        this.showLoading();

        try {
            const response = await fetch('/api/process', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    video_file_id: this.videoFileId,
                    temperature_file_id: this.tempFileId
                })
            });

            const result = await response.json();

            if (response.ok) {
                this.currentJobId = result.job_id;
                this.showProcessingSection();
                this.startStatusChecking();
            } else {
                this.showError(result.detail || 'Failed to start processing');
            }
        } catch (error) {
            this.showError('Failed to start processing: ' + error.message);
        } finally {
            this.hideLoading();
        }
    }

    // Show processing section
    showProcessingSection() {
        document.getElementById('processing-section').classList.remove('hidden');
        document.getElementById('job-id').textContent = this.currentJobId;
        document.getElementById('upload-section').classList.add('opacity-50');
        
        // Start processing timer
        this.processingTimer = Date.now();
        this.updateProcessingTime();
    }

    // Start status checking
    startStatusChecking() {
        this.statusCheckInterval = setInterval(() => {
            this.checkJobStatus();
        }, 2000); // Check every 2 seconds
    }

    // Check job status
    async checkJobStatus() {
        if (!this.currentJobId) return;

        try {
            const response = await fetch(`/api/status/${this.currentJobId}`);
            const status = await response.json();

            if (response.ok) {
                this.updateProcessingStatus(status);

                if (status.status === 'completed') {
                    this.onProcessingComplete();
                } else if (status.status === 'failed') {
                    this.onProcessingFailed(status.error);
                }
            } else {
                console.error('Failed to check status:', status);
            }
        } catch (error) {
            console.error('Status check error:', error);
        }
    }

    // Update processing status
    updateProcessingStatus(status) {
        document.getElementById('processing-message').textContent = status.message;
        document.getElementById('progress-percentage').textContent = status.progress + '%';
        document.getElementById('progress-bar').style.width = status.progress + '%';
        
        this.updateProcessingTime();
    }

    // Update progress
    updateProgress(percentage, message) {
        const progressBar = document.getElementById('progress-bar');
        const progressText = document.getElementById('progress-percentage');
        const processingMessage = document.getElementById('processing-message');
        
        if (progressBar) {
            progressBar.style.width = percentage + '%';
        }
        
        if (progressText) {
            progressText.textContent = percentage + '%';
        }
        
        if (processingMessage && message) {
            processingMessage.textContent = message;
        }
    }

    // Update processing time
    updateProcessingTime() {
        if (this.processingTimer) {
            const elapsed = Math.floor((Date.now() - this.processingTimer) / 1000);
            document.getElementById('processing-time').textContent = this.formatTime(elapsed);
        }
    }

    // Handle processing completion
    async onProcessingComplete() {
        clearInterval(this.statusCheckInterval);
        
        try {
            const response = await fetch(`/api/results/${this.currentJobId}`);
            const results = await response.json();

            if (response.ok) {
                this.showResults(results);
            } else {
                this.showError('Failed to load results: ' + results.detail);
            }
        } catch (error) {
            this.showError('Failed to load results: ' + error.message);
        }
    }

    // Handle processing failure
    onProcessingFailed(error) {
        clearInterval(this.statusCheckInterval);
        this.showError('Processing failed: ' + error);
        document.getElementById('processing-section').classList.add('hidden');
        document.getElementById('upload-section').classList.remove('opacity-50');
    }

    // Show results
    showResults(results) {
        document.getElementById('results-section').classList.remove('hidden');
        document.getElementById('processing-section').classList.add('hidden');
        
        // Update summary statistics
        document.getElementById('total-droplets').textContent = results.total_droplets;
        document.getElementById('frozen-droplets').textContent = results.frozen_droplets;
        document.getElementById('mean-temp').textContent = results.mean_freezing_temperature ? 
            results.mean_freezing_temperature.toFixed(2) : 'N/A';
        document.getElementById('processing-time-result').textContent = results.processing_time.toFixed(2);
        
        // Create charts
        this.createTemperatureChart(results.droplet_data);
        this.createTimelineChart(results.droplet_data);
        
        // Load image gallery
        this.loadImageGallery(results.job_id);
        
        // Populate results table
        this.populateResultsTable(results.droplet_data);
        
        // Reset upload section
        document.getElementById('upload-section').classList.remove('opacity-50');
    }

    // Load image gallery
    async loadImageGallery(jobId) {
        try {
            const response = await fetch(`/api/images/${jobId}`);
            const data = await response.json();
            
            if (data.images && data.images.length > 0) {
                this.displayImageGallery(data.images);
            } else {
                this.displayEmptyGallery();
            }
        } catch (error) {
            console.error('Failed to load image gallery:', error);
            this.displayEmptyGallery();
        }
    }

    // Display image gallery
    displayImageGallery(images) {
        const gallery = document.getElementById('image-gallery');
        gallery.innerHTML = '';
        
        // Sort images to show frame detections first
        const sortedImages = images.sort((a, b) => {
            const priority = {
                'frame_detection': 1,
                'freezing_detection': 2,
                'coordinate_detection': 3,
                'temperature_distribution': 4,
                'freezing_timeline': 5,
                'droplet_positions': 6,
                'confidence_distribution': 7
            };
            return (priority[a.type] || 99) - (priority[b.type] || 99);
        });
        
        sortedImages.forEach((image, index) => {
            const imageCard = document.createElement('div');
            imageCard.className = 'bg-white rounded-lg shadow-md overflow-hidden hover:shadow-lg transition-shadow cursor-pointer image-card';
            
            // Special styling for detection images
            const isFrameDetection = image.type === 'frame_detection';
            const isFreezingDetection = image.type === 'freezing_detection' || image.type === 'coordinate_detection';
            
            let cardClass = '';
            let badgeHtml = '';
            
            if (isFrameDetection) {
                cardClass = 'ring-2 ring-blue-500 detection-highlight';
                badgeHtml = '<div class="absolute top-2 right-2 bg-blue-500 text-white text-xs px-2 py-1 rounded-full z-10">FRAME</div>';
            } else if (isFreezingDetection) {
                cardClass = 'ring-2 ring-red-500';
                badgeHtml = '<div class="absolute top-2 right-2 bg-red-500 text-white text-xs px-2 py-1 rounded-full z-10">DETECTION</div>';
            }
            
            imageCard.innerHTML = `
                <div class="relative ${cardClass}">
                    ${badgeHtml}
                    <img src="${image.url}" alt="${image.description}" 
                         class="w-full h-48 object-cover hover:scale-105 transition-transform duration-300"
                         loading="lazy">
                    <div class="p-4">
                        <h4 class="font-medium text-gray-800 mb-2">${image.description}</h4>
                        <p class="text-sm text-gray-600 mb-3">${this.getImageTypeDescription(image.type)}</p>
                        <div class="flex justify-between items-center">
                            <button onclick="app.viewFullImage('${image.url}', '${image.description}')" 
                                    class="text-blue-600 hover:text-blue-800 text-sm font-medium transition-colors">
                                <i class="fas fa-search-plus mr-1"></i>View Full Size
                            </button>
                            <button onclick="app.downloadImage('${image.url}', '${image.filename}')" 
                                    class="text-green-600 hover:text-green-800 text-sm font-medium transition-colors">
                                <i class="fas fa-download mr-1"></i>Download
                            </button>
                        </div>
                    </div>
                </div>
            `;
            
            gallery.appendChild(imageCard);
        });
    }

    // Display empty gallery message
    displayEmptyGallery() {
        const gallery = document.getElementById('image-gallery');
        gallery.innerHTML = `
            <div class="col-span-full text-center py-8">
                <i class="fas fa-images text-gray-400 text-4xl mb-4"></i>
                <p class="text-gray-600">No detection images available</p>
            </div>
        `;
    }

    // Get image type description
    getImageTypeDescription(type) {
        const descriptions = {
            'freezing_detection': 'Shows detected freezing events with bounding boxes and temperature labels',
            'coordinate_detection': 'Coordinate-based summary of all detected freezing events',
            'frame_detection': 'Actual video frame showing detected freezing events with bounding boxes',
            'temperature_distribution': 'Histogram showing distribution of freezing temperatures',
            'freezing_timeline': 'Timeline of freezing events with confidence scores',
            'droplet_positions': 'Spatial map showing positions of all droplets',
            'confidence_distribution': 'Distribution of detection confidence scores'
        };
        return descriptions[type] || 'Visualization from the analysis';
    }

    // View full image in modal
    viewFullImage(imageUrl, description) {
        // Create modal
        const modal = document.createElement('div');
        modal.className = 'fixed inset-0 bg-black bg-opacity-75 z-50 flex items-center justify-center p-4 modal-overlay';
        modal.innerHTML = `
            <div class="bg-white rounded-lg max-w-6xl max-h-full overflow-hidden modal-content">
                <div class="flex justify-between items-center p-4 border-b bg-gray-50">
                    <h3 class="text-lg font-medium text-gray-800">${description}</h3>
                    <button onclick="this.parentElement.parentElement.parentElement.remove()" 
                            class="text-gray-500 hover:text-gray-700 transition-colors p-1">
                        <i class="fas fa-times text-xl"></i>
                    </button>
                </div>
                <div class="p-6 max-h-96 overflow-auto">
                    <img src="${imageUrl}" alt="${description}" 
                         class="max-w-full h-auto mx-auto rounded-lg shadow-lg">
                </div>
                <div class="p-4 bg-gray-50 border-t">
                    <div class="flex justify-center">
                        <button onclick="app.downloadImage('${imageUrl}', '${description.replace(/[^a-zA-Z0-9]/g, '_')}.png')" 
                                class="bg-blue-600 text-white px-4 py-2 rounded-lg hover:bg-blue-700 transition-colors">
                            <i class="fas fa-download mr-2"></i>Download Image
                        </button>
                    </div>
                </div>
            </div>
        `;
        
        // Close modal on background click
        modal.addEventListener('click', (e) => {
            if (e.target === modal) {
                modal.remove();
            }
        });
        
        // Close modal on escape key
        const closeOnEscape = (e) => {
            if (e.key === 'Escape') {
                modal.remove();
                document.removeEventListener('keydown', closeOnEscape);
            }
        };
        document.addEventListener('keydown', closeOnEscape);
        
        document.body.appendChild(modal);
    }

    // Download image
    downloadImage(imageUrl, filename) {
        const link = document.createElement('a');
        link.href = imageUrl;
        link.download = filename;
        link.click();
    }

    // Create temperature distribution chart
    createTemperatureChart(dropletData) {
        const ctx = document.getElementById('temperature-chart').getContext('2d');
        
        // Filter data with freezing temperatures
        const frozenDroplets = dropletData.filter(d => d.freezing_temperature !== null);
        const temperatures = frozenDroplets.map(d => d.freezing_temperature);
        
        if (temperatures.length === 0) {
            ctx.fillText('No freezing events detected', 50, 50);
            return;
        }
        
        // Create histogram bins
        const min = Math.min(...temperatures);
        const max = Math.max(...temperatures);
        const bins = 10;
        const binSize = (max - min) / bins;
        
        const histogram = Array(bins).fill(0);
        const labels = [];
        
        temperatures.forEach(temp => {
            const binIndex = Math.min(Math.floor((temp - min) / binSize), bins - 1);
            histogram[binIndex]++;
        });
        
        for (let i = 0; i < bins; i++) {
            labels.push(`${(min + i * binSize).toFixed(1)}°C`);
        }
        
        new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Number of Droplets',
                    data: histogram,
                    backgroundColor: 'rgba(59, 130, 246, 0.6)',
                    borderColor: 'rgba(59, 130, 246, 1)',
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: 'Number of Droplets'
                        }
                    },
                    x: {
                        title: {
                            display: true,
                            text: 'Temperature (°C)'
                        }
                    }
                }
            }
        });
    }

    // Create timeline chart
    createTimelineChart(dropletData) {
        const ctx = document.getElementById('timeline-chart').getContext('2d');
        
        // Filter data with freezing times
        const frozenDroplets = dropletData.filter(d => d.freezing_time !== null);
        
        if (frozenDroplets.length === 0) {
            ctx.fillText('No freezing events detected', 50, 50);
            return;
        }
        
        // Sort by freezing time
        frozenDroplets.sort((a, b) => a.freezing_time - b.freezing_time);
        
        new Chart(ctx, {
            type: 'line',
            data: {
                labels: frozenDroplets.map((_, i) => i + 1),
                datasets: [{
                    label: 'Freezing Temperature (°C)',
                    data: frozenDroplets.map(d => d.freezing_temperature),
                    borderColor: 'rgba(16, 185, 129, 1)',
                    backgroundColor: 'rgba(16, 185, 129, 0.1)',
                    fill: true
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        title: {
                            display: true,
                            text: 'Temperature (°C)'
                        }
                    },
                    x: {
                        title: {
                            display: true,
                            text: 'Freezing Event Order'
                        }
                    }
                }
            }
        });
    }

    // Populate results table
    populateResultsTable(dropletData) {
        const tbody = document.getElementById('results-table');
        tbody.innerHTML = '';
        
        dropletData.forEach(droplet => {
            const row = document.createElement('tr');
            row.className = 'border-b hover:bg-gray-50';
            
            row.innerHTML = `
                <td class="px-4 py-3 font-mono text-sm">${droplet.droplet_id}</td>
                <td class="px-4 py-3 text-sm">(${droplet.x_coordinate.toFixed(0)}, ${droplet.y_coordinate.toFixed(0)})</td>
                <td class="px-4 py-3 text-sm">${droplet.freezing_frame || 'N/A'}</td>
                <td class="px-4 py-3 text-sm">${droplet.freezing_time ? droplet.freezing_time.toFixed(2) + 's' : 'N/A'}</td>
                <td class="px-4 py-3 text-sm">${droplet.freezing_temperature ? droplet.freezing_temperature.toFixed(2) + '°C' : 'N/A'}</td>
                <td class="px-4 py-3 text-sm">
                    <span class="px-2 py-1 text-xs rounded-full ${this.getConfidenceColor(droplet.confidence_score)}">
                        ${(droplet.confidence_score * 100).toFixed(1)}%
                    </span>
                </td>
            `;
            
            tbody.appendChild(row);
        });
    }

    // Get confidence color class
    getConfidenceColor(confidence) {
        if (confidence >= 0.8) return 'bg-green-100 text-green-800';
        if (confidence >= 0.6) return 'bg-yellow-100 text-yellow-800';
        return 'bg-red-100 text-red-800';
    }

    // Download file
    async downloadFile(fileType) {
        if (!this.currentJobId) {
            this.showError('No processing job available for download');
            return;
        }

        try {
            const response = await fetch(`/api/download/${this.currentJobId}/${fileType}`);
            
            if (response.ok) {
                const blob = await response.blob();
                const url = window.URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `droplet_analysis_${this.currentJobId}_${fileType}`;
                document.body.appendChild(a);
                a.click();
                window.URL.revokeObjectURL(url);
                document.body.removeChild(a);
            } else {
                const error = await response.json();
                this.showError('Download failed: ' + error.detail);
            }
        } catch (error) {
            this.showError('Download failed: ' + error.message);
        }
    }

    // Check system status
    async checkSystemStatus() {
        try {
            const response = await fetch('/health');
            const status = await response.json();
            
            if (response.ok) {
                console.log('System status:', status);
            }
        } catch (error) {
            console.error('System status check failed:', error);
        }
    }

    // Utility functions
    formatFileSize(bytes) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }

    formatTime(seconds) {
        const mins = Math.floor(seconds / 60);
        const secs = seconds % 60;
        return `${mins}:${secs.toString().padStart(2, '0')}`;
    }

    showLoading() {
        document.getElementById('loading-overlay').classList.remove('hidden');
        document.getElementById('loading-overlay').classList.add('flex');
    }

    hideLoading() {
        document.getElementById('loading-overlay').classList.add('hidden');
        document.getElementById('loading-overlay').classList.remove('flex');
    }

    showError(message) {
        // Simple error notification - can be enhanced with a proper notification system
        alert('Error: ' + message);
        console.error('Error:', message);
    }

    showSuccess(message) {
        // Simple success notification - can be enhanced with a proper notification system
        console.log('Success:', message);
    }
}

// Initialize the application when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new DropletDetectionApp();
}); 