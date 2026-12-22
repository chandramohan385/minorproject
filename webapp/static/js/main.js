/**
 * Urban Change Detection System - Frontend JavaScript
 * 
 * Handles:
 * - Drag & drop file upload with preview
 * - Form submission via AJAX
 * - Results display and statistics
 * - Health check
 */

document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const form = document.getElementById('prediction-form');
    const detectBtn = document.getElementById('detect-btn');
    const btnText = detectBtn.querySelector('.btn-text');
    const btnLoader = detectBtn.querySelector('.btn-loader');
    const thresholdSlider = document.getElementById('threshold-slider');
    const thresholdValue = document.getElementById('threshold-value');
    const resultsSection = document.getElementById('results-section');
    
    // File state
    let fileA = null;
    let fileB = null;

    // =========================================================
    // Drag & Drop Setup
    // =========================================================
    
    function setupDropzone(dropzoneId, previewId, contentId, fileInputId, side) {
        const dropzone = document.getElementById(dropzoneId);
        const preview = document.getElementById(previewId);
        const content = document.getElementById(contentId);
        const fileInput = document.getElementById(fileInputId);

        // Click to upload
        dropzone.addEventListener('click', () => fileInput.click());

        // File input change
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0], preview, content, dropzone, side);
            }
        });

        // Drag events
        ['dragenter', 'dragover'].forEach(event => {
            dropzone.addEventListener(event, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.add('drag-over');
            });
        });

        ['dragleave', 'drop'].forEach(event => {
            dropzone.addEventListener(event, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.remove('drag-over');
            });
        });

        dropzone.addEventListener('drop', (e) => {
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFile(files[0], preview, content, dropzone, side);
                // Update file input
                const dt = new DataTransfer();
                dt.items.add(files[0]);
                fileInput.files = dt.files;
            }
        });
    }

    function handleFile(file, preview, content, dropzone, side) {
        if (!file.type.startsWith('image/')) {
            alert('Please upload an image file (PNG, JPG, TIFF, BMP)');
            return;
        }

        // Store file reference
        if (side === 'a') fileA = file;
        else fileB = file;

        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            preview.src = e.target.result;
            preview.style.display = 'block';
            content.style.display = 'none';
            dropzone.classList.add('has-image');
            
            // Add fade-in animation
            preview.style.opacity = '0';
            requestAnimationFrame(() => {
                preview.style.transition = 'opacity 0.3s ease';
                preview.style.opacity = '1';
            });
        };
        reader.readAsDataURL(file);

        // Update button state
        updateDetectButton();
    }

    function updateDetectButton() {
        const fileInputA = document.getElementById('file-a');
        const fileInputB = document.getElementById('file-b');
        detectBtn.disabled = !(fileInputA.files.length > 0 && fileInputB.files.length > 0);
    }

    // Initialize dropzones
    setupDropzone('dropzone-a', 'preview-a', 'dropzone-content-a', 'file-a', 'a');
    setupDropzone('dropzone-b', 'preview-b', 'dropzone-content-b', 'file-b', 'b');

    // =========================================================
    // Threshold Slider
    // =========================================================
    
    thresholdSlider.addEventListener('input', () => {
        thresholdValue.textContent = parseFloat(thresholdSlider.value).toFixed(2);
    });

    // =========================================================
    // Form Submission
    // =========================================================
    
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        if (detectBtn.disabled) return;

        // Show loading state
        btnText.style.display = 'none';
        btnLoader.style.display = 'inline-flex';
        detectBtn.disabled = true;

        // Build form data
        const formData = new FormData(form);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData,
            });

            const data = await response.json();

            if (response.ok) {
                displayResults(data);
            } else {
                alert(`Error: ${data.error || 'Unknown error occurred'}`);
            }
        } catch (error) {
            console.error('Prediction error:', error);
            alert(`Network error: ${error.message}`);
        } finally {
            // Reset button
            btnText.style.display = 'inline';
            btnLoader.style.display = 'none';
            updateDetectButton();
        }
    });

    // =========================================================
    // Display Results
    // =========================================================
    
    function displayResults(data) {
        // Show results section
        resultsSection.style.display = 'block';
        
        // Scroll to results
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

        // Update timestamp
        document.getElementById('result-timestamp').textContent = 
            `Detected at ${data.timestamp || new Date().toLocaleString()}`;

        // Update statistics
        document.getElementById('stat-change-ratio').textContent = `${data.change_ratio}%`;
        document.getElementById('stat-change-pixels').textContent = 
            data.change_pixels.toLocaleString();
        document.getElementById('stat-prob-range').textContent = 
            `${data.prob_min} - ${data.prob_max}`;
        document.getElementById('stat-threshold').textContent = data.threshold;

        // Show AI Analysis Text
        const analysisCard = document.getElementById('analysis-card');
        const analysisText = document.getElementById('analysis-text');
        if (data.analysis_text) {
            analysisCard.style.display = 'block';
            analysisText.innerHTML = data.analysis_text;
            
            // Fade-in animation for analysis card
            analysisCard.style.opacity = '0';
            analysisCard.style.transform = 'translateY(15px)';
            setTimeout(() => {
                analysisCard.style.transition = 'all 0.6s ease';
                analysisCard.style.opacity = '1';
                analysisCard.style.transform = 'translateY(0)';
            }, 600);
        } else {
            analysisCard.style.display = 'none';
        }

        // Update images with fade-in
        const imageUpdates = [
            ['result-img-a', `/uploads/${data.img_a}`],
            ['result-img-b', `/uploads/${data.img_b}`],
            ['result-change-map', `/results/${data.change_map}`],
            ['result-heatmap', `/results/${data.heatmap}`],
            ['result-overlay', `/results/${data.overlay}`],
        ];

        imageUpdates.forEach(([id, src], index) => {
            const img = document.getElementById(id);
            img.style.opacity = '0';
            img.src = src;
            img.onload = () => {
                setTimeout(() => {
                    img.style.transition = 'opacity 0.4s ease';
                    img.style.opacity = '1';
                }, index * 100); // Staggered animation
            };
        });

        // Animate stat cards
        const statCards = document.querySelectorAll('.stat-card');
        statCards.forEach((card, index) => {
            card.style.opacity = '0';
            card.style.transform = 'translateY(20px)';
            setTimeout(() => {
                card.style.transition = 'all 0.4s ease';
                card.style.opacity = '1';
                card.style.transform = 'translateY(0)';
            }, index * 100);
        });
    }

    // =========================================================
    // Health Check
    // =========================================================
    
    document.getElementById('health-check').addEventListener('click', async (e) => {
        e.preventDefault();
        
        try {
            const response = await fetch('/health');
            const data = await response.json();
            
            let statusMsg = `System Status\n${'─'.repeat(30)}\n`;
            statusMsg += `Status: ${data.status}\n`;
            statusMsg += `Model Loaded: ${data.model_loaded ? '✓' : '✗'}\n`;
            statusMsg += `Device: ${data.device}\n`;
            statusMsg += `GPU Available: ${data.gpu_available ? '✓' : '✗'}\n`;
            if (data.gpu_name) {
                statusMsg += `GPU: ${data.gpu_name}\n`;
            }
            
            alert(statusMsg);
        } catch (error) {
            alert(`Cannot reach server: ${error.message}`);
        }
    });

    // =========================================================
    // Smooth scroll for nav links
    // =========================================================
    
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            const targetId = this.getAttribute('href');
            if (targetId === '#') return;
            
            e.preventDefault();
            const target = document.querySelector(targetId);
            if (target) {
                target.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        });
    });
});
