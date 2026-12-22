"""
Flask Web Application for Urban Change Detection.

Provides a modern web interface for uploading bi-temporal image pairs
and visualizing change detection results interactively.

Usage:
    cd webapp
    python app.py
    
Then open http://localhost:5000 in your browser.
"""

import os
import sys
import uuid
import numpy as np
from PIL import Image
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, request, jsonify, send_from_directory, url_for
from flask_cors import CORS
from werkzeug.utils import secure_filename

import torch
from torch.cuda.amp import autocast

import google.generativeai as genai
from dotenv import load_dotenv

# Load API key from .env file
load_dotenv()
if os.environ.get("GEMINI_API_KEY"):
    genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))

import config
from models.change_detector import build_model
from utils.transforms import get_inference_transforms
from utils.visualization import denormalize, create_error_map, create_change_map_overlay

# Initialize Flask app
app = Flask(__name__)
CORS(app)

app.config['MAX_CONTENT_LENGTH'] = config.MAX_CONTENT_LENGTH
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
app.config['RESULTS_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'results')

# Create directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

# Global model (loaded once at startup)
model = None
device = None
transform = None


def load_model():
    """Load the trained change detection model."""
    global model, device, transform
    
    device = config.DEVICE
    print(f"Device: {device}")
    
    # Build model
    model = build_model(config)
    
    # Load checkpoint
    checkpoint_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "checkpoints", "best_model.pth"
    )
    
    if os.path.isfile(checkpoint_path):
        print(f"Loading trained model from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint.get('epoch', 'N/A')
        f1 = checkpoint.get('metrics', {}).get('f1', 'N/A')
        print(f"Model loaded (epoch {epoch}, F1={f1})")
    else:
        print(f"Warning: No trained model found at {checkpoint_path}")
        print("Using randomly initialized model (predictions will be random)")
    
    model = model.to(device)
    model.eval()
    
    # Setup transform
    transform = get_inference_transforms(config)
    
    print("Model ready for inference!")


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in config.ALLOWED_EXTENSIONS


def run_inference(img_a_path, img_b_path, threshold=0.5):
    """
    Run change detection inference on an image pair.
    
    Returns:
        dict with paths to result images and statistics.
    """
    global model, device, transform
    
    # Load images
    img_a = np.array(Image.open(img_a_path).convert('RGB'))
    img_b = np.array(Image.open(img_b_path).convert('RGB'))
    
    original_size = img_a.shape[:2]  # (H, W)
    
    # Apply transforms
    transformed = transform(image=img_a, image2=img_b)
    img_a_tensor = transformed['image'].unsqueeze(0).to(device)
    img_b_tensor = transformed['image2'].unsqueeze(0).to(device)
    
    # Run inference
    with torch.no_grad():
        with autocast(enabled=config.USE_AMP and device.type == 'cuda'):
            outputs = model(img_a_tensor, img_b_tensor)
    
    prob_map = torch.sigmoid(outputs['main'])[0, 0].cpu().numpy()
    binary_map = (prob_map > threshold).astype(np.float32)
    
    # Resize back to original size if needed
    if prob_map.shape != original_size:
        prob_map = np.array(Image.fromarray(
            (prob_map * 255).astype(np.uint8)
        ).resize((original_size[1], original_size[0]), Image.BILINEAR)) / 255.0
        binary_map = (prob_map > threshold).astype(np.float32)
    
    # Generate unique result ID
    result_id = str(uuid.uuid4())[:8]
    results_dir = app.config['RESULTS_FOLDER']
    
    # Save binary change map
    change_map_name = f"change_map_{result_id}.png"
    change_map = Image.fromarray((binary_map * 255).astype(np.uint8))
    change_map.save(os.path.join(results_dir, change_map_name))
    
    # Save probability heatmap (colored)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    
    heatmap_name = f"heatmap_{result_id}.png"
    colored_prob = cm.jet(prob_map)[:, :, :3]  # Remove alpha
    colored_prob = (colored_prob * 255).astype(np.uint8)
    Image.fromarray(colored_prob).save(os.path.join(results_dir, heatmap_name))
    
    # Save overlay on image B
    overlay_name = f"overlay_{result_id}.png"
    img_b_dynamic = np.array(Image.open(img_b_path).convert('RGB').resize((original_size[1], original_size[0]))) / 255.0
    overlay = create_change_map_overlay(img_b_dynamic, binary_map, alpha=0.4)
    Image.fromarray((overlay * 255).astype(np.uint8)).save(
        os.path.join(results_dir, overlay_name))
    
    # Compute statistics
    change_pixels = int(binary_map.sum())
    total_pixels = binary_map.size
    change_ratio = change_pixels / total_pixels * 100
    
    # Run Gemini Vision Analysis (if API key is present)
    analysis_text = "AI semantic analysis requires a valid GEMINI_API_KEY."
    if os.environ.get("GEMINI_API_KEY"):
        try:
            # We use the fast gemini-2.5-flash model
            model_ai = genai.GenerativeModel('gemini-2.5-flash')
            
            img_a_pil = Image.open(img_a_path).convert('RGB')
            img_b_pil = Image.open(img_b_path).convert('RGB')
            
            prompt = (
                "You are an expert geographical analyst. I will provide you with three images:\n"
                "1. Satellite image BEFORE intervention.\n"
                "2. Satellite image AFTER intervention.\n"
                "3. A binary change map highlighting the exact pixels that changed.\n\n"
                f"The neural network detected structural changes covering {round(change_ratio, 2)}% of the area.\n"
                "Describe exactly what land encroachments or developments happened here (e.g. residential buildings constructed on forest land, industrial warehouse built on dirt, etc.), "
                "the approximate scale of the change, and contextual significance. Keep it to one professional, highly descriptive paragraph."
            )
            
            response = model_ai.generate_content([prompt, img_a_pil, img_b_pil, change_map])
            if response.text:
                analysis_text = response.text.replace("\n", "<br>")
        except Exception as e:
            analysis_text = f"AI Analysis failed: {str(e)}"
    
    return {
        'result_id': result_id,
        'change_map': change_map_name,
        'heatmap': heatmap_name,
        'overlay': overlay_name,
        'change_pixels': change_pixels,
        'total_pixels': total_pixels,
        'change_ratio': round(change_ratio, 2),
        'threshold': threshold,
        'prob_min': round(float(prob_map.min()), 4),
        'prob_max': round(float(prob_map.max()), 4),
        'prob_mean': round(float(prob_map.mean()), 4),
        'analysis_text': analysis_text,
    }


# ============================================================
# Flask Routes
# ============================================================

@app.route('/')
def index():
    """Serve the main web interface."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and run change detection."""
    try:
        # Check files
        if 'img_a' not in request.files or 'img_b' not in request.files:
            return jsonify({'error': 'Both images (before and after) are required'}), 400
        
        file_a = request.files['img_a']
        file_b = request.files['img_b']
        
        if file_a.filename == '' or file_b.filename == '':
            return jsonify({'error': 'No files selected'}), 400
        
        if not (allowed_file(file_a.filename) and allowed_file(file_b.filename)):
            return jsonify({'error': 'Invalid file format. Allowed: PNG, JPG, TIFF, BMP'}), 400
        
        # Get threshold
        threshold = float(request.form.get('threshold', 0.5))
        
        # Save uploaded files
        result_id = str(uuid.uuid4())[:8]
        
        filename_a = f"imgA_{result_id}_{secure_filename(file_a.filename)}"
        filename_b = f"imgB_{result_id}_{secure_filename(file_b.filename)}"
        
        path_a = os.path.join(app.config['UPLOAD_FOLDER'], filename_a)
        path_b = os.path.join(app.config['UPLOAD_FOLDER'], filename_b)
        
        file_a.save(path_a)
        file_b.save(path_b)
        
        # Run inference
        results = run_inference(path_a, path_b, threshold=threshold)
        
        # Add upload paths to results
        results['img_a'] = filename_a
        results['img_b'] = filename_b
        results['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        return jsonify(results)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/results/<filename>')
def result_file(filename):
    """Serve result files."""
    return send_from_directory(app.config['RESULTS_FOLDER'], filename)


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'device': str(device),
        'gpu_available': torch.cuda.is_available(),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    })


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("  Urban Change Detection - Web Interface")
    print("=" * 60)
    
    # Load model
    load_model()
    
    # Run Flask
    print(f"\nStarting server at http://localhost:{config.WEBAPP_PORT}")
    print("Press Ctrl+C to stop\n")
    
    app.run(
        host=config.WEBAPP_HOST,
        port=config.WEBAPP_PORT,
        debug=False,  # Disable debug to prevent double model loading
    )
