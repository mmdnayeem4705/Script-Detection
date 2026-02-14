"""
Flask Integration with Hybrid Model
Web interface for language detection and text extraction
"""

from flask import Flask, render_template, request, jsonify
from pathlib import Path
import json
import os
from werkzeug.utils import secure_filename
import traceback

from use_hybrid_model import HybridModelInterface


# ============================================================================
# FLASK APP INITIALIZATION
# ============================================================================

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Ensure upload folder exists
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)

# Load model
try:
    model = HybridModelInterface('hybrid_model.pkl')
    MODEL_LOADED = True
except Exception as e:
    print(f"ERROR: Could not load model: {e}")
    MODEL_LOADED = False


# ============================================================================
# SUPPORTED FILE TYPES
# ============================================================================

ALLOWED_EXTENSIONS = {'txt', 'jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp', 'tiff'}


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ============================================================================
# API ROUTES - LANGUAGE DETECTION
# ============================================================================

@app.route('/api/detect-language', methods=['POST'])
def detect_language():
    """Detect language for given text"""
    try:
        if not MODEL_LOADED:
            return jsonify({'error': 'Model not loaded'}), 500
        
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        if len(text) > 10000:
            return jsonify({'error': 'Text too long (max 10000 characters)'}), 400
        
        # Single prediction
        language, confidence = model.predict_language(text)
        
        return jsonify({
            'status': 'success',
            'text_length': len(text),
            'word_count': len(text.split()),
            'language': language,
            'confidence': float(confidence)
        })
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


@app.route('/api/detect-language-detailed', methods=['POST'])
def detect_language_detailed():
    """Detect language with detailed analysis"""
    try:
        if not MODEL_LOADED:
            return jsonify({'error': 'Model not loaded'}), 500
        
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Get detailed report
        report = model.generate_report(text)
        
        return jsonify({
            'status': 'success',
            'report': {
                'text_preview': report['text_preview'],
                'text_length': report['text_length'],
                'word_count': report['word_count'],
                'detected_language': report['detected_language'],
                'language_confidence': float(report['language_confidence']),
                'language_scores': report['language_scores'],
                'language_alternatives': [
                    {'language': lang, 'score': float(score)}
                    for lang, score in report['language_alternatives']
                ],
                'dominant_script': report['hand_crafted_features']['dominant_script']
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


@app.route('/api/batch-detect', methods=['POST'])
def batch_detect():
    """Detect language for multiple texts"""
    try:
        if not MODEL_LOADED:
            return jsonify({'error': 'Model not loaded'}), 500
        
        data = request.get_json()
        texts = data.get('texts', [])
        
        if not texts or not isinstance(texts, list):
            return jsonify({'error': 'Invalid texts format'}), 400
        
        if len(texts) > 100:
            return jsonify({'error': 'Too many texts (max 100)'}), 400
        
        results = model.predict_batch(texts)
        
        return jsonify({
            'status': 'success',
            'total_texts': len(texts),
            'results': results
        })
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


# ============================================================================
# API ROUTES - IMAGE PROCESSING
# ============================================================================

@app.route('/api/extract-text-image', methods=['POST'])
def extract_text_image():
    """Extract text from uploaded image"""
    try:
        if not MODEL_LOADED:
            return jsonify({'error': 'Model not loaded'}), 500
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        
        # Save file
        filename = secure_filename(file.filename)
        filepath = Path(app.config['UPLOAD_FOLDER']) / filename
        file.save(str(filepath))
        
        # Extract text
        result = model.extract_text_from_image(str(filepath))
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


@app.route('/api/extract-batch-images', methods=['POST'])
def extract_batch_images():
    """Extract text from multiple uploaded images"""
    try:
        if not MODEL_LOADED:
            return jsonify({'error': 'Model not loaded'}), 500
        
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400
        
        files = request.files.getlist('files')
        
        if not files:
            return jsonify({'error': 'No files selected'}), 400
        
        if len(files) > 10:
            return jsonify({'error': 'Too many files (max 10)'}), 400
        
        results = []
        
        for file in files:
            if not allowed_file(file.filename):
                results.append({
                    'status': 'error',
                    'filename': file.filename,
                    'error': 'File type not allowed'
                })
                continue
            
            try:
                filename = secure_filename(file.filename)
                filepath = Path(app.config['UPLOAD_FOLDER']) / filename
                file.save(str(filepath))
                
                result = model.extract_text_from_image(str(filepath))
                result['filename'] = file.filename
                results.append(result)
            
            except Exception as e:
                results.append({
                    'status': 'error',
                    'filename': file.filename,
                    'error': str(e)
                })
        
        return jsonify({
            'status': 'success',
            'total_files': len(files),
            'results': results
        })
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


# ============================================================================
# API ROUTES - FEATURE ANALYSIS
# ============================================================================

@app.route('/api/analyze-features', methods=['POST'])
def analyze_features():
    """Analyze hand-crafted features of text"""
    try:
        if not MODEL_LOADED:
            return jsonify({'error': 'Model not loaded'}), 500
        
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        features = model.analyze_text_features(text)
        
        # Convert to serializable format
        result = {
            'status': 'success',
            'dominant_script': features['dominant_script'],
            'script_distribution': {
                k.replace('script_', ''): float(v)
                for k, v in sorted(
                    features['script_distribution'].items(),
                    key=lambda x: x[1],
                    reverse=True
                ) if v > 0
            },
            'unicode_density': {
                k.replace('unicode_', ''): float(v)
                for k, v in features['unicode_density'].items()
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


# ============================================================================
# API ROUTES - MODEL INFO
# ============================================================================

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get model information"""
    try:
        if not MODEL_LOADED:
            return jsonify({'error': 'Model not loaded'}), 500
        
        info = {
            'status': 'success',
            'model_type': 'Hybrid (Hand-crafted + Deep Learning)',
            'architecture': {
                'hand_crafted': 'Random Forest on script/character features',
                'deep_learning': 'LSTM-CNN with attention mechanism',
                'ensemble': 'Soft voting of both components'
            },
            'supported_languages': sorted(list(model.model.label_encoder.classes_)),
            'num_languages': len(model.model.label_encoder.classes_),
            'features': [
                'Language detection',
                'Confidence scores',
                'Batch processing',
                'Image text extraction',
                'Feature analysis',
                'Detailed reports'
            ]
        }
        
        return jsonify(info)
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 500


# ============================================================================
# WEB ROUTES - USER INTERFACE
# ============================================================================

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')


@app.route('/detector')
def detector():
    """Language detection page"""
    return render_template('detector.html')


@app.route('/image-extractor')
def image_extractor():
    """Image text extraction page"""
    return render_template('image_extractor.html')


@app.route('/analysis')
def analysis():
    """Feature analysis page"""
    return render_template('analysis.html')


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'model_loaded': MODEL_LOADED,
        'version': '1.0.0'
    })


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(e):
    """404 error handler"""
    return jsonify({'error': 'Route not found'}), 404


@app.errorhandler(500)
def internal_error(e):
    """500 error handler"""
    return jsonify({'error': 'Internal server error', 'details': str(e)}), 500


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*80)
    print("HYBRID MODEL FLASK SERVER")
    print("="*80)
    print(f"\nModel Status: {'✓ Loaded' if MODEL_LOADED else '✗ Not Loaded'}")
    print(f"Upload Folder: {app.config['UPLOAD_FOLDER']}")
    print("\nAvailable Endpoints:")
    print("  POST /api/detect-language")
    print("  POST /api/detect-language-detailed")
    print("  POST /api/batch-detect")
    print("  POST /api/extract-text-image")
    print("  POST /api/extract-batch-images")
    print("  POST /api/analyze-features")
    print("  GET  /api/model-info")
    print("  GET  /api/health")
    print("\nWeb Interfaces:")
    print("  GET  /                    (Home)")
    print("  GET  /detector            (Language Detection)")
    print("  GET  /image-extractor     (Image Text Extraction)")
    print("  GET  /analysis            (Feature Analysis)")
    print("\n" + "="*80)
    print("\nStarting server: http://localhost:5000")
    print("="*80 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
