import os
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).parent
UPLOAD_FOLDER = BASE_DIR / 'uploads'
UPLOAD_FOLDER.mkdir(exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.secret_key = os.environ.get('FLASK_SECRET', 'dev_secret')


def load_detector(model_path: str):
    if not os.path.exists(model_path):
        return None, f"Model file not found: {model_path}"
    try:
        from language_detector import LanguageDetector
        detector = LanguageDetector(model_path)
        return detector, None
    except Exception as e:
        return None, str(e)


def try_extract_image_text(image_path: str):
    # Lightweight direct pytesseract attempt (avoids importing heavy numpy/cv2/easyocr)
    try:
        try:
            import pytesseract
            from PIL import Image
        except Exception:
            raise RuntimeError("pytesseract or Pillow not available")
        # Ensure tesseract binary is available
        try:
            pytesseract.get_tesseract_version()
        except Exception:
            # Try locating the executable as an extra check
            import shutil
            if shutil.which('tesseract') is None:
                raise RuntimeError("Tesseract executable not found or not configured for pytesseract")

        try:
            img = Image.open(image_path)
            text = pytesseract.image_to_string(img, timeout=30)
            if text and text.strip():
                return text.strip(), None
        except Exception:
            # fall through to ImageOCR approach below
            pass
    except Exception as e:
        # keep message but continue to try ImageOCR fallback
        pytesseract_err = str(e)
    else:
        pytesseract_err = None

    # Fallback: use project's ImageOCR which may try EasyOCR or Tesseract
    try:
        from image_ocr import ImageOCR
    except Exception as e:
        # No ImageOCR module; report combined errors if present
        msg = "Image OCR module not available"
        if pytesseract_err:
            msg += ": pytesseract fallback failed -> " + pytesseract_err
        return None, msg

    # Try instantiating ImageOCR with tesseract first (lighter) then easyocr
    try:
        try:
            ocr = ImageOCR(ocr_engine='tesseract')
            text = ocr.extract_text(image_path, preprocess=True, use_multiple_engines=True)
            if text and text.strip():
                return text.strip(), None
        except Exception:
            # try easyocr initialization
            ocr = ImageOCR(ocr_engine='easyocr')
            text = ocr.extract_text(image_path, preprocess=True, use_multiple_engines=True)
            if text and text.strip():
                return text.strip(), None

        # If we reach here, no text extracted
        combined_msg = "No text extracted by available OCR engines"
        if pytesseract_err:
            combined_msg += f"; pytesseract attempt: {pytesseract_err}"
        return None, combined_msg
    except Exception as e:
        msg = f"OCR initialization/extraction failed: {e}"
        if pytesseract_err:
            msg += f"; pytesseract attempt: {pytesseract_err}"
        return None, msg


MODEL_PATH = 'multilingual_detector_model.pkl'
DETECTOR, LOAD_ERROR = load_detector(MODEL_PATH)


@app.route('/', methods=['GET'])
def index():
    ocr_available = True
    try:
        import easyocr  # type: ignore
    except Exception:
        try:
            import pytesseract  # type: ignore
            try:
                import pytesseract as _pt
                _pt.get_tesseract_version()
            except Exception:
                ocr_available = False
        except Exception:
            ocr_available = False

    return render_template(
        'index.html',
        model_loaded=(DETECTOR is not None),
        load_error=LOAD_ERROR,
        ocr_available=ocr_available,
    )


@app.route('/detect', methods=['POST'])
def detect():
    if DETECTOR is None:
        flash(f"Model not loaded: {LOAD_ERROR}", 'error')
        return redirect(url_for('index'))

    # prioritize direct text input
    text_input = request.form.get('text_input', '').strip()

    # if text file uploaded
    text_file = request.files.get('text_file')
    if not text_input and text_file and text_file.filename:
        filename = secure_filename(text_file.filename)
        data = text_file.read()
        try:
            text_input = data.decode('utf-8')
        except Exception:
            try:
                text_input = data.decode('latin-1')
            except Exception:
                text_input = ''

    # if image uploaded and no text yet, run OCR
    image_file = request.files.get('image_file')
    extracted_text = None
    if not text_input and image_file and image_file.filename:
        filename = secure_filename(image_file.filename)
        dest = UPLOAD_FOLDER / filename
        image_file.save(dest)
        extracted_text, err = try_extract_image_text(str(dest))
        if err:
            flash(f"OCR error: {err}", 'warning')
        else:
            text_input = extracted_text or ''

    if not text_input:
        flash('No text provided or extracted from uploads.', 'warning')
        return redirect(url_for('index'))

    try:
        result = DETECTOR.analyze(text_input, include_probabilities=False)
    except Exception as e:
        flash(f'Language detection failed: {e}', 'error')
        return redirect(url_for('index'))

    return render_template('result.html', text=text_input, result=result)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
