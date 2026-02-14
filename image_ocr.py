"""
Image OCR - Extract text from images using EasyOCR or Tesseract
Supports multiple languages and image preprocessing for better accuracy
"""

import os


class ImageOCR:
    """Extract text from images using EasyOCR or Tesseract OCR"""

    def __init__(self, ocr_engine='easyocr', languages=None):
        """
        Initialize OCR engine.

        Args:
            ocr_engine: 'easyocr' or 'tesseract'
            languages: List of language codes (e.g., ['en', 'hi', 'te']). 
                       None = auto-detect / use common multilingual set.
        """
        self.ocr_engine = ocr_engine.lower()
        self.languages = languages or ['en', 'hi', 'te', 'ta', 'bn', 'mr', 'gu', 'kn', 'ml', 'ur', 'ar', 'zh', 'ja', 'ko', 'th', 'vi']
        self._easyocr_reader = None
        self._tesseract_available = False

        if self.ocr_engine == 'easyocr':
            self._init_easyocr()
        elif self.ocr_engine == 'tesseract':
            self._init_tesseract()
        else:
            raise ValueError(f"Unknown OCR engine: {ocr_engine}. Use 'easyocr' or 'tesseract'.")

    def _init_easyocr(self):
        """Initialize EasyOCR reader"""
        try:
            import easyocr
            # Use a subset of languages to keep model load fast; expand as needed
            # Some EasyOCR language combos require a particular order (e.g., Tamil often
            # expects ['ta','en']). Build candidates and try safe orders:
            non_en = [l for l in self.languages if l != 'en']
            # Limit total languages to 6 (including 'en') to avoid heavy model loads
            non_en_limited = non_en[:5]

            # Candidate order 1: non-English first, then English
            candidates = []
            if non_en_limited:
                candidates.append(non_en_limited + (['en'] if 'en' in self.languages else []))
            # Candidate order 2: English first (legacy behavior)
            candidates.append((['en'] if 'en' in self.languages else []) + non_en_limited)
            # Candidate order 3: try each non-en individually with English
            for l in non_en_limited:
                if l != 'en':
                    candidates.append([l] + (['en'] if 'en' in self.languages else []))

            last_exc = None
            for lang_list in candidates:
                try:
                    self._easyocr_reader = easyocr.Reader(lang_list, gpu=False, verbose=False)
                    return
                except Exception as e:
                    # remember last exception and try next ordering
                    last_exc = e
                    continue
            # If all candidates failed, raise the last error
            if last_exc:
                raise RuntimeError(f"Failed to initialize EasyOCR: {last_exc}") from last_exc
        except Exception as e:
            raise RuntimeError(f"Failed to initialize EasyOCR: {e}") from e

    def _init_tesseract(self):
        """Check Tesseract availability"""
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            self._tesseract_available = True
        except Exception as e:
            raise RuntimeError(
                f"Tesseract not found or not configured: {e}\n"
                "Install: https://github.com/tesseract-ocr/tesseract/wiki"
            ) from e

    def extract_text(self, image_path, preprocess=True, use_multiple_engines=False):
        """
        Extract text from an image file.

        Args:
            image_path: Path to image file (.jpg, .png, .bmp, etc.)
            preprocess: Apply basic preprocessing (resize, denoise, threshold) for better OCR
            use_multiple_engines: If True, try both EasyOCR and Tesseract and merge results

        Returns:
            Extracted text as string, or empty string if none found.
        """
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Load (and optionally preprocess) image when using EasyOCR or when merging engines
        need_img = self.ocr_engine == 'easyocr' or use_multiple_engines
        img = self._load_and_preprocess(image_path, preprocess) if need_img else None

        if self.ocr_engine == 'easyocr':
            text = self._extract_easyocr(img)
            if use_multiple_engines:
                text2 = self._extract_tesseract(image_path, preprocess)
                text = self._merge_results(text, text2)
        else:
            text = self._extract_tesseract(image_path, preprocess)
            if use_multiple_engines and img is not None:
                text2 = self._extract_easyocr(img)
                text = self._merge_results(text, text2)

        return (text or "").strip()

    def _load_and_preprocess(self, image_path, preprocess):
        """Load image and optionally preprocess for better OCR"""
        import numpy as np
        try:
            import cv2
        except ImportError:
            from PIL import Image
            return np.asarray(Image.open(image_path).convert('RGB'))

        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")

        if not preprocess:
            return img

        # Basic preprocessing: grayscale, denoise, threshold
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
        _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def _extract_easyocr(self, img):
        """Extract text using EasyOCR. img can be numpy array (BGR or grayscale)."""
        if self._easyocr_reader is None:
            try:
                self._init_easyocr()
            except Exception:
                return ""

        try:
            import numpy as np
            if len(img.shape) == 2:
                img = np.stack([img] * 3, axis=-1)
            results = self._easyocr_reader.readtext(img, paragraph=True, detail=0)
            return "\n".join(str(r).strip() for r in results if r and str(r).strip())
        except Exception:
            return ""

    def _extract_tesseract(self, image_path, preprocess):
        """Extract text using Tesseract"""
        try:
            import pytesseract
            from PIL import Image
        except ImportError:
            return ""

        if not self._tesseract_available:
            try:
                pytesseract.get_tesseract_version()
                self._tesseract_available = True
            except Exception:
                return ""

        try:
            img = Image.open(image_path)
            if preprocess:
                img = img.convert('L')
            return pytesseract.image_to_string(img, lang='eng+hin+tam+tel+ben+guj+kan+mal+mar', timeout=30)
        except Exception:
            try:
                return pytesseract.image_to_string(image_path, timeout=30)
            except Exception:
                return ""

    def _merge_results(self, text1, text2):
        """Merge results from two engines; prefer longer non-empty result, else combine."""
        t1 = (text1 or "").strip()
        t2 = (text2 or "").strip()
        if not t1:
            return t2
        if not t2:
            return t1
        # If one is much longer, use it; else concatenate and dedupe lines loosely
        if len(t2) > len(t1) * 1.2:
            return t2
        if len(t1) > len(t2) * 1.2:
            return t1
        seen = set()
        lines = []
        for t in (t1, t2):
            for line in t.splitlines():
                k = line.strip().lower()
                if k and k not in seen:
                    seen.add(k)
                    lines.append(line.strip())
        return "\n".join(lines)
