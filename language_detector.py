"""
Language Detector - Load trained model and analyze text for language and statistics
Enhanced version with confidence thresholds and better handling
"""

import os
import re
import pickle
import unicodedata


def _preprocess_text(text):
    """Normalize text for consistent detection"""
    if not text:
        return ""
    
    # Unicode normalization
    text = unicodedata.normalize('NFD', text)
    
    # Remove excessive whitespace
    text = ' '.join(text.split())
    
    # Split into sentences
    sentences = re.split(r'[।!?।.\n]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    text = ' '.join(sentences[:5])
    
    return text[:2000]


def _count_characters(text):
    """Count total characters (excluding spaces)"""
    return len(text.replace(' ', ''))


def _count_words(text):
    """Count words in text (handles multiple languages)"""
    words = [w for w in text.split() if w.strip()]
    return len(words)


def _count_letters(text):
    """Count only alphabetic characters (letters)"""
    return len(re.findall(r'[a-zA-Z\u00C0-\u024F\u0370-\u1EFF\u0400-\u04FF\u0600-\u06FF\u0700-\u074F\u0750-\u077F\u0800-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]', text))


def _statistics(text):
    """Compute text statistics including lines."""
    lines = max(1, len(text.splitlines())) if text else 0
    return {
        'total_characters': len(text),
        'characters_no_spaces': _count_characters(text),
        'words': _count_words(text),
        'letters': _count_letters(text),
        'spaces': text.count(' '),
        'lines': lines,
    }


class LanguageDetector:
    """Language detection using the trained ensemble model"""

    def __init__(self, model_path='multilingual_detector_model.pkl', confidence_threshold=0.10):
        """
        Initialize detector
        
        Args:
            model_path: Path to trained model
            confidence_threshold: Minimum confidence to return a prediction (0.0-1.0)
                                 Set to 0.10 for balanced detection
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                "Please train the model first: python model_trainer.py"
            )
        
        self.confidence_threshold = confidence_threshold
        
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
        
        self.vectorizer_char = data['vectorizer_char']
        self.vectorizer_word = data['vectorizer_word']
        self.model = data['model_ensemble']
        self.reverse_label_encoder = data['reverse_label_encoder']

    def analyze(self, text, include_probabilities=False):
        """
        Analyze text and return detected language, confidence, and statistics.

        Returns:
            dict: detected_language, confidence, statistics, and optionally all_probabilities
        """
        text = (text or '').strip()
        if not text:
            return {
                'detected_language': None,
                'confidence': 0.0,
                'statistics': _statistics(''),
                **({'all_probabilities': {}} if include_probabilities else {}),
            }

        # Preprocess text
        processed_text = _preprocess_text(text)
        
        # Vectorize
        from scipy.sparse import hstack
        X_char = self.vectorizer_char.transform([processed_text])
        X_word = self.vectorizer_word.transform([processed_text])
        X_combined = hstack([X_char, X_word]).tocsr()
        
        # Predict
        idx = self.model.predict(X_combined)[0]
        probs = self.model.predict_proba(X_combined)[0]
        lang = self.reverse_label_encoder[idx]
        conf = float(probs[idx])

        # If confidence is below threshold, mark as low confidence
        detected_lang = lang if conf >= self.confidence_threshold else None
        
        out = {
            'detected_language': detected_lang,
            'confidence': conf,
            'statistics': _statistics(text),
        }
        
        if include_probabilities:
            out['all_probabilities'] = {
                self.reverse_label_encoder[i]: float(p) 
                for i, p in enumerate(probs)
            }
        
        return out

    def analyze_page(self, text, include_probabilities=False):
        """
        Analyze multi-line text with per-line breakdown and overall aggregate.

        Returns:
            dict: detected_language, confidence, statistics, languages_present,
                  line_breakdown, and optionally all_probabilities
        """
        text = (text or '').strip()
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

        if not lines:
            return {
                'detected_language': None,
                'confidence': 0.0,
                'statistics': _statistics(text),
                'languages_present': [],
                'line_breakdown': [],
                **({'all_probabilities': {}} if include_probabilities else {}),
            }

        breakdown = []
        langs_seen = set()
        all_probs = {}
        confidence_scores = []

        for i, ln in enumerate(lines, start=1):
            res = self.analyze(ln, include_probabilities=include_probabilities)
            st = res['statistics']
            
            breakdown.append({
                'line_number': i,
                'text': ln,
                'language': res['detected_language'],
                'confidence': res['confidence'],
                'letter_count': st['letters'],
                'word_count': st['words'],
                'character_count': st['total_characters'],
            })
            
            if res['detected_language']:
                langs_seen.add(res['detected_language'])
                confidence_scores.append(res['confidence'])
            
            if include_probabilities and res.get('all_probabilities'):
                for k, v in res['all_probabilities'].items():
                    all_probs[k] = all_probs.get(k, 0) + v

        # Overall: treat full text as one sample
        overall = self.analyze(text, include_probabilities=include_probabilities)

        out = {
            'detected_language': overall['detected_language'],
            'confidence': overall['confidence'],
            'statistics': overall['statistics'],
            'languages_present': sorted(langs_seen),
            'line_breakdown': breakdown,
        }
        
        if include_probabilities:
            total = sum(all_probs.values()) or 1
            out['all_probabilities'] = {k: v / total for k, v in all_probs.items()}
        
        return out

