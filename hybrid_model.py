
import os
import pickle
import re
import unicodedata
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict, Counter

# Deep Learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Machine Learning
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

# OCR
try:
    import easyocr
except ImportError:
    easyocr = None


# ============================================================================
# HAND-CRAFTED FEATURE EXTRACTION
# ============================================================================

class HandCraftedFeatures:
    """Extract hand-crafted features from text"""
    
    # Unicode ranges for Indic scripts
    SCRIPT_RANGES = {
        'Devanagari': [(0x0900, 0x097F)],      # Hindi, Sanskrit, Marathi
        'Bengali': [(0x0980, 0x09FF)],         # Bengali, Assamese
        'Gurmukhi': [(0x0A00, 0x0A7F)],        # Punjabi
        'Gujarati': [(0x0A80, 0x0AFF)],        # Gujarati
        'Odia': [(0x0B00, 0x0B7F)],            # Odia
        'Tamil': [(0x0B80, 0x0BFF)],           # Tamil
        'Telugu': [(0x0C60, 0x0C7F)],          # Telugu
        'Kannada': [(0x0C80, 0x0CFF)],         # Kannada
        'Malayalam': [(0x0D00, 0x0D7F)],       # Malayalam
        'Sinhala': [(0x0D80, 0x0DFF)],         # Sinhala
        'Thai': [(0x0E00, 0x0E7F)],            # Thai
        'Lao': [(0x0E80, 0x0EFF)],             # Lao
        'Tibetan': [(0x0F00, 0x0FFF)],         # Tibetan
        'Myanmar': [(0x1000, 0x109F)],         # Myanmar
        'Georgian': [(0x10A0, 0x10FF)],        # Georgian
        'Hangul': [(0xAC00, 0xD7AF)],          # Korean
        'Hiragana': [(0x3040, 0x309F)],        # Japanese
        'Katakana': [(0x30A0, 0x30FF)],        # Japanese
        'CJK': [(0x4E00, 0x9FFF)],             # Chinese
        'Arabic': [(0x0600, 0x06FF)],          # Arabic, Urdu
        'Hebrew': [(0x0590, 0x05FF)],          # Hebrew
        'Cyrillic': [(0x0400, 0x04FF)],        # Russian, Ukrainian
        'Greek': [(0x0370, 0x03FF)],           # Greek
        'Latin': [(0x0041, 0x005A), (0x0061, 0x007A)],  # English
    }
    
    def __init__(self):
        """Initialize feature extractor"""
        self.feature_scaler = StandardScaler()
        
    def extract_script_distribution(self, text):
        """Extract distribution of scripts in text"""
        script_counts = defaultdict(int)
        total_chars = 0
        
        for char in text:
            if char.isspace():
                continue
            
            code = ord(char)
            total_chars += 1
            detected = False
            
            for script, ranges in self.SCRIPT_RANGES.items():
                for start, end in ranges:
                    if start <= code <= end:
                        script_counts[script] += 1
                        detected = True
                        break
                if detected:
                    break
        
        # Normalize by total characters
        if total_chars == 0:
            return {script: 0.0 for script in self.SCRIPT_RANGES}
        
        result = {}
        for script in self.SCRIPT_RANGES:
            result[script] = script_counts[script] / total_chars
        return result
    
    def extract_character_statistics(self, text):
        """Extract statistical features from character distribution"""
        if not text:
            return {}
        
        features = {}
        
        # Basic counts
        features['total_chars'] = len([c for c in text if not c.isspace()])
        features['word_count'] = len(text.split())
        features['avg_word_length'] = features['word_count'] / max(features['total_chars'], 1)
        
        # Character type distribution
        uppercase = sum(1 for c in text if c.isupper())
        lowercase = sum(1 for c in text if c.islower())
        digits = sum(1 for c in text if c.isdigit())
        punctuation = sum(1 for c in text if re.match(r'[\.!?;:,\-]', c))
        
        features['uppercase_ratio'] = uppercase / max(features['total_chars'], 1)
        features['lowercase_ratio'] = lowercase / max(features['total_chars'], 1)
        features['digit_ratio'] = digits / max(features['total_chars'], 1)
        features['punctuation_ratio'] = punctuation / max(features['total_chars'], 1)
        
        # Vowel/consonant analysis (for Indic scripts)
        vowels = len(re.findall(r'[aeiouआइउएओািুেোঅ]', text.lower()))
        features['vowel_ratio'] = vowels / max(features['total_chars'], 1)
        
        # Bigram diversity
        bigrams = [text[i:i+2] for i in range(len(text)-1)]
        features['bigram_diversity'] = len(set(bigrams)) / max(len(bigrams), 1)
        
        # Repetition ratio
        char_freq = Counter(text)
        most_common_freq = max(char_freq.values()) if char_freq else 0
        features['char_repetition'] = most_common_freq / max(features['total_chars'], 1)
        
        return features
    
    def extract_unicode_density(self, text):
        """Extract unicode character density features"""
        features = {}
        
        ascii_count = sum(1 for c in text if ord(c) < 128)
        non_ascii_count = sum(1 for c in text if ord(c) >= 128)
        total = len([c for c in text if not c.isspace()])
        
        features['ascii_ratio'] = ascii_count / max(total, 1)
        features['non_ascii_ratio'] = non_ascii_count / max(total, 1)
        
        # High unicode density (for Asian scripts)
        high_unicode = sum(1 for c in text if ord(c) > 0x1000)
        features['high_unicode_ratio'] = high_unicode / max(total, 1)
        
        return features
    
    def extract_all_features(self, text):
        """Extract all hand-crafted features"""
        features = {}
        
        # Script distribution
        script_dist = self.extract_script_distribution(text)
        features.update({f'script_{k}': v for k, v in script_dist.items()})
        
        # Character statistics
        char_stats = self.extract_character_statistics(text)
        features.update({f'stat_{k}': v for k, v in char_stats.items()})
        
        # Unicode density
        unicode_features = self.extract_unicode_density(text)
        features.update({f'unicode_{k}': v for k, v in unicode_features.items()})
        
        return features


# ============================================================================
# DEEP LEARNING COMPONENT (LSTM/CNN Hybrid)
# ============================================================================

class DeepLearningComponent:
    """Neural network for learning from text patterns"""
    
    def __init__(self, max_vocab_size=10000, embedding_dim=128, max_len=500):
        """Initialize deep learning component"""
        self.max_vocab_size = max_vocab_size
        self.embedding_dim = embedding_dim
        self.max_len = max_len
        self.tokenizer = None
        self.model = None
        self.label_encoder = None
        
    def build_model(self, num_classes):
        """Build LSTM-CNN hybrid architecture"""
        inputs = layers.Input(shape=(self.max_len,))
        
        # Embedding layer
        x = layers.Embedding(
            input_dim=self.max_vocab_size,
            output_dim=self.embedding_dim,
            mask_zero=True
        )(inputs)
        
        # Dropout for regularization
        x = layers.Dropout(0.2)(x)
        
        # LSTM branch - captures sequential patterns
        lstm_out = layers.Bidirectional(
            layers.LSTM(128, return_sequences=True)
        )(x)
        lstm_out = layers.Dropout(0.3)(lstm_out)
        lstm_out = layers.Bidirectional(
            layers.LSTM(64)
        )(lstm_out)
        
        # CNN branch - captures local patterns
        cnn_out = layers.Conv1D(64, kernel_size=3, padding='same', activation='relu')(x)
        cnn_out = layers.MaxPooling1D(pool_size=2)(cnn_out)
        cnn_out = layers.Conv1D(32, kernel_size=3, padding='same', activation='relu')(cnn_out)
        cnn_out = layers.GlobalMaxPooling1D()(cnn_out)
        
        # Attention layer
        attention = layers.AdditiveAttention()([x, x])
        attention_out = layers.GlobalAveragePooling1D()(attention)
        
        # Merge branches
        merged = layers.Concatenate()([lstm_out, cnn_out, attention_out])
        
        # Dense layers
        merged = layers.Dense(128, activation='relu')(merged)
        merged = layers.Dropout(0.3)(merged)
        merged = layers.Dense(64, activation='relu')(merged)
        merged = layers.Dropout(0.2)(merged)
        
        # Output layer
        outputs = layers.Dense(num_classes, activation='softmax')(merged)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', keras.metrics.F1Score(average='weighted')]
        )
        
        return self.model
    
    def prepare_data(self, texts, labels):
        """Prepare text data for neural network"""
        # Create tokenizer
        self.tokenizer = Tokenizer(num_words=self.max_vocab_size, char_level=False)
        self.tokenizer.fit_on_texts(texts)
        
        # Convert texts to sequences
        sequences = self.tokenizer.texts_to_sequences(texts)
        X = pad_sequences(sequences, maxlen=self.max_len, padding='post')
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(labels)
        
        return X, y
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """Train the neural network"""
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict(self, texts):
        """Predict on new texts"""
        if self.tokenizer is None or self.model is None:
            raise ValueError("Model not trained. Call prepare_data and train first.")
        
        sequences = self.tokenizer.texts_to_sequences(texts)
        X = pad_sequences(sequences, maxlen=self.max_len, padding='post')
        
        probs = self.model.predict(X, verbose=0)
        predictions = probs.argmax(axis=1)
        confidences = probs.max(axis=1)
        
        # Decode predictions
        labels = self.label_encoder.inverse_transform(predictions)
        
        return labels, confidences, probs


# ============================================================================
# HYBRID MODEL - COMBINING HAND-CRAFTED AND DEEP LEARNING
# ============================================================================

class HybridMultilingualModel:
    """Hybrid model combining hand-crafted features and deep learning"""
    
    def __init__(self, max_vocab_size=10000, embedding_dim=128):
        """Initialize hybrid model"""
        self.hand_crafted = HandCraftedFeatures()
        self.deep_learning = DeepLearningComponent(max_vocab_size, embedding_dim)
        self.random_forest = None
        self.feature_scaler = StandardScaler()
        self.tfidf = TfidfVectorizer(max_features=500, ngram_range=(2, 3), analyzer='char')
        self.label_encoder = None
        
    def _preprocess_text(self, text):
        """Preprocess text"""
        if not text:
            return ""
        
        # Unicode normalization
        text = unicodedata.normalize('NFD', text)
        
        # Remove excessive whitespace
        text = ' '.join(text.split())
        
        # Limit length for better generalization
        sentences = re.split(r'[।!?.\n]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        text = ' '.join(sentences[:5])
        
        return text[:2000]
    
    def train(self, texts, labels, val_split=0.2, epochs=50):
        """Train the hybrid model"""
        print("="*80)
        print("TRAINING HYBRID MULTILINGUAL MODEL")
        print("="*80)
        
        # Preprocess
        print("\n[1/5] Preprocessing texts...")
        processed_texts = [self._preprocess_text(t) for t in texts]
        
        # Encode labels
        print("[2/5] Encoding labels...")
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(labels)
        
        # Split data
        print("[3/5] Splitting dataset...")
        X_train, X_val, y_train, y_val = train_test_split(
            processed_texts, y_encoded, test_size=val_split, random_state=42, stratify=y_encoded
        )
        
        # Extract hand-crafted features
        print("[4/5] Extracting hand-crafted features...")
        hand_crafted_features = [
            list(self.hand_crafted.extract_all_features(t).values())
            for t in X_train
        ]
        
        # Scale features
        hand_crafted_features = self.feature_scaler.fit_transform(hand_crafted_features)
        
        # Train Random Forest on hand-crafted features
        print("      Training Random Forest on hand-crafted features...")
        self.random_forest = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        )
        self.random_forest.fit(hand_crafted_features, y_train)
        
        # Train deep learning component
        print("[5/5] Training deep learning component...")
        X_dl_train, y_dl_train = self.deep_learning.prepare_data(X_train, y_train)
        X_dl_val = self._prepare_dl_data(X_val)
        
        num_classes = len(self.label_encoder.classes_)
        self.deep_learning.build_model(num_classes)
        self.deep_learning.train(X_dl_train, y_dl_train, X_dl_val, y_val, epochs=epochs)
        
        print("\n" + "="*80)
        print("TRAINING COMPLETED")
        print("="*80)
        
        # Evaluate on validation set
        self._evaluate(X_val, y_val)
    
    def _prepare_dl_data(self, texts):
        """Prepare data for deep learning without retraining tokenizer"""
        sequences = self.deep_learning.tokenizer.texts_to_sequences(texts)
        return pad_sequences(sequences, maxlen=self.deep_learning.max_len, padding='post')
    
    def _evaluate(self, X_val, y_val):
        """Evaluate model on validation set"""
        predictions, confidences = self.predict_labels(X_val)
        
        accuracy = accuracy_score(y_val, predictions)
        f1 = f1_score(y_val, predictions, average='weighted')
        
        print(f"\nValidation Accuracy: {accuracy:.4f}")
        print(f"Validation F1-Score: {f1:.4f}")
        
        print("\nPer-Language Performance:")
        print(classification_report(
            y_val, predictions,
            target_names=self.label_encoder.classes_
        ))
    
    def predict_labels(self, texts):
        """Predict labels for texts"""
        predictions = []
        confidences = []
        
        for text in texts:
            text = self._preprocess_text(text)
            
            # Hand-crafted features prediction
            hc_features = list(self.hand_crafted.extract_all_features(text).values())
            hc_features = self.feature_scaler.transform([hc_features])[0]
            hc_proba = self.random_forest.predict_proba([hc_features])[0]
            
            # Deep learning prediction
            dl_seq = self.deep_learning.tokenizer.texts_to_sequences([text])
            dl_seq_pad = pad_sequences(dl_seq, maxlen=self.deep_learning.max_len, padding='post')
            dl_proba = self.deep_learning.model.predict(dl_seq_pad, verbose=0)[0]
            
            # Ensemble (average probabilities)
            ensemble_proba = (hc_proba + dl_proba) / 2
            pred_idx = ensemble_proba.argmax()
            confidence = ensemble_proba[pred_idx]
            
            predictions.append(pred_idx)
            confidences.append(confidence)
        
        predictions = self.label_encoder.inverse_transform(predictions)
        return predictions, confidences
    
    def predict(self, text, return_proba=False):
        """Predict language for a single text"""
        text = self._preprocess_text(text)
        
        # Hand-crafted features
        hc_features = list(self.hand_crafted.extract_all_features(text).values())
        hc_features = self.feature_scaler.transform([hc_features])[0]
        hc_proba = self.random_forest.predict_proba([hc_features])[0]
        
        # Deep learning
        dl_seq = self.deep_learning.tokenizer.texts_to_sequences([text])
        dl_seq_pad = pad_sequences(dl_seq, maxlen=self.deep_learning.max_len, padding='post')
        dl_proba = self.deep_learning.model.predict(dl_seq_pad, verbose=0)[0]
        
        # Ensemble
        ensemble_proba = (hc_proba + dl_proba) / 2
        pred_idx = ensemble_proba.argmax()
        confidence = ensemble_proba[pred_idx]
        
        language = self.label_encoder.classes_[pred_idx]
        
        if return_proba:
            proba_dict = {
                lang: float(prob)
                for lang, prob in zip(self.label_encoder.classes_, ensemble_proba)
            }
            return language, confidence, proba_dict
        
        return language, confidence
    
    def save(self, filepath):
        """Save model"""
        model_data = {
            'hand_crafted': self.hand_crafted,
            'deep_learning': {
                'tokenizer': self.deep_learning.tokenizer,
                'label_encoder': self.deep_learning.label_encoder,
            },
            'random_forest': self.random_forest,
            'feature_scaler': self.feature_scaler,
            'label_encoder': self.label_encoder,
        }
        
        # Save hand-crafted and RF separately
        model_dir = Path(filepath).parent
        model_dir.mkdir(parents=True, exist_ok=True)
        
        with open(f"{filepath}.pkl", 'wb') as f:
            pickle.dump(model_data, f)
        
        # Save neural network
        self.deep_learning.model.save(f"{filepath}_dl_model.h5")
        
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath):
        """Load model"""
        with open(f"{filepath}.pkl", 'rb') as f:
            model_data = pickle.load(f)
        
        model = cls()
        model.hand_crafted = model_data['hand_crafted']
        model.random_forest = model_data['random_forest']
        model.feature_scaler = model_data['feature_scaler']
        model.label_encoder = model_data['label_encoder']
        
        # Load neural network
        model.deep_learning.model = keras.models.load_model(f"{filepath}_dl_model.h5")
        model.deep_learning.tokenizer = model_data['deep_learning']['tokenizer']
        model.deep_learning.label_encoder = model_data['deep_learning']['label_encoder']
        
        return model


# ============================================================================
# TEXT EXTRACTION FROM IMAGES
# ============================================================================

class ImageTextExtractor:
    """Extract text from images using EasyOCR"""
    
    def __init__(self, languages=None):
        """Initialize OCR"""
        if easyocr is None:
            raise ImportError("easyocr not installed. Install with: pip install easyocr")
        
        self.languages = languages or ['en', 'hi', 'te', 'ta', 'kn', 'ml', 'bn', 'gu']
        self.reader = easyocr.Reader(self.languages)
    
    def extract_text(self, image_path):
        """Extract text from image"""
        results = self.reader.readtext(image_path)
        texts = [text[1] for text in results]
        return ' '.join(texts)
    
    def extract_with_confidence(self, image_path):
        """Extract text with confidence scores"""
        results = self.reader.readtext(image_path)
        return [
            {
                'text': text[1],
                'confidence': float(text[2]),
                'bbox': text[0]
            }
            for text in results
        ]


# ============================================================================
# PHDINDICML_11 DATASET LOADER
# ============================================================================

class PhDIndicDatasetLoader:
    """Load and prepare PhDIndic_11 dataset"""
    
    def __init__(self, dataset_path='PhDIndic_11'):
        """Initialize dataset loader"""
        self.dataset_path = Path(dataset_path)
        self.languages = [
            'bangla', 'devnagari', 'gujarati', 'gurumukhi',
            'kannada', 'malayalam', 'oriya', 'roman',
            'tamil', 'telugu', 'urdu'
        ]
    
    def load_dataset(self):
        """Load all text samples from PhDIndic dataset"""
        texts = []
        labels = []
        
        print("Loading PhDIndic_11 dataset...")
        
        for lang in self.languages:
            lang_path = self.dataset_path / lang
            if not lang_path.exists():
                print(f"  Warning: {lang_path} not found")
                continue
            
            # Load all .txt files in the language directory
            txt_files = list(lang_path.glob('*.txt'))
            print(f"  Found {len(txt_files)} files for {lang}")
            
            for txt_file in txt_files:
                try:
                    with open(txt_file, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                        if text:  # Only add non-empty texts
                            texts.append(text)
                            labels.append(lang)
                except Exception as e:
                    print(f"    Error reading {txt_file}: {e}")
        
        print(f"\nTotal samples loaded: {len(texts)}")
        print("Language distribution:")
        label_counts = Counter(labels)
        for lang in sorted(label_counts.keys()):
            print(f"  {lang}: {label_counts[lang]}")
        
        return texts, labels


# ============================================================================
# MAIN TRAINING SCRIPT
# ============================================================================

def main():
    """Main training function"""
    print("\n" + "="*80)
    print("HYBRID MODEL TRAINING - HAND-CRAFTED + DEEP LEARNING")
    print("="*80 + "\n")
    
    # Load PhDIndic_11 dataset
    loader = PhDIndicDatasetLoader('PhDIndic_11')
    texts, labels = loader.load_dataset()
    
    if len(texts) == 0:
        print("ERROR: No data loaded from PhDIndic_11 dataset!")
        return
    
    # Create and train hybrid model
    model = HybridMultilingualModel()
    model.train(texts, labels, epochs=50)
    
    # Save model
    model.save('hybrid_model.pkl')
    
    # Test predictions
    print("\n" + "="*80)
    print("SAMPLE PREDICTIONS")
    print("="*80 + "\n")
    
    test_indices = np.random.choice(len(texts), min(5, len(texts)), replace=False)
    for idx in test_indices:
        sample_text = texts[idx]
        actual_lang = labels[idx]
        predicted_lang, confidence = model.predict(sample_text)
        
        status = "✓" if predicted_lang == actual_lang else "✗"
        display_text = sample_text[:70] + "..." if len(sample_text) > 70 else sample_text
        
        print(f"{status} Actual: {actual_lang:12s} | Predicted: {predicted_lang:12s} | Confidence: {confidence:.4f}")
        print(f"   Text: {display_text}\n")


if __name__ == '__main__':
    main()
