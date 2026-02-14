"""
Usage Script for Hybrid Model
Load trained model and perform predictions/text extraction
"""

import os
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from hybrid_model import (
    HybridMultilingualModel,
    ImageTextExtractor,
    HandCraftedFeatures
)


class HybridModelInterface:
    """High-level interface for using the hybrid model"""
    
    def __init__(self, model_path='hybrid_model.pkl'):
        """Load trained model"""
        self.model = HybridMultilingualModel.load(model_path.replace('.pkl', ''))
        self.image_extractor = None
        
    def predict_language(self, text: str, return_details=False) -> Tuple:
        """Predict language for text"""
        language, confidence = self.model.predict(text)
        
        if return_details:
            language, confidence, proba = self.model.predict(text, return_proba=True)
            return {
                'language': language,
                'confidence': float(confidence),
                'all_scores': {k: float(v) for k, v in proba.items()}
            }
        
        return language, float(confidence)
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Predict languages for multiple texts"""
        predictions, confidences = self.model.predict_labels(texts)
        
        results = []
        for i, (text, pred, conf) in enumerate(zip(texts, predictions, confidences)):
            results.append({
                'text_id': i,
                'text_preview': text[:100] + '...' if len(text) > 100 else text,
                'language': pred,
                'confidence': float(conf)
            })
        
        return results
    
    def extract_text_from_image(self, image_path: str) -> Dict:
        """Extract text from image"""
        try:
            if self.image_extractor is None:
                self.image_extractor = ImageTextExtractor()
            
            extracted_text = self.image_extractor.extract_text(image_path)
            detailed = self.image_extractor.extract_with_confidence(image_path)
            
            # Predict language of extracted text
            if extracted_text.strip():
                language, confidence = self.predict_language(extracted_text)
            else:
                language, confidence = 'Unknown', 0.0
            
            return {
                'status': 'success',
                'image_path': image_path,
                'extracted_text': extracted_text,
                'detected_language': language,
                'language_confidence': float(confidence),
                'text_length': len(extracted_text),
                'word_count': len(extracted_text.split()),
                'extraction_details': detailed
            }
        
        except Exception as e:
            return {
                'status': 'error',
                'image_path': image_path,
                'error': str(e)
            }
    
    def extract_text_batch(self, image_dir: str) -> List[Dict]:
        """Extract text from multiple images"""
        image_dir = Path(image_dir)
        if not image_dir.exists():
            return [{'status': 'error', 'error': f'Directory not found: {image_dir}'}]
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_files = [f for f in image_dir.glob('*') if f.suffix.lower() in image_extensions]
        
        results = []
        for img_path in image_files:
            result = self.extract_text_from_image(str(img_path))
            results.append(result)
        
        return results
    
    def analyze_text_features(self, text: str) -> Dict:
        """Analyze hand-crafted features of text"""
        hand_crafted = HandCraftedFeatures()
        features = hand_crafted.extract_all_features(text)
        
        # Categorize features
        script_features = {k: v for k, v in features.items() if k.startswith('script_')}
        stat_features = {k: v for k, v in features.items() if k.startswith('stat_')}
        unicode_features = {k: v for k, v in features.items() if k.startswith('unicode_')}
        
        return {
            'script_distribution': script_features,
            'character_statistics': stat_features,
            'unicode_density': unicode_features,
            'dominant_script': max(script_features.items(), key=lambda x: x[1])[0].replace('script_', ''),
        }
    
    def generate_report(self, text: str) -> Dict:
        """Generate comprehensive report for text"""
        language, confidence, all_scores = self.predict_language(text, return_details=True)
        features = self.analyze_text_features(text)
        
        return {
            'text_preview': text[:200] + '...' if len(text) > 200 else text,
            'text_length': len(text),
            'word_count': len(text.split()),
            'detected_language': language,
            'language_confidence': confidence,
            'language_scores': all_scores,
            'hand_crafted_features': features,
            'language_alternatives': sorted(
                [(k, v) for k, v in all_scores.items()],
                key=lambda x: x[1],
                reverse=True
            )[:3]
        }


# ============================================================================
# DEMO FUNCTIONS
# ============================================================================

def demo_text_prediction():
    """Demo: Predict language for various texts"""
    print("\n" + "="*80)
    print("DEMO 1: TEXT LANGUAGE PREDICTION")
    print("="*80)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    # Test texts in different scripts
    test_texts = [
        "नमस्ते, मैं हिंदी में बात कर रहा हूं।",  # Hindi
        "నమస్కారం, నేను తెలుగుతో మాట్లాడుతున్నాను।",  # Telugu
        "Hello, I am speaking in English.",  # English
    ]
    
    for text in test_texts:
        result = model.predict_language(text, return_details=True)
        print(f"\nText: {text[:60]}...")
        print(f"Detected Language: {result['language']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print("Scores:")
        for lang, score in sorted(result['all_scores'].items(), key=lambda x: x[1], reverse=True)[:3]:
            print(f"  {lang}: {score:.4f}")


def demo_batch_processing():
    """Demo: Batch processing multiple texts"""
    print("\n" + "="*80)
    print("DEMO 2: BATCH TEXT PROCESSING")
    print("="*80)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    test_texts = [
        "আমি বাংলায় কথা বলছি।",  # Bengali
        "હું ગુજરાતીમાં બોલું છું।",  # Gujarati
        "Tôi đang nói tiếng Việt.",  # Vietnamese
        "ஞாயிற்றுக்கிழமை நல்ல தினம்",  # Tamil
    ]
    
    results = model.predict_batch(test_texts)
    
    print("\nBatch Prediction Results:")
    print("-" * 80)
    for result in results:
        print(f"ID {result['text_id']:2d}: {result['language']:12s} (confidence: {result['confidence']:.4f})")
        print(f"           Text: {result['text_preview']}")


def demo_feature_analysis():
    """Demo: Analyze hand-crafted features"""
    print("\n" + "="*80)
    print("DEMO 3: HAND-CRAFTED FEATURE ANALYSIS")
    print("="*80)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    test_text = "नमस्ते, यह एक हिंदी परीक्षण पाठ है।"  # Hindi text
    
    features = model.analyze_text_features(test_text)
    
    print(f"\nAnalyzing: {test_text}")
    print(f"\nDominant Script: {features['dominant_script']}")
    
    print("\nScript Distribution (top 5):")
    script_dist = features['script_distribution']
    sorted_scripts = sorted(script_dist.items(), key=lambda x: x[1], reverse=True)
    for script, value in sorted_scripts[:5]:
        if value > 0:
            print(f"  {script.replace('script_', ''):20s}: {value:.4f}")
    
    print("\nCharacter Statistics:")
    stats = features['character_statistics']
    for stat_name, stat_value in list(stats.items())[:5]:
        print(f"  {stat_name:30s}: {stat_value:.4f}")


def demo_full_report():
    """Demo: Generate comprehensive report"""
    print("\n" + "="*80)
    print("DEMO 4: COMPREHENSIVE TEXT REPORT")
    print("="*80)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    test_text = "கட்டுக்காரன் கூறியபடி தனது நाட்டுக்குச் சென்றான்."  # Tamil text
    
    report = model.generate_report(test_text)
    
    print(f"\nText: {report['text_preview']}")
    print(f"Length: {report['text_length']} characters, {report['word_count']} words")
    print(f"\nDetected Language: {report['detected_language']}")
    print(f"Confidence: {report['language_confidence']:.4f}")
    
    print("\nLanguage Probabilities (Top 3):")
    for i, (lang, score) in enumerate(report['language_alternatives'], 1):
        print(f"  {i}. {lang:12s}: {score:.4f}")
    
    print("\nTop Features:")
    features = report['hand_crafted_features']
    top_script = features['dominant_script']
    print(f"  Dominant Script: {top_script}")


def demo_image_extraction():
    """Demo: Extract text from images"""
    print("\n" + "="*80)
    print("DEMO 5: IMAGE TEXT EXTRACTION")
    print("="*80)
    
    try:
        model = HybridModelInterface('hybrid_model.pkl')
        
        uploads_path = 'uploads'
        if not Path(uploads_path).exists():
            print(f"\nNote: {uploads_path}/ folder not found or empty.")
            print("To test image extraction:")
            print("1. Place image files in the uploads/ folder")
            print("2. Run this demo again")
            return
        
        # Process images
        results = model.extract_text_batch(uploads_path)
        
        if not results:
            print(f"\nNo image files found in {uploads_path}/")
            return
        
        print(f"\nProcessed {len(results)} image(s):")
        print("-" * 80)
        
        for result in results:
            if result['status'] == 'success':
                print(f"\n✓ {Path(result['image_path']).name}")
                print(f"  Extracted Text Length: {result['text_length']} characters")
                print(f"  Detected Language: {result['detected_language']} (confidence: {result['language_confidence']:.4f})")
                print(f"  Text Preview: {result['extracted_text'][:100]}...")
            else:
                print(f"\n✗ Error processing image: {result.get('error', 'Unknown error')}")
    
    except ImportError as e:
        print(f"\nERROR: Image extraction requires easyocr")
        print("Install with: pip install easyocr")


# ============================================================================
# MAIN INTERFACE
# ============================================================================

def interactive_mode():
    """Interactive mode for testing"""
    print("\n" + "="*80)
    print("HYBRID MODEL INTERACTIVE TESTING")
    print("="*80)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    while True:
        print("\nOptions:")
        print("1. Predict language for text")
        print("2. Analyze text features")
        print("3. Extract text from image")
        print("4. Generate full report")
        print("5. Run all demos")
        print("0. Exit")
        
        choice = input("\nSelect option (0-5): ").strip()
        
        if choice == '1':
            text = input("\nEnter text: ").strip()
            if text:
                result = model.predict_language(text, return_details=True)
                print(f"\nLanguage: {result['language']}")
                print(f"Confidence: {result['confidence']:.4f}")
        
        elif choice == '2':
            text = input("\nEnter text: ").strip()
            if text:
                features = model.analyze_text_features(text)
                print(f"\nDominant Script: {features['dominant_script']}")
                print(f"Unicode Density: {features['unicode_density']['unicode_non_ascii_ratio']:.4f}")
        
        elif choice == '3':
            img_path = input("\nEnter image path: ").strip()
            if img_path and Path(img_path).exists():
                result = model.extract_text_from_image(img_path)
                print(f"\nExtracted Text Length: {result['text_length']} characters")
                print(f"Detected Language: {result['detected_language']}")
        
        elif choice == '4':
            text = input("\nEnter text: ").strip()
            if text:
                report = model.generate_report(text)
                print(f"\nLanguage: {report['detected_language']}")
                print(f"Confidence: {report['language_confidence']:.4f}")
        
        elif choice == '5':
            demo_text_prediction()
            demo_batch_processing()
            demo_feature_analysis()
            demo_full_report()
            demo_image_extraction()
        
        elif choice == '0':
            print("\nGoodbye!")
            break
        
        else:
            print("\nInvalid option. Please try again.")


def main():
    """Main entry point"""
    print("\n" + "█"*80)
    print("█" + " "*78 + "█")
    print("█" + "  HYBRID MODEL USAGE INTERFACE".center(78) + "█")
    print("█" + "  Hand-crafted + Deep Learning Model".center(78) + "█")
    print("█" + " "*78 + "█")
    print("█"*80)
    
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == 'demo':
            demo_text_prediction()
            demo_batch_processing()
            demo_feature_analysis()
            demo_full_report()
            demo_image_extraction()
        
        elif command == 'interactive':
            interactive_mode()
        
        else:
            print(f"\nUnknown command: {command}")
            print("\nUsage:")
            print("  python use_hybrid_model.py           - Interactive mode")
            print("  python use_hybrid_model.py demo     - Run all demos")
            print("  python use_hybrid_model.py interactive - Interactive testing")
    
    else:
        interactive_mode()


if __name__ == '__main__':
    main()
