"""
EXAMPLE: Complete Workflow - Text Detection, Extraction, and Language Identification

This script demonstrates the complete pipeline:
1. Load the hybrid model
2. Extract text from an image
3. Detect the language
4. Analyze features
5. Generate comprehensive report
"""

import json
from pathlib import Path
from use_hybrid_model import HybridModelInterface


def example_1_basic_language_detection():
    """Example 1: Basic language detection"""
    print("\n" + "="*70)
    print("EXAMPLE 1: BASIC LANGUAGE DETECTION")
    print("="*70)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    # Test texts in different languages
    test_texts = {
        'Hindi': "नमस्ते, मैं हिंदी में बात कर रहा हूं।",
        'Telugu': "నమస్కారం, నేను తెలుగులో మాట్లాడుతున్నాను.",
        'Tamil': "வணக்கம், நான் தமிழ்ப் பேசுகிறேன்.",
        'Kannada': "ಹೆಲೋ, ನಾನು ಕನ್ನಡ ಮಾತನಾಡುತ್ತಿದೆ.",
        'Bengali': "আমি বাংলায় কথা বলছি।",
        'English': "Hello, I am speaking in English."
    }
    
    print("\nTesting language detection:")
    for expected_lang, text in test_texts.items():
        detected_lang, confidence = model.predict_language(text)
        status = "✓" if detected_lang == expected_lang else "✗"
        
        print(f"\n{status} Text: {text[:50]}...")
        print(f"  Expected:  {expected_lang}")
        print(f"  Detected:  {detected_lang}")
        print(f"  Confidence: {confidence:.2%}")


def example_2_batch_processing():
    """Example 2: Batch processing multiple texts"""
    print("\n" + "="*70)
    print("EXAMPLE 2: BATCH PROCESSING MULTIPLE TEXTS")
    print("="*70)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    # Multiple texts
    texts = [
        "शिक्षा जीवन को संपूर्ण करती है।",  # Hindi
        "ఉద్యమం అనేది జీవితానికి శక్తి.",  # Telugu
        "கல்வி மனிதனை வளரச் செய்கிறது.",  # Tamil
        "ಜ್ಞಾನ ಎಂದರೆ ಶಕ್ತಿ.",  # Kannada
        "The quick brown fox jumps.",  # English
    ]
    
    print(f"\nProcessing {len(texts)} texts...")
    results = model.predict_batch(texts)
    
    print("\nResults:")
    print("-" * 70)
    for result in results:
        print(f"ID {result['text_id']}: {result['language']:12s} ({result['confidence']:.2%})")
        print(f"   Text: {result['text_preview']}")


def example_3_text_extraction_and_detection():
    """Example 3: Extract text from image and detect language"""
    print("\n" + "="*70)
    print("EXAMPLE 3: TEXT EXTRACTION FROM IMAGE + LANGUAGE DETECTION")
    print("="*70)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    # Check if uploads folder has images
    uploads_path = Path('uploads')
    if not uploads_path.exists():
        print("\n⚠️  uploads/ folder not found. Creating it...")
        uploads_path.mkdir(parents=True, exist_ok=True)
        print("\nPlace image files in uploads/ folder:")
        print("- Supported: .jpg, .png, .gif, .bmp, .webp, .tiff")
        print("- The script will extract text and detect language")
        return
    
    image_files = list(uploads_path.glob('*.jpg')) + list(uploads_path.glob('*.png'))
    
    if not image_files:
        print("\n📸 No images found in uploads/ folder")
        print("To test image extraction:")
        print("1. Place image files in uploads/ folder")
        print("2. Run this script again")
        return
    
    print(f"\nFound {len(image_files)} image(s). Processing...")
    
    for img_path in image_files[:5]:  # Process first 5 images
        print(f"\n📷 Processing: {img_path.name}")
        
        result = model.extract_text_from_image(str(img_path))
        
        if result['status'] == 'success':
            print(f"   ✓ Extraction successful")
            print(f"   Text length: {result['text_length']} characters")
            print(f"   Word count: {result['word_count']} words")
            print(f"   Detected Language: {result['detected_language']}")
            print(f"   Language Confidence: {result['language_confidence']:.2%}")
            print(f"   Text Preview: {result['extracted_text'][:80]}...")
        else:
            print(f"   ✗ Error: {result.get('error', 'Unknown error')}")


def example_4_feature_analysis():
    """Example 4: Analyze hand-crafted features"""
    print("\n" + "="*70)
    print("EXAMPLE 4: HAND-CRAFTED FEATURE ANALYSIS")
    print("="*70)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    # Sample texts
    samples = {
        'Hindi': "भारतीय संविधान हमारे राष्ट्र की नींव है।",
        'Telugu': "విద్య అనేది జీవితానికి సోపానం.",
        'Tamil': "அறிவே ஆயுதம் இக்காலத்தில்.",
        'English': "Education is the foundation of success."
    }
    
    print("\nAnalyzing text features...")
    
    for lang, text in samples.items():
        print(f"\n{'='*70}")
        print(f"Language: {lang}")
        print(f"Text: {text}")
        
        # Get detailed report
        report = model.generate_report(text)
        
        print(f"\nDetected: {report['detected_language']}")
        print(f"Confidence: {report['language_confidence']:.2%}")
        print(f"Text Stats: {report['text_length']} chars, {report['word_count']} words")
        
        # Feature analysis
        features = model.analyze_text_features(text)
        
        print(f"\nScript Distribution (top 3):")
        script_items = sorted(
            features['script_distribution'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        for script, value in script_items[:3]:
            if value > 0:
                print(f"  {script.replace('script_', ''):20s}: {value:.2%}")
        
        print(f"\nLanguage Probabilities (top 3):")
        for i, (lang_name, score) in enumerate(report['language_alternatives'], 1):
            print(f"  {i}. {lang_name:15s}: {score:.4f} ({score*100:.2f}%)")


def example_5_real_time_processing():
    """Example 5: Real-time text processing"""
    print("\n" + "="*70)
    print("EXAMPLE 5: INTERACTIVE REAL-TIME PROCESSING")
    print("="*70)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    print("\nEnter texts to detect language (or 'exit' to quit):")
    print("Examples: नमस्ते, తెలుగు, Hello, கொண்ட, etc.")
    print("-" * 70)
    
    count = 0
    while count < 3:  # Process 3 examples
        try:
            text = input(f"\n[{count+1}] Enter text: ").strip()
            
            if text.lower() == 'exit':
                break
            
            if not text:
                print("⚠️  Empty text. Please try again.")
                continue
            
            # Predict with details
            result = model.predict_language(text, return_details=True)
            
            print(f"\n✓ Analysis Result:")
            print(f"  Language: {result['language']}")
            print(f"  Confidence: {result['confidence']:.2%}")
            print(f"  Text Length: {len(text)} characters")
            
            print(f"\n  Top 3 Predictions:")
            scores = sorted(result['all_scores'].items(), key=lambda x: x[1], reverse=True)
            for i, (lang, score) in enumerate(scores[:3], 1):
                bar_length = int(score * 30)
                bar = '█' * bar_length + '░' * (30 - bar_length)
                print(f"    {i}. {lang:12s}: {bar} {score:.2%}")
            
            count += 1
        
        except KeyboardInterrupt:
            print("\n\nInterrupted.")
            break
        except Exception as e:
            print(f"Error: {e}")


def example_6_comparison_all_models():
    """Example 6: Show confidence scores across all languages"""
    print("\n" + "="*70)
    print("EXAMPLE 6: CONFIDENCE SCORES ACROSS ALL LANGUAGES")
    print("="*70)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    test_text = "यह विश्व की सबसे सुंदर भाषा है।"  # Hindi text
    
    print(f"\nText: {test_text}")
    print(f"Length: {len(test_text)} characters")
    print("\nLanguage Detection Scores:")
    print("-" * 70)
    
    # Get all probabilities
    language, confidence, scores = model.predict_language(test_text, return_proba=True)
    
    # Sort by score
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\nTop Detection:")
    print(f"  🎯 {language.upper()}: {confidence:.4f} ({confidence*100:.2f}%)")
    
    print(f"\nAll Language Scores:")
    print(f"{'Language':<20} {'Score':<10} {'Percentage':<15} {'Bar'}")
    print("-" * 70)
    
    for lang, score in sorted_scores:
        percentage = score * 100
        bar_length = int(score * 20)
        bar = '█' * bar_length + '░' * (20 - bar_length)
        print(f"{lang:<20} {score:<10.6f} {percentage:>6.2f}%       {bar}")


def example_7_export_results():
    """Example 7: Export analysis results to JSON"""
    print("\n" + "="*70)
    print("EXAMPLE 7: EXPORT RESULTS TO JSON")
    print("="*70)
    
    model = HybridModelInterface('hybrid_model.pkl')
    
    # Process multiple texts
    texts = {
        'text1_hindi': "भारत एक विविध देश है।",
        'text2_english': "India is a diverse country.",
        'text3_tamil': "இந்தியா ஒரு பல்வேறு நாடு.",
    }
    
    results = {}
    
    for text_id, text in texts.items():
        report = model.generate_report(text)
        
        results[text_id] = {
            'text': text,
            'detected_language': report['detected_language'],
            'confidence': float(report['language_confidence']),
            'text_stats': {
                'length': report['text_length'],
                'words': report['word_count']
            },
            'all_scores': {k: float(v) for k, v in report['language_scores'].items()},
            'top_alternatives': [
                {'language': lang, 'score': float(score)}
                for lang, score in report['language_alternatives']
            ]
        }
    
    # Save to file
    output_path = 'detection_results.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Results exported to: {output_path}")
    print(f"\nSample output structure:")
    print(json.dumps(results['text1_hindi'], indent=2, ensure_ascii=False)[:500] + "...")


# ============================================================================
# MAIN - RUN ALL EXAMPLES
# ============================================================================

def main():
    """Run all examples"""
    print("\n")
    print("█" * 70)
    print("█" + " " * 68 + "█")
    print("█" + "  HYBRID MODEL - COMPREHENSIVE USAGE EXAMPLES".center(68) + "█")
    print("█" + " " * 68 + "█")
    print("█" * 70)
    
    # Check if model exists
    if not Path('hybrid_model.pkl').exists():
        print("\n⚠️  ERROR: Model file not found!")
        print("Please train the model first:")
        print("  python train_hybrid_model.py")
        return
    
    examples = [
        ("Basic Language Detection", example_1_basic_language_detection),
        ("Batch Processing", example_2_batch_processing),
        ("Text Extraction + Detection", example_3_text_extraction_and_detection),
        ("Feature Analysis", example_4_feature_analysis),
        ("Real-time Processing", example_5_real_time_processing),
        ("Confidence Scores", example_6_comparison_all_models),
        ("Export Results", example_7_export_results),
    ]
    
    print("\nAvailable Examples:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"  {i}. {name}")
    print(f"  0. Run All Examples")
    print(f"  Q. Exit")
    
    while True:
        choice = input("\nSelect example (0-7 or Q): ").strip().upper()
        
        if choice == 'Q':
            print("\nGoodbye!")
            break
        
        if choice == '0':
            for name, func in examples:
                try:
                    func()
                except Exception as e:
                    print(f"\n❌ Error in {name}: {e}")
                    import traceback
                    traceback.print_exc()
            break
        
        if choice.isdigit() and 1 <= int(choice) <= len(examples):
            try:
                name, func = examples[int(choice) - 1]
                func()
            except Exception as e:
                print(f"\n❌ Error: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("Invalid choice. Please try again.")
    
    print("\n" + "█" * 70)
    print("EXAMPLES COMPLETED")
    print("█" * 70 + "\n")


if __name__ == '__main__':
    main()
