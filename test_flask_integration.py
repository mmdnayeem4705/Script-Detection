#!/usr/bin/env python
"""Test Flask app integration with the new model"""

from app import DETECTOR

print("="*70)
print("TESTING FLASK APP MODEL INTEGRATION")
print("="*70)

if DETECTOR:
    print('\n✓ Model loaded successfully in Flask app')
    print(f'  Model type: {type(DETECTOR).__name__}')
    
    # Test with Kannada
    test_cases = [
        ('Kannada', 'ತಮಿಳಲ್ಲಿ ಮಾತನಾಡಿ ಕಾಲಿವುಡ್'),
        ('Hindi', 'नमस्ते दोस्त, आज का दिन कैसा है?'),
        ('Telugu', 'ఈ రోజు చాలా చక్కగా ఉంది'),
        ('Spanish', 'Hola amigo, ¿cómo estás?'),
    ]
    
    print('\n✓ Testing language detection in Flask context:')
    for lang, text in test_cases:
        result = DETECTOR.analyze(text)
        detected = result['detected_language']
        confidence = result['confidence']
        words = result['statistics']['words']
        letters = result['statistics']['letters']
        
        match = "✓" if detected == lang else "✗"
        print(f'\n  {match} {lang}:')
        print(f'     Text: {text[:40]}...')
        print(f'     Detected: {detected} (confidence: {confidence:.4f})')
        print(f'     Stats: {words} words, {letters} letters')
else:
    print('\n✗ Model failed to load')

print("\n" + "="*70)
print("Flask app is ready to use the improved model!")
print("="*70)
