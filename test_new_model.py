#!/usr/bin/env python
"""Test the new improved language detector model"""

from language_detector import LanguageDetector

detector = LanguageDetector()

# Test with Kannada
kannada_text = 'ತಮಿಳಲ್ಲಿ ಮಾತನಾಡಿ ಕಾಲಿವುಡ್​ ಪ್ರೇಕ್ಷಕರ ಮನಗೆದ್ದ ರಾಕಿಂಗ್​ ಸ್ಟಾರ್'
result = detector.analyze(kannada_text, include_probabilities=True)
print('✓ Kannada Test:')
print(f'  Detected: {result["detected_language"]}')
print(f'  Confidence: {result["confidence"]:.4f}')
print(f'  Top 3 predictions:')
probs = sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True)[:3]
for lang, prob in probs:
    print(f'    {lang}: {prob:.4f}')

# Test with Spanish
spanish_text = 'Hola, ¿cómo estás? Espero que tengas un gran día hoy.'
result = detector.analyze(spanish_text, include_probabilities=True)
print('\n✓ Spanish Test:')
print(f'  Detected: {result["detected_language"]}')
print(f'  Confidence: {result["confidence"]:.4f}')
print(f'  Top 3 predictions:')
probs = sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True)[:3]
for lang, prob in probs:
    print(f'    {lang}: {prob:.4f}')

# Test with Hindi  
hindi_text = 'नमस्ते दोस्त, आज का दिन कैसा लग रहा है?'
result = detector.analyze(hindi_text, include_probabilities=True)
print('\n✓ Hindi Test:')
print(f'  Detected: {result["detected_language"]}')
print(f'  Confidence: {result["confidence"]:.4f}')
print(f'  Top 3 predictions:')
probs = sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True)[:3]
for lang, prob in probs:
    print(f'    {lang}: {prob:.4f}')

# Test with English
english_text = 'Hello friend, how are you today? I hope everything is going well with you. The weather is beautiful and I think we should go out for a walk or maybe grab some coffee.'
result = detector.analyze(english_text, include_probabilities=True)
print('\n✓ English Test:')
print(f'  Detected: {result["detected_language"]}')
print(f'  Confidence: {result["confidence"]:.4f}')
print(f'  Top 3 predictions:')
probs = sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True)[:3]
for lang, prob in probs:
    print(f'    {lang}: {prob:.4f}')

# Test with Telugu
telugu_text = 'ఈ రోజు ఉష్ణోగ్రత 30 డిగ్రీ సెల్సియస్.'
result = detector.analyze(telugu_text, include_probabilities=True)
print('\n✓ Telugu Test:')
print(f'  Detected: {result["detected_language"]}')
print(f'  Confidence: {result["confidence"]:.4f}')
print(f'  Top 3 predictions:')
probs = sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True)[:3]
for lang, prob in probs:
    print(f'    {lang}: {prob:.4f}')

print('\n' + '='*70)
print('All tests completed successfully!')
print('='*70)
