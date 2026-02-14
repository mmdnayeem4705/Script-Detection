"""
Training Script for Hybrid Model using PhDIndic_11 Dataset
Combines hand-crafted features with deep learning
Includes text extraction from images
"""

import sys
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from hybrid_model import (
    HybridMultilingualModel,
    PhDIndicDatasetLoader,
    ImageTextExtractor,
    HandCraftedFeatures,
    DeepLearningComponent
)


def prepare_phdindicml_dataset():
    """Prepare PhDIndic_11 dataset"""
    print("\n" + "="*80)
    print("PREPARING PhDIndic_11 DATASET")
    print("="*80)
    
    loader = PhDIndicDatasetLoader('PhDIndic_11')
    texts, labels = loader.load_dataset()
    
    if len(texts) == 0:
        print("\nERROR: No text files found in PhDIndic_11 directory!")
        print("Expected structure:")
        print("  PhDIndic_11/")
        print("    bangla/")
        print("    devnagari/")
        print("    gujarati/")
        print("    gurumukhi/")
        print("    kannada/")
        print("    malayalam/")
        print("    oriya/")
        print("    roman/")
        print("    tamil/")
        print("    telugu/")
        print("    urdu/")
        return None, None
    
    print(f"\nDataset prepared: {len(texts)} samples across {len(set(labels))} languages")
    return texts, labels


def train_hybrid_model(texts, labels):
    """Train hybrid model"""
    print("\n" + "="*80)
    print("TRAINING HYBRID MODEL")
    print("="*80)
    
    model = HybridMultilingualModel(max_vocab_size=15000, embedding_dim=256)
    model.train(texts, labels, val_split=0.2, epochs=100)
    
    return model


def evaluate_model(model, texts, labels, num_samples=10):
    """Evaluate model on random samples"""
    print("\n" + "="*80)
    print("MODEL EVALUATION")
    print("="*80)
    
    indices = np.random.choice(len(texts), min(num_samples, len(texts)), replace=False)
    
    correct = 0
    results = []
    
    for idx in indices:
        text = texts[idx]
        actual = labels[idx]
        pred, conf, proba = model.predict(text, return_proba=True)
        
        is_correct = pred == actual
        correct += int(is_correct)
        
        status = "✓" if is_correct else "✗"
        display_text = text[:80] + "..." if len(text) > 80 else text
        
        result = {
            'text': display_text,
            'actual': actual,
            'predicted': pred,
            'confidence': float(conf),
            'correct': is_correct
        }
        results.append(result)
        
        print(f"\n{status} Sample {idx}")
        print(f"  Actual:    {actual}")
        print(f"  Predicted: {pred}")
        print(f"  Confidence: {conf:.4f}")
        print(f"  Text: {display_text}")
        
        # Show top 3 predictions
        sorted_proba = sorted(proba.items(), key=lambda x: x[1], reverse=True)
        print(f"  Top predictions:")
        for i, (lang, prob) in enumerate(sorted_proba[:3]):
            print(f"    {i+1}. {lang}: {prob:.4f}")
    
    accuracy = correct / len(indices)
    print(f"\n\nSample Accuracy: {accuracy:.2%} ({correct}/{len(indices)})")
    
    return results, accuracy


def test_image_text_extraction():
    """Test image text extraction capability"""
    print("\n" + "="*80)
    print("IMAGE TEXT EXTRACTION TEST")
    print("="*80)
    
    try:
        # Check if there are any test images in uploads folder
        uploads_path = Path('uploads')
        if not uploads_path.exists():
            uploads_path.mkdir(parents=True, exist_ok=True)
            print("\nNote: uploads/ folder created. Add image files here to test OCR.")
            print("Supported formats: .jpg, .png, .bmp, .tiff")
            return None
        
        image_files = list(uploads_path.glob('*.jpg')) + list(uploads_path.glob('*.png'))
        
        if not image_files:
            print("\nNo image files found in uploads/ folder")
            print("Supported formats: .jpg, .png, .bmp, .tiff")
            return None
        
        extractor = ImageTextExtractor()
        results = []
        
        for img_path in image_files[:3]:  # Test first 3 images
            print(f"\nExtracting text from: {img_path.name}")
            
            text = extractor.extract_text(str(img_path))
            detailed = extractor.extract_with_confidence(str(img_path))
            
            result = {
                'image': str(img_path),
                'extracted_text': text,
                'character_count': len(text),
                'details': detailed
            }
            results.append(result)
            
            print(f"  ✓ Extracted {len(text)} characters")
            print(f"  Text preview: {text[:100]}...")
        
        return results
    
    except ImportError as e:
        print(f"\nERROR: {e}")
        print("To use image extraction, install easyocr:")
        print("  pip install easyocr")
        return None
    except Exception as e:
        print(f"\nERROR: {e}")
        return None


def save_training_report(model, results, accuracy, image_results=None):
    """Save training report"""
    print("\n" + "="*80)
    print("SAVING TRAINING REPORT")
    print("="*80)
    
    report = {
        'model_type': 'Hybrid (Hand-crafted + Deep Learning)',
        'dataset': 'PhDIndic_11',
        'languages': list(model.label_encoder.classes_),
        'num_languages': len(model.label_encoder.classes_),
        'architecture': {
            'hand_crafted_features': 'Script distribution, character statistics, unicode density',
            'deep_learning': 'LSTM-CNN hybrid with attention mechanism',
            'ensemble': 'Soft voting of RF (hand-crafted) and Neural Network'
        },
        'sample_accuracy': float(accuracy),
        'evaluation_samples': results,
        'image_extraction_results': image_results
    }
    
    # Save as JSON
    report_path = Path('hybrid_model_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"\nReport saved to: {report_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    print(f"Model Type: {report['model_type']}")
    print(f"Dataset: {report['dataset']}")
    print(f"Languages: {len(report['languages'])}")
    print(f"Sample Accuracy: {accuracy:.2%}")
    print(f"\nLanguages supported:")
    for lang in sorted(report['languages']):
        print(f"  - {lang}")


def main():
    """Main training pipeline"""
    print("\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + "  HYBRID MODEL TRAINING PIPELINE".center(78) + "█")
    print("█" + "  Hand-crafted Features + Deep Learning (LSTM-CNN)".center(78) + "█")
    print("█" + "  Dataset: PhDIndic_11 (11 Indic Scripts)".center(78) + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)
    
    # Step 1: Load dataset
    texts, labels = prepare_phdindicml_dataset()
    if texts is None or len(texts) == 0:
        print("\nERROR: Dataset loading failed!")
        return
    
    # Step 2: Train model
    model = train_hybrid_model(texts, labels)
    
    # Step 3: Evaluate
    results, accuracy = evaluate_model(model, texts, labels, num_samples=10)
    
    # Step 4: Save model
    print("\n" + "="*80)
    print("SAVING MODEL")
    print("="*80)
    model.save('hybrid_model')
    print("✓ Model saved successfully!")
    
    # Step 5: Test image extraction
    image_results = test_image_text_extraction()
    
    # Step 6: Generate report
    save_training_report(model, results, accuracy, image_results)
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nNext steps:")
    print("1. Use the model for predictions:")
    print("   python use_hybrid_model.py")
    print("\n2. Extract text from images:")
    print("   Place images in uploads/ folder and run extraction script")
    print("\n3. Integrate with Flask app:")
    print("   python app.py")
    print("\n" + "="*80)


if __name__ == '__main__':
    main()
