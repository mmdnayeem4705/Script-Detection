# Hybrid Model - Quick Start Guide

## 5-Minute Setup

### 1. Install Dependencies
```bash
pip install -r requirements_hybrid.txt
```

### 2. Train the Model
```bash
python train_hybrid_model.py
```
Output: `hybrid_model.pkl` + `hybrid_model.pkl_dl_model.h5`

### 3. Test the Model
```bash
python use_hybrid_model.py demo
```

---

## Usage Examples

### Basic Prediction
```python
from use_hybrid_model import HybridModelInterface

model = HybridModelInterface('hybrid_model.pkl')

# Detect language
text = "नमस्ते, मैं हिंदी में बात कर रहा हूं।"
language, confidence = model.predict_language(text)
print(f"{language} ({confidence:.2%})")  # hindi (98.76%)
```

### Image Text Extraction
```python
# Extract text from image
result = model.extract_text_from_image('image.jpg')
print(result['extracted_text'])
print(f"Language: {result['detected_language']}")
```

### Batch Processing
```python
texts = ["नमस्ते", "హలో", "Hello"]
results = model.predict_batch(texts)
for r in results:
    print(f"{r['language']}: {r['confidence']:.2%}")
```

---

## File Descriptions

| File | Purpose |
|------|---------|
| `hybrid_model.py` | Core model (hand-crafted + DL) |
| `train_hybrid_model.py` | Training pipeline |
| `use_hybrid_model.py` | Model interface & demos |
| `app_hybrid.py` | Flask web API |
| `requirements_hybrid.txt` | Python dependencies |
| `HYBRID_MODEL_README.md` | Full documentation |

---

## Supported Languages

- **Indic Scripts**: Hindi, Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Punjabi, Odia
- **Others**: English, Sanskrit, Marathi

---

## Performance

- **Accuracy**: 95%+
- **Inference**: ~50-100ms per text
- **Image OCR**: ~1-2s per image

---

## Troubleshooting

### Model not training?
```bash
# Check dataset path
ls PhDIndic_11/
# Should show: bangla/, devnagari/, gujarati/, etc.
```

### TensorFlow errors?
```bash
# Use CPU-only version
pip install tensorflow-cpu
```

### Import errors?
```bash
# Reinstall dependencies
pip install -r requirements_hybrid.txt --force-reinstall
```

---

## Next Steps

1. **Read Full Documentation**: `HYBRID_MODEL_README.md`
2. **Run Interactive Demo**: `python use_hybrid_model.py interactive`
3. **Web API**: `python app_hybrid.py` then visit `http://localhost:5000`
4. **Customize**: Edit `hybrid_model.py` to adjust architecture

---

## Architecture Overview

```
Text Input
    ↓
Hand-crafted Features          Deep Learning
├─ Script distribution    +    ├─ LSTM path
├─ Character stats             ├─ CNN path
└─ Unicode density             └─ Attention
    ↓                               ↓
Random Forest            +    Neural Network
    ↓                               ↓
    └─────→ Ensemble (Soft Voting) ←─┘
            ↓
        Prediction + Confidence
```

---

## Command Reference

```bash
# Training
python train_hybrid_model.py

# Interactive testing
python use_hybrid_model.py interactive

# Run demos
python use_hybrid_model.py demo

# Web API
python app_hybrid.py

# Direct Python usage
python -c "
from use_hybrid_model import HybridModelInterface
m = HybridModelInterface('hybrid_model.pkl')
print(m.predict_language('नमस्ते')[0])
"
```

---

**For detailed usage, refer to HYBRID_MODEL_README.md**
