# Hybrid Model - Installation and Setup Guide

## 📋 Prerequisites

- Python 3.8 or higher
- 4GB RAM minimum (8GB recommended)
- 2GB disk space for models and datasets
- Internet connection (for downloading model weights on first run)

**Verified on**: Windows 10/11, Ubuntu 20.04+, macOS 11+

---

## 🚀 Step-by-Step Installation

### Step 1: Verify Python Installation

```bash
python --version
# Should show: Python 3.8 or higher

python -m pip --version
# Should show: pip 20.0 or higher
```

If Python is not installed, download from https://www.python.org/

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv hybrid_env

# Activate it
# On Windows:
hybrid_env\Scripts\activate
# On Linux/Mac:
source hybrid_env/bin/activate
```

### Step 3: Install Dependencies

```bash
# Install all required packages
pip install -r requirements_hybrid.txt

# This may take 5-10 minutes on first install
```

**What gets installed:**
- TensorFlow/Keras - Deep learning framework
- scikit-learn - Machine learning
- opencv, easyocr - Image processing
- Flask - Web framework
- pandas, numpy - Data processing
- And more...

### Step 4: Verify Installation

```bash
python -c "
import tensorflow as tf
import sklearn
import easyocr
import flask
print('✓ All packages installed successfully!')
print(f'TensorFlow version: {tf.__version__}')
"
```

---

## 📦 Dataset Setup

### PhDIndic_11 Dataset

The hybrid model requires the **PhDIndic_11** dataset. Ensure it's in the project directory:

```
Script_detection/
└── PhDIndic_11/
    ├── bangla/           (Bengali text files)
    ├── devnagari/        (Hindi, Sanskrit text files)
    ├── gujarati/         (Gujarati text files)
    ├── gurumukhi/        (Punjabi text files)
    ├── kannada/          (Kannada text files)
    ├── malayalam/        (Malayalam text files)
    ├── oriya/            (Odia text files)
    ├── roman/            (English/Roman text files)
    ├── tamil/            (Tamil text files)
    ├── telugu/           (Telugu text files)
    └── urdu/             (Urdu/Arabic text files)
```

**Check dataset**:
```bash
# Windows
dir PhDIndic_11

# Linux/Mac
ls -la PhDIndic_11/
```

**Should show**: 11 directories with text files inside

---

## ⚙️ First-Time Setup

### Step 1: Initialize Uploads Folder

```bash
# Create folder for image uploads
mkdir uploads

# Or on Windows:
mkdir uploads
```

### Step 2: Test Installation

```bash
# Run the interactive demo (no training required)
python use_hybrid_model.py demo 2>&1 | head -50
```

This will:
- Load demo model (if exists)
- Show basic functionality
- Test imports

### Step 3: Train the Model

```bash
# This takes 10-30 minutes depending on dataset size
python train_hybrid_model.py
```

**Output files created:**
- `hybrid_model.pkl` - Model components
- `hybrid_model.pkl_dl_model.h5` - Neural network weights
- `hybrid_model_report.json` - Training report

---

## 🧪 Validation Tests

### Test 1: Check Model Training
```bash
python -c "
from hybrid_model import HybridMultilingualModel

# Test model instantiation
model = HybridMultilingualModel()
print('✓ Model class loaded successfully')
"
```

### Test 2: Check Dataset Loading
```bash
python -c "
from hybrid_model import PhDIndicDatasetLoader

loader = PhDIndicDatasetLoader('PhDIndic_11')
texts, labels = loader.load_dataset()
print(f'✓ Loaded {len(texts)} samples from {len(set(labels))} languages')
"
```

### Test 3: Check Predictions
```bash
python -c "
from use_hybrid_model import HybridModelInterface

model = HybridModelInterface('hybrid_model.pkl')
lang, conf = model.predict_language('नमस्ते')
print(f'✓ Prediction: {lang} ({conf:.2%})')
"
```

### Test 4: Check Web API
```bash
# Start server in background (or new terminal)
python app_hybrid.py &

# Wait 5 seconds, then test
sleep 5
curl http://localhost:5000/api/health

# Should respond: {"model_loaded": true, "status": "ok"}
```

---

## 🔧 Configuration

### Default Configuration

The model uses these defaults:
- **Vocabulary Size**: 10,000
- **Embedding Dimensions**: 128
- **LSTM Units**: 128 (bidirectional)
- **Batch Size**: 32
- **Epochs**: 50
- **Validation Split**: 20%

### Customize Configuration

Edit `train_hybrid_model.py`:

```python
# Change these values:
model = HybridMultilingualModel(
    max_vocab_size=15000,      # Increase for larger vocabulary
    embedding_dim=256          # Increase for more complex patterns
)

model.train(
    texts, labels,
    val_split=0.2,             # Validation split ratio
    epochs=100                 # More epochs for better accuracy
)
```

---

## 🐛 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'tensorflow'"

**Solution**:
```bash
pip install tensorflow==2.15.0
# Or for CPU-only:
pip install tensorflow-cpu==2.15.0
```

### Issue: "CUDA not available" (GPU users)

**Solution 1 - Use CPU**:
```bash
pip install tensorflow-cpu
```

**Solution 2 - Setup CUDA** (Advanced):
- Install CUDA 11.8 from https://developer.nvidia.com/cuda-downloads
- Install cuDNN from https://developer.nvidia.com/cudnn
- Install tensorflow-gpu

### Issue: "ModuleNotFoundError: No module named 'easyocr'"

**Solution**:
```bash
pip install easyocr

# First run will download models (~1GB)
# This may take several minutes
```

### Issue: "PhDIndic_11 directory not found"

**Solution**:
```bash
# Make sure you're in correct directory
pwd  # Linux/Mac
cd   # Windows - shows current directory

# Verify dataset exists
ls PhDIndic_11/  # Linux/Mac
dir PhDIndic_11  # Windows
```

### Issue: Out of Memory Error

**Solution - Reduce model size**:
```python
model = HybridMultilingualModel(
    max_vocab_size=5000,          # Reduce from 10000
    embedding_dim=64              # Reduce from 128
)

# Or reduce batch size in training
model.train(texts, labels, epochs=50)  # Uses smaller batches
```

### Issue: Slow Training

**Solution - Use GPU** (if available):
```bash
# Check if GPU is available
python -c "
import tensorflow as tf
print('GPUs available:', len(tf.config.list_physical_devices('GPU')))
"

# If none detected, check CUDA installation
nvidia-smi  # Shows GPU info
```

### Issue: Model File Not Found

**Solution**:
```bash
# List files in directory
ls -la  # Linux/Mac
dir    # Windows

# Should see:
# hybrid_model.pkl
# hybrid_model.pkl_dl_model.h5

# If not, train the model:
python train_hybrid_model.py
```

---

## 📊 Performance Tuning

### For Better Accuracy
```python
model = HybridMultilingualModel(
    max_vocab_size=20000,      # Larger vocabulary
    embedding_dim=256          # Richer representations
)

model.train(texts, labels, epochs=100)  # More training
```

### For Faster Training
```python
model = HybridMultilingualModel(
    max_vocab_size=5000,       # Smaller vocabulary
    embedding_dim=64           # Smaller dimensions
)

model.train(texts, labels, epochs=30)   # Fewer epochs
```

### For Better Memory Usage
```bash
# Limit TensorFlow memory growth
export TF_CPP_MIN_LOG_LEVEL=2
python use_hybrid_model.py demo
```

---

## 🚀 Running the System

### Option 1: Interactive Testing
```bash
python use_hybrid_model.py interactive
```

Menu options:
1. Predict language for text
2. Analyze text features
3. Extract text from image
4. Generate full report
5. Run all demos

### Option 2: Web API
```bash
python app_hybrid.py
```

Then open: http://localhost:5000

### Option 3: Programmatic Usage
```python
from use_hybrid_model import HybridModelInterface

model = HybridModelInterface('hybrid_model.pkl')

# Use the model
text = "नमस्ते"
language, confidence = model.predict_language(text)
print(f"{language} ({confidence:.2%})")
```

---

## 📁 Folder Structure After Setup

```
Script_detection/
├── hybrid_model.py                    # Core implementation
├── train_hybrid_model.py              # Training script
├── use_hybrid_model.py                # Model interface
├── app_hybrid.py                      # Flask API
├── requirements_hybrid.txt            # Dependencies
├── HYBRID_MODEL_README.md             # Full documentation
├── HYBRID_MODEL_SUMMARY.md            # Summary
├── QUICKSTART_HYBRID.md               # Quick reference
├── SETUP_GUIDE.md                     # This file
│
├── PhDIndic_11/                       # Dataset (must exist)
│   ├── bangla/
│   ├── devnagari/
│   ├── gujarati/
│   ├── gurumukhi/
│   ├── kannada/
│   ├── malayalam/
│   ├── odia/
│   ├── roman/
│   ├── tamil/
│   ├── telugu/
│   └── urdu/
│
├── uploads/                           # Image uploads
│   └── *.jpg, *.png, etc.
│
├── hybrid_model.pkl                   # Trained model (after training)
├── hybrid_model.pkl_dl_model.h5       # Neural network (after training)
├── hybrid_model_report.json           # Report (after training)
│
├── static/
│   └── style.css
│
├── templates/
│   ├── index.html
│   ├── detector.html
│   └── etc.
│
└── __pycache__/                       # Python cache
```

---

## ✅ Verification Checklist

- [ ] Python 3.8+ installed: `python --version`
- [ ] Virtual environment activated: `source hybrid_env/bin/activate`
- [ ] Dependencies installed: `pip install -r requirements_hybrid.txt`
- [ ] Dataset exists: `ls PhDIndic_11/`
- [ ] Import test passed: `python -c "import tensorflow"`
- [ ] Model trained: `python train_hybrid_model.py`
- [ ] Demo works: `python use_hybrid_model.py demo`
- [ ] API server starts: `python app_hybrid.py` (runs on port 5000)

---

## 🎯 Quick Start Commands

```bash
# 1. Install
pip install -r requirements_hybrid.txt

# 2. Train model (first time only)
python train_hybrid_model.py

# 3. Test
python use_hybrid_model.py demo

# 4. Interactive testing
python use_hybrid_model.py interactive

# 5. Start web API
python app_hybrid.py
# Visit: http://localhost:5000
```

---

## 📞 Support Resources

1. **Quick Start**: `QUICKSTART_HYBRID.md`
2. **Full Docs**: `HYBRID_MODEL_README.md`
3. **Examples**: `use_hybrid_model.py` (demo functions)
4. **API Docs**: `app_hybrid.py` (endpoint documentation)
5. **Implementation**: `hybrid_model.py` (with comments)

---

## 🔐 Security Notes

- Model files contain trained weights (safe)
- Upload folder stores only images (no sensitive data)
- API does not log or store text (privacy-friendly)
- All processing is local (no external calls)

---

## 📝 Next Steps

1. ✅ Complete installation
2. ✅ Train the model
3. ✅ Run demos
4. ✅ Try interactive mode
5. ✅ Start web API
6. ✅ Integrate into your application

---

## ⭐ Tips

- **First run slower**: EasyOCR downloads models on first use (~1GB)
- **Reuse imports**: Model loading takes ~5s, reuse same instance
- **Batch processing**: Faster than individual predictions
- **Feature caching**: Results are deterministic (can cache)

---

## Version Info

- **Setup Guide Version**: 1.0
- **Date**: 2026-02-13
- **Tested On**: Windows 11, Ubuntu 20.04, macOS 11+

---

**You're all set! Start with**: `python train_hybrid_model.py`
