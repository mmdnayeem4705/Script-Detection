# Run & setup notes — Quick fixes for Windows (avoid build errors)

**Problem**
- pip tries to build packages like `numpy`/`pandas` from source and fails because a C compiler/Visual Studio toolchain is not installed on Windows.
- You saw Meson/Compiler errors and `ERROR: Failed to build 'pandas'`.
- You also saw `InconsistentVersionWarning` from scikit-learn when loading the pickled model (model was created with scikit-learn 1.7.2).

**Two recommended approaches (pick one)**

Option A — Quick (recommended) : Use Python 3.11 and install the lightweight runtime requirements
- Many binary wheels are published for Python 3.11; using 3.11 avoids compiling from source.
- Steps (Windows cmd):

```bat
REM 1) Install Python 3.11 from https://www.python.org/downloads/windows/ if you don't have it.
REM    Ensure "Add Python to PATH" is checked in installer or use the full path with py launcher.

REM 2) Create a fresh venv using Python 3.11
py -3.11 -m venv .venv
.venv\Scripts\activate

REM 3) Upgrade pip and wheel
python -m pip install --upgrade pip wheel

REM 4) Install the minimal runtime requirements (this avoids pandas)
python -m pip install -r requirements_run.txt

REM 5) Run the web server
python app.py
```

Notes:
- If your project absolutely needs `pandas` or `pandas`-based scripts, install pandas separately after ensuring a compatible binary wheel is available for your Python version. On Windows, prefer Python 3.11 or use conda (Option B).
- We pinned `scikit-learn==1.7.2` in `requirements_run.txt` to match your model's pickle version to remove the InconsistentVersionWarning.

Option B — Robust: Use Miniconda / Anaconda (recommended for heavy numeric stacks)
- Conda provides pre-built binaries for numpy/pandas/opencv and avoids compiler headaches.

```bat
REM 1) Download and install Miniconda: https://docs.conda.io/en/latest/miniconda.html

REM 2) Create environment and install packages
conda create -n scriptdet python=3.11 numpy pandas scikit-learn=1.7.2 pillow opencv pytesseract flask -y
conda activate scriptdet
python app.py
```

**If you cannot change Python version or install conda**
- Use `--only-binary` for packages that provide wheels, e.g.:

```bat
python -m pip install --upgrade pip wheel
python -m pip install --only-binary=:all: numpy==1.26.2 scikit-learn==1.7.2 Pillow==10.1.0
python -m pip install -r requirements.txt --no-deps
```

This can still fail if wheels aren't available for your exact Python version.

**Addressing OCR issues**
- The app now tries a lightweight `pytesseract` + `Pillow` first (no heavy numpy/opencv required).
- For `pytesseract` to work you must also install the Tesseract OCR engine on Windows: https://github.com/tesseract-ocr/tesseract/wiki
  - Download an installer for Windows and ensure the tesseract executable is on PATH (or set `pytesseract.pytesseract.tesseract_cmd` to its full path).

**Addressing scikit-learn pickle warnings**
- The model was saved with scikit-learn 1.7.2. To avoid warnings or potential incompatibilities, install `scikit-learn==1.7.2` in your runtime environment.

**If you'd like, I can**
- Create a `requirements_minimal.txt` tailored even further (e.g., remove optional OpenCV), or
- Add a script `switch_to_web_ui.bat` that creates a 3.11 venv and installs runtime deps automatically.

Choose one of the options above and tell me if you want me to add the helper script now.