"""
GUI Application for Language Detection
Upload text or image files and detect language with statistics
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from pathlib import Path

# Set UTF-8 encoding for Windows
if sys.platform == 'win32':
    try:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except:
        pass


class LanguageDetectionGUI:
    """GUI Application for Language Detection"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Multilingual Language Detector")
        self.root.geometry("900x700")
        self.root.resizable(True, True)
        
        # Check if model exists
        self.model_path = 'multilingual_detector_model.pkl'
        self.detector = None
        self.ocr = None
        self.ocr_available = False
        
        # Initialize components
        if not self.load_model():
            return

        # Check OCR availability (do not instantiate heavy OCR readers here)
        try:
            self.ocr_available = self._check_ocr_available()
        except Exception:
            self.ocr_available = False

        self.setup_ui()

    def _check_ocr_available(self):
        """Quick check for installed OCR engines without loading heavy models.

        Returns True if EasyOCR is importable or if pytesseract + Tesseract are available.
        """
        try:
            import easyocr  # type: ignore
            return True
        except Exception:
            try:
                import pytesseract  # type: ignore
                # Ensure Tesseract executable is available/configured
                try:
                    pytesseract.get_tesseract_version()
                    return True
                except Exception:
                    return False
            except Exception:
                return False
    
    def load_model(self):
        """Load the language detection model. Returns False on failure (root is destroyed)."""
        if not os.path.exists(self.model_path):
            messagebox.showerror(
                "Model Not Found",
                f"Model file not found: {self.model_path}\n\n"
                "Please train the model first:\n"
                "  python model_trainer.py"
            )
            self.root.destroy()
            return False
        
        try:
            from language_detector import LanguageDetector
            self.detector = LanguageDetector(self.model_path)
            print("Model loaded successfully!")
            return True
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")
            self.root.destroy()
            return False
    
    def setup_ui(self):
        """Setup the user interface"""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        
        # Title
        title_label = ttk.Label(
            main_frame,
            text="Multilingual Language Detection",
            font=("Arial", 16, "bold")
        )
        title_label.grid(row=0, column=0, pady=(0, 20))
        
        # File input section
        input_frame = ttk.LabelFrame(main_frame, text="Input", padding="10")
        input_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        input_frame.columnconfigure(1, weight=1)
        
        # Text file button
        ttk.Button(
            input_frame,
            text="Upload Text File (.txt)",
            command=self.upload_text_file,
            width=20
        ).grid(row=0, column=0, padx=(0, 10), pady=5)
        
        # Image file button
        img_btn_state = tk.NORMAL if self.ocr_available else tk.DISABLED
        ttk.Button(
            input_frame,
            text="Upload Image (.jpg, .png)",
            command=self.upload_image_file,
            width=22,
            state=img_btn_state
        ).grid(row=0, column=1, padx=(0, 10), pady=5)
        
        # Upload Image & Detect (one-click)
        ttk.Button(
            input_frame,
            text="Upload Image & Detect",
            command=self.upload_image_and_detect,
            width=22,
            state=img_btn_state
        ).grid(row=0, column=2, padx=(0, 10), pady=5)
        
        # Text input area
        ttk.Label(
            input_frame,
            text="Or enter text directly:"
        ).grid(row=1, column=0, columnspan=3, sticky=tk.W, pady=(10, 5))
        
        self.text_input = scrolledtext.ScrolledText(
            input_frame,
            height=8,
            wrap=tk.WORD,
            font=("Arial", 10)
        )
        self.text_input.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        input_frame.rowconfigure(2, weight=1)
        
        # Process button
        process_button = ttk.Button(
            input_frame,
            text="Detect Language",
            command=self.process_input,
            width=20
        )
        process_button.grid(row=3, column=0, columnspan=3, pady=5)
        
        # Status bar
        status_msg = "Ready - Upload a file or enter text"
        if not self.ocr_available:
            status_msg += " (OCR unavailable: image buttons disabled)"
        self.status_var = tk.StringVar(value=status_msg)
        status_bar = ttk.Label(
            main_frame,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding="5"
        )
        status_bar.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Results section
        results_frame = ttk.LabelFrame(main_frame, text="Results", padding="10")
        results_frame.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)
        main_frame.rowconfigure(3, weight=1)
        
        # Results text area
        self.results_text = scrolledtext.ScrolledText(
            results_frame,
            height=15,
            wrap=tk.WORD,
            font=("Consolas", 10),
            state=tk.DISABLED
        )
        self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Clear button
        clear_button = ttk.Button(
            main_frame,
            text="Clear All",
            command=self.clear_all
        )
        clear_button.grid(row=4, column=0, pady=(10, 0))
    
    def upload_text_file(self):
        """Upload and load text file"""
        file_path = filedialog.askopenfilename(
            title="Select Text File",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                self.text_input.delete(1.0, tk.END)
                self.text_input.insert(1.0, content)
                self.status_var.set(f"Text file loaded: {os.path.basename(file_path)}")
            
            except Exception as e:
                messagebox.showerror("Error", f"Failed to read file: {e}")
    
    def upload_image_file(self):
        """Upload image file and extract text using OCR"""
        if not self.ocr_available:
            messagebox.showerror(
                "OCR Not Available",
                "No OCR engine detected.\nInstall EasyOCR: pip install easyocr\nor install Tesseract and pytesseract."
            )
            self.status_var.set("OCR not available")
            return
        file_path = filedialog.askopenfilename(
            title="Select Image File",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.status_var.set("Extracting text from image... Please wait...")
            self.root.update()
            
            try:
                # Try to use OCR with multiple engines; function returns None on failure
                text = self.extract_text_from_image(file_path, use_multiple=True)

                if text is None:
                    # OCR engine not available or initialization failed
                    messagebox.showerror(
                        "OCR Not Available",
                        "OCR functionality not available.\n\nInstall EasyOCR (recommended):\n  python -m pip install easyocr\n\nOr install Tesseract OCR and bindings:\n  python -m pip install pytesseract pillow opencv-python\n  And install Tesseract from: https://github.com/tesseract-ocr/tesseract/wiki"
                    )
                    self.status_var.set("OCR not available")
                    return

                if text and len(text.strip()) > 0:
                    self.text_input.delete(1.0, tk.END)
                    self.text_input.insert(1.0, text)

                    # Show extracted text preview
                    words = len(text.split())
                    preview = text[:80].replace('\n', ' ') + "..." if len(text) > 80 else text.replace('\n', ' ')
                    self.status_var.set(
                        f"✓ Text extracted: {os.path.basename(file_path)} | "
                        f"{len(text)} chars, {words} words | Preview: {preview}"
                    )
                else:
                    messagebox.showwarning(
                        "No Text Found",
                        "Could not extract any text from the image.\nPlease ensure the image contains readable text."
                    )
                    self.status_var.set("No text extracted from image")

            except Exception as e:
                messagebox.showerror("Error", "Failed to extract text from image.")
                self.status_var.set("Error extracting text from image")
    
    def upload_image_and_detect(self):
        """Upload image, extract text, and run language detection in one step"""
        if not self.ocr_available:
            messagebox.showerror(
                "OCR Not Available",
                "No OCR engine detected.\nInstall EasyOCR: pip install easyocr\nor install Tesseract and pytesseract."
            )
            self.status_var.set("OCR not available")
            return
        file_path = filedialog.askopenfilename(
            title="Select Image File",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff"),
                ("All files", "*.*")
            ]
        )
        if not file_path:
            return
        self.status_var.set("Extracting text from image...")
        self.root.update()
        try:
            text = self.extract_text_from_image(file_path, use_multiple=True)
            if text is None:
                messagebox.showerror(
                    "OCR Not Available",
                    "OCR functionality not available.\nInstall EasyOCR: python -m pip install easyocr\nOr install Tesseract and pytesseract."
                )
                self.status_var.set("OCR not available")
                return

            if text and len(text.strip()) > 0:
                self.text_input.delete(1.0, tk.END)
                self.text_input.insert(1.0, text)
                self.status_var.set("Detecting language...")
                self.root.update()
                result = self.detector.analyze(text, include_probabilities=False)
                output = self.format_results(text, result)
                self.results_text.config(state=tk.NORMAL)
                self.results_text.delete(1.0, tk.END)
                self.results_text.insert(1.0, output)
                self.results_text.config(state=tk.DISABLED)
                self.status_var.set(f"Done: {os.path.basename(file_path)} — {result['detected_language']}")
            else:
                messagebox.showwarning(
                    "No Text Found",
                    "Could not extract any text from the image.\nPlease ensure the image contains readable text."
                )
                self.status_var.set("No text extracted from image")
        except Exception:
            messagebox.showerror("Error", "Failed to extract or detect language from image.")
            self.status_var.set("Error")
    
    def extract_text_from_image(self, image_path, use_multiple=False):
        """Extract text from image using OCR"""
        try:
            from image_ocr import ImageOCR
        except Exception:
            # image_ocr not importable
            return None

        if self.ocr is None:
            # Try EasyOCR first (doesn't require system installation), fallback to Tesseract
            try:
                self.ocr = ImageOCR(ocr_engine='easyocr')
                print("Using EasyOCR for text extraction")
            except Exception:
                try:
                    self.ocr = ImageOCR(ocr_engine='tesseract')
                    print("Using Tesseract OCR for text extraction")
                except Exception:
                    # Neither engine could be initialized
                    return None

        # Use multiple engines for better accuracy
        try:
            text = self.ocr.extract_text(image_path, preprocess=True, use_multiple_engines=use_multiple)
            return text
        except Exception:
            return None
    
    def process_input(self):
        """Process the input text and detect language"""
        text = self.text_input.get(1.0, tk.END).strip()
        
        if not text:
            messagebox.showwarning("No Input", "Please enter text or upload a file first.")
            return
        
        self.status_var.set("Processing... Please wait...")
        self.root.update()
        
        try:
            # Analyze the text
            result = self.detector.analyze(text, include_probabilities=False)
            
            # Format results
            output = self.format_results(text, result)
            
            # Display results
            self.results_text.config(state=tk.NORMAL)
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(1.0, output)
            self.results_text.config(state=tk.DISABLED)
            
            self.status_var.set("Language detected successfully!")
        
        except Exception as e:
            messagebox.showerror("Error", f"Failed to detect language: {e}")
            self.status_var.set("Error during processing")
    
    def format_results(self, text, result):
        """Format analysis results for display"""
        stats = result['statistics']
        
        output = "=" * 70 + "\n"
        output += "LANGUAGE DETECTION RESULTS\n"
        output += "=" * 70 + "\n\n"
        
        output += f"Detected Language: {result['detected_language']}\n"
        output += f"Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)\n\n"
        
        output += "-" * 70 + "\n"
        output += "TEXT STATISTICS\n"
        output += "-" * 70 + "\n\n"
        
        output += f"Total Characters: {stats['total_characters']}\n"
        output += f"Characters (no spaces): {stats['characters_no_spaces']}\n"
        output += f"Letters: {stats['letters']}\n"
        output += f"Words: {stats['words']}\n"
        output += f"Spaces: {stats['spaces']}\n"
        output += f"Lines: {stats['lines']}\n\n"
        
        output += "-" * 70 + "\n"
        output += "EXTRACTED TEXT (for verification)\n"
        output += "-" * 70 + "\n"
        
        text_preview = text[:500] + "..." if len(text) > 500 else text
        output += f"\n{text_preview}\n"
        
        if len(text) != len(text_preview):
            output += f"\n[Full text has {len(text)} characters]\n"
        
        return output
    
    def clear_all(self):
        """Clear all input and results"""
        self.text_input.delete(1.0, tk.END)
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete(1.0, tk.END)
        self.results_text.config(state=tk.DISABLED)
        self.status_var.set("Ready - Upload a file or enter text")


def main():
    """Main function to run the GUI"""
    root = tk.Tk()
    app = LanguageDetectionGUI(root)
    if app.detector is not None:
        root.mainloop()


if __name__ == '__main__':
    main()
