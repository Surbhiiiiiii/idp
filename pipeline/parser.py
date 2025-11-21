# pipeline/parser.py
import pdfplumber
from docx import Document
from PIL import Image
from .ocr import image_to_text

def extract_text_from_pdf(path):
    text = ""
    try:
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                page_text = p.extract_text() or ""
                text += page_text + "\n"
    except Exception as e:
        # fallback: try OCR per page image
        text += ocr_pdf_images(path)
    return text

def ocr_pdf_images(path):
    # naive fallback: open as image (works for single-page scan)
    try:
        img = Image.open(path)
        return image_to_text(img)
    except Exception:
        return ""

def extract_text(path):
    ext = path.split(".")[-1].lower()
    if ext == "pdf":
        return extract_text_from_pdf(path)
    elif ext in ("docx", "doc"):
        doc = Document(path)
        return "\n".join([p.text for p in doc.paragraphs])
    elif ext in ("png","jpg","jpeg","tiff"):
        return image_to_text(path)
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
